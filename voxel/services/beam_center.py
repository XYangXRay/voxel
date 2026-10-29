"""Estimate the beam (ring) center of SAXS/WAXS detector images.

Idea: when the trial center is right, every Debye-Scherrer ring (and the SAXS
decay) maps to a single radius, so the image is best described by a purely
radial model I(x, y) ~ I(r). We maximize the fraction of pixel variance that
the azimuthally averaged profile explains,

    S(cx, cy) = sum_r n_r (I(r) - <I>)^2 / sum_pixels (I - <I>)^2,

i.e. the between-radius share of the total variance (a 1D ANOVA in r). Off-center
guesses smear rings across radii and lower S. Noise does not inflate S, and it
works with partial rings, detector gaps, a beam stop, and centers that lie
outside the detector (WAXS / offset SAXS), since only valid pixels contribute.

Pipeline: mask invalid pixels -> log scale + light smoothing -> coarse grid
search on a downsampled image -> Nelder-Mead refinement at increasing
resolution -> sub-pixel result, ring radii and a quality figure.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional, Sequence

import numpy as np


@dataclass
class BeamCenterResult:
    row: float  # 0-based, top -> bottom
    col: float  # 0-based, left -> right
    quality: float  # share of ring-structure variance explained by concentric rings (0..1)
    contrast: float = 0.0  # how sharply the score peaks at the center vs. ~2% away (0..1; >~0.3 is a clear lock)
    ring_radii_px: list = field(default_factory=list)
    inside_detector: bool = True
    uncertainty_px: Optional[float] = None
    n_pixels_used: int = 0

    @property
    def reliable(self) -> bool:
        return self.contrast >= 0.3 and (self.uncertainty_px is None or self.uncertainty_px <= 3.0)

    def as_dict(self) -> dict:
        return {
            "row": round(self.row, 2),
            "col": round(self.col, 2),
            "quality": round(self.quality, 2),
            "contrast": round(self.contrast, 2),
            "reliable": self.reliable,
            "ring_radii_px": [round(r, 1) for r in self.ring_radii_px],
            "inside_detector": self.inside_detector,
            "uncertainty_px": None if self.uncertainty_px is None else round(self.uncertainty_px, 2),
            "n_pixels_used": self.n_pixels_used,
        }


def _valid_mask(img: np.ndarray, mask: Optional[np.ndarray]) -> np.ndarray:
    m = np.isfinite(img) & (img > 0)  # gaps / dead pixels are usually <= 0
    if mask is not None:
        m &= ~np.asarray(mask, dtype=bool)  # user mask: True = bad pixel
    v = img[m]
    if v.size:
        vmax = v.max()
        if np.count_nonzero(v == vmax) > 10:  # saturated plateau
            m &= img < vmax
        # Beam-stop shadow / dark corners: well below the typical signal level.
        m &= img > np.percentile(v, 1.0)
    return m


def _prepare(img: np.ndarray, mask: Optional[np.ndarray], smooth: float,
             background: float = 8.0) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return (log-smoothed image, band-passed image that keeps rings, valid mask)."""
    from scipy import ndimage

    a = np.asarray(img, dtype=np.float64)
    if a.ndim != 2:
        a = np.squeeze(a)
    m = _valid_mask(a, mask)
    a = np.where(m, np.log1p(np.where(m, a, 0.0)), 0.0)
    mf = m.astype(np.float64)

    def nconv(sigma):
        # Normalized convolution so masked pixels don't bleed zeros into the signal.
        num = ndimage.gaussian_filter(a * mf, sigma)
        den = ndimage.gaussian_filter(mf, sigma)
        return np.where(den > 1e-6, num / np.maximum(den, 1e-6), 0.0)

    fine = nconv(smooth) if smooth > 0 else a
    band = fine - nconv(background)  # removes the smooth SAXS decay, keeps ring structure
    return fine, np.where(m, band, 0.0), m


def _downsample(a: np.ndarray, m: np.ndarray, f: int) -> tuple[np.ndarray, np.ndarray]:
    if f <= 1:
        return a, m
    h, w = (a.shape[0] // f) * f, (a.shape[1] // f) * f
    am = (a[:h, :w] * m[:h, :w]).reshape(h // f, f, w // f, f).sum(axis=(1, 3))
    cnt = m[:h, :w].reshape(h // f, f, w // f, f).sum(axis=(1, 3))
    out = np.where(cnt > 0, am / np.maximum(cnt, 1), 0.0)
    return out, cnt >= (f * f) // 2


class _Scorer:
    """Explained-variance score of a radial model for one (downsampled) image."""

    def __init__(self, a: np.ndarray, m: np.ndarray, scale: float, min_count: int = 8):
        rows, cols = np.nonzero(m)
        self.y = rows.astype(np.float64)
        self.x = cols.astype(np.float64)
        self.v = a[rows, cols]
        self.scale = scale  # original pixels per sample
        self.min_count = min_count
        self.ss_total = float(np.sum((self.v - self.v.mean()) ** 2)) or 1e-12

    def _bins(self, cy: float, cx: float):
        # Linear (sub-pixel) binning: each pixel is shared between its two nearest radius bins,
        # which makes the score a smooth function of the center for the optimizer.
        r = np.hypot(self.y - cy, self.x - cx)
        r0 = np.floor(r).astype(np.int64)
        w1 = r - r0
        n = int(r0.max()) + 2
        cnt = np.bincount(r0, 1.0 - w1, n) + np.bincount(r0 + 1, w1, n)
        s = np.bincount(r0, self.v * (1.0 - w1), n) + np.bincount(r0 + 1, self.v * w1, n)
        return cnt, s

    def profile(self, cy: float, cx: float) -> tuple[np.ndarray, np.ndarray]:
        cnt, s = self._bins(cy, cx)
        ok = cnt >= self.min_count
        prof = np.full(cnt.shape, np.nan)
        prof[ok] = s[ok] / cnt[ok]
        return prof, ok

    def score(self, cy: float, cx: float) -> float:
        cnt, s = self._bins(cy, cx)
        nz = cnt > 1e-9
        mean = self.v.mean()
        ss_between = float(np.sum((s[nz] / cnt[nz] - mean) ** 2 * cnt[nz]))
        # Penalize the extra degrees of freedom so far-away centers (more radius bins) aren't favored.
        dof = np.count_nonzero(nz) / self.v.size
        return ss_between / self.ss_total - dof


def estimate_beam_center(
    img: np.ndarray,
    mask: Optional[np.ndarray] = None,
    guess: Optional[Sequence[float]] = None,
    search_radius: Optional[float] = None,
    allow_outside: bool = True,
) -> BeamCenterResult:
    """Estimate the ring center of a SAXS/WAXS frame.

    Args:
        img: 2D detector image (row 0 at the top).
        mask: optional boolean array, True for pixels to ignore.
        guess: optional (row, col) starting point, e.g. the current beam center.
        search_radius: limit the search to this many pixels around ``guess``.
        allow_outside: also search centers beyond the detector edge (WAXS / offset SAXS).
    """
    from scipy import optimize

    fine, band, m_full = _prepare(img, mask, smooth=1.0)
    h, w = fine.shape
    if m_full.sum() < 100:
        raise ValueError("Too few valid pixels to estimate a center.")

    # --- coarse lock on the log image (~256 px) ----------------------------
    f0 = max(1, int(np.ceil(max(h, w) / 256)))
    sc0 = _Scorer(*_downsample(fine, m_full, f0), f0)
    if guess is not None and search_radius is not None:
        gy, gx = guess[0] / f0, guess[1] / f0
        rr = search_radius / f0
        ys = np.linspace(gy - rr, gy + rr, 21)
        xs = np.linspace(gx - rr, gx + rr, 21)
    else:
        pad = 0.5 if allow_outside else 0.0
        ys = np.linspace(-pad * h / f0, (1 + pad) * h / f0, 31)
        xs = np.linspace(-pad * w / f0, (1 + pad) * w / f0, 31)
    grid = np.array([[sc0.score(y, x) for x in xs] for y in ys])
    iy, ix = np.unravel_index(np.argmax(grid), grid.shape)
    best = np.array([ys[iy], xs[ix]]) * f0
    if guess is not None:
        g = np.asarray(guess, dtype=float)
        if sc0.score(*(g / f0)) > grid[iy, ix]:
            best = g
    step = max(abs(ys[1] - ys[0]), abs(xs[1] - xs[0])) * f0

    def refine(img_used, start, f, step):
        sc = _Scorer(*_downsample(img_used, m_full, f), f)
        res = optimize.minimize(
            lambda p: -sc.score(p[0] / f, p[1] / f),
            start,
            method="Nelder-Mead",
            options={
                "xatol": 0.02 * f,
                "fatol": 1e-10,
                "initial_simplex": [start, start + [step, 0], start + [0, step]],
                "maxiter": 400,
            },
        )
        return res.x, sc

    # Coarse refinement on the log image, then sub-pixel refinement on the band-passed image,
    # where ring edges (not the smooth SAXS decay) drive the score.
    best, _ = refine(fine, best, f0, step)
    fin = f0
    step = max(2.0, step / 3.0)
    for f in sorted({max(1, f0 // 2), max(1, f0 // 4), 1}, reverse=True):
        if max(h, w) / f > 2100:
            continue  # keep the finest pass affordable
        best, sc_fin = refine(band, best, f, max(step, 2.0 * f))
        fin = f
        step = max(1.0, step / 3.0)
    sc_fin = _Scorer(*_downsample(band, m_full, fin), fin)

    # --- diagnostics (on the band-passed image, where only ring structure remains) ---
    quality = max(0.0, sc_fin.score(best[0] / fin, best[1] / fin))
    prof, ok = sc_fin.profile(best[0] / fin, best[1] / fin)
    d = max(5.0, 0.02 * max(h, w))
    s_off = np.mean([
        sc_fin.score((best[0] + d * np.sin(t)) / fin, (best[1] + d * np.cos(t)) / fin)
        for t in np.linspace(0, 2 * np.pi, 8, endpoint=False)
    ])
    contrast = float(np.clip(1.0 - s_off / quality, 0.0, 1.0)) if quality > 0 else 0.0
    return BeamCenterResult(
        row=float(best[0]),
        col=float(best[1]),
        quality=float(quality),
        contrast=contrast,
        ring_radii_px=_ring_radii(prof, ok, fin),
        inside_detector=bool(0 <= best[0] < h and 0 <= best[1] < w),
        uncertainty_px=_curvature_uncertainty(sc_fin, best, fin),
        n_pixels_used=int(m_full.sum()),
    )


def _ring_radii(prof: np.ndarray, ok: np.ndarray, scale: float, n: int = 6) -> list:
    """Radii of the strongest rings in a band-passed radial profile."""
    from scipy.signal import find_peaks

    if np.count_nonzero(ok) < 10:
        return []
    p = np.where(ok, prof, 0.0)
    noise = float(np.std(p[ok])) or 1.0
    peaks, props = find_peaks(p, prominence=1.5 * noise, distance=3)
    order = np.argsort(props["prominences"])[::-1][:n]
    return sorted(float(peaks[i] * scale) for i in order)


def _curvature_uncertainty(sc: _Scorer, best: np.ndarray, f: int) -> Optional[float]:
    """Rough 1-sigma error from the score curvature (half-width where the score drops 1%)."""
    s0 = sc.score(best[0] / f, best[1] / f)
    if s0 <= 0:
        return None
    widths = []
    for dy, dx in ((1, 0), (0, 1)):
        for d in np.arange(0.25, 20.0, 0.25):
            if sc.score((best[0] + d * dy) / f, (best[1] + d * dx) / f) < 0.99 * s0:
                widths.append(d)
                break
    return float(np.mean(widths)) if widths else None
