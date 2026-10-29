"""Quantitative and visual analysis helpers for the chat assistant.

Pure NumPy/SciPy functions operating on the data already loaded in the app
(detector frames and the regridded RSM volume), plus small image encoders that
turn a frame or a rendered view into a compact JPEG for a vision model.
"""

from __future__ import annotations

import base64
import io
from typing import Optional, Sequence

import numpy as np

MAX_PEAKS = 20


def _stats(a: np.ndarray) -> dict:
    finite = np.isfinite(a)
    v = a[finite]
    if v.size == 0:
        return {"shape": list(a.shape), "finite_values": 0}
    p1, p50, p99, p999 = np.percentile(v, [1, 50, 99, 99.9])
    vmax = float(v.max())
    return {
        "shape": list(a.shape),
        "min": float(v.min()),
        "max": vmax,
        "mean": float(v.mean()),
        "std": float(v.std()),
        "sum": float(v.sum()),
        "p1": float(p1),
        "median": float(p50),
        "p99": float(p99),
        "p99.9": float(p999),
        "zero_fraction": round(float(np.mean(v == 0)), 4),
        "non_finite": int(a.size - v.size),
        # Many pixels sitting exactly at the max usually means detector saturation.
        "pixels_at_max": int(np.count_nonzero(v == vmax)),
    }


def _find_peaks(a: np.ndarray, n_peaks: int, min_separation: int) -> list[tuple[int, ...]]:
    from scipy import ndimage

    data = np.nan_to_num(np.asarray(a, dtype=np.float32), nan=0.0, posinf=0.0, neginf=0.0)
    smooth = ndimage.gaussian_filter(data, sigma=1.0)
    med = float(np.median(smooth))
    mad = float(np.median(np.abs(smooth - med))) or float(smooth.std()) or 1.0
    threshold = med + 6.0 * 1.4826 * mad
    is_max = (smooth == ndimage.maximum_filter(smooth, size=2 * min_separation + 1)) & (smooth > threshold)
    idx = np.argwhere(is_max)
    if idx.size == 0:
        idx = np.argwhere(smooth == smooth.max())[:1]
    order = np.argsort(smooth[tuple(idx.T)])[::-1]
    return [tuple(int(c) for c in idx[i]) for i in order[:n_peaks]]


def _half_max_width(profile: np.ndarray, i0: int, half: float) -> Optional[float]:
    """Full width (in samples) where ``profile`` stays above ``half`` around ``i0``, interpolated."""
    n = profile.size
    left = i0
    while left > 0 and profile[left - 1] > half:
        left -= 1
    right = i0
    while right < n - 1 and profile[right + 1] > half:
        right += 1
    if left == 0 or right == n - 1:
        return None  # peak runs off the edge of the data
    xl = left - 1 + (half - profile[left - 1]) / (profile[left] - profile[left - 1])
    xr = right + (profile[right] - half) / (profile[right] - profile[right + 1])
    return float(xr - xl)


def _peak_shape(a: np.ndarray, center: Sequence[int], radius: int) -> dict:
    """Background-subtracted centroid and integral in a window; FWHM from half-max line profiles."""
    a = np.nan_to_num(np.asarray(a, dtype=np.float64))
    # Background from a wider surrounding region so peak tails don't inflate it.
    wide = tuple(slice(max(0, c - 4 * radius), min(n, c + 4 * radius + 1)) for c, n in zip(center, a.shape))
    bg = float(np.median(a[wide]))
    peak = float(a[tuple(center)])
    sl = tuple(slice(max(0, c - radius), min(n, c + radius + 1)) for c, n in zip(center, a.shape))
    w = np.clip(a[sl] - bg, 0, None)
    total = float(w.sum())
    out = {"value": peak, "local_background": bg, "integrated_above_bg": total}
    if total <= 0 or peak <= bg:
        return out
    grids = np.meshgrid(*[np.arange(s.start, s.stop) for s in sl], indexing="ij")
    out["centroid_index"] = [round(float((g * w).sum() / total), 2) for g in grids]
    half = bg + 0.5 * (peak - bg)
    widths = []
    for axis in range(a.ndim):
        line = tuple(slice(None) if k == axis else c for k, c in enumerate(center))
        wv = _half_max_width(a[line], center[axis], half)
        widths.append(None if wv is None else round(wv, 2))
    out["fwhm_index"] = widths
    return out


def analyze_frame(frame: np.ndarray, n_peaks: int = 5, box: Optional[Sequence[int]] = None,
                  beam_center: Optional[Sequence[float]] = None) -> dict:
    """Statistics, brightest peaks (row/col pixels) and optional box integral of a 2D frame."""
    a = np.asarray(frame, dtype=np.float64)
    if a.ndim != 2:
        a = np.squeeze(a)
    n_peaks = max(1, min(int(n_peaks), MAX_PEAKS))
    peaks = []
    for r, c in _find_peaks(a, n_peaks, min_separation=max(3, min(a.shape) // 100)):
        info = _peak_shape(a, (r, c), radius=max(4, min(a.shape) // 60))
        info = {"row": r, "col": c, **info}
        if "centroid_index" in info:
            info["centroid_row_col"] = info.pop("centroid_index")
            info["fwhm_row_col_px"] = info.pop("fwhm_index")
        if beam_center is not None:
            info["distance_from_beam_center_px"] = round(float(np.hypot(r - beam_center[0], c - beam_center[1])), 1)
        peaks.append(info)
    out = {"stats": _stats(a), "peaks": peaks, "coordinates": "row (top->bottom), col (left->right), 0-based pixels"}
    if box is not None:
        r0, r1, c0, c1 = (int(v) for v in box)
        sub = a[max(0, r0):r1, max(0, c0):c1]
        out["box"] = {"rows": [r0, r1], "cols": [c0, c1], **_box_stats(sub)}
    return out


def _box_stats(sub: np.ndarray) -> dict:
    v = sub[np.isfinite(sub)]
    if v.size == 0:
        return {"pixels": 0}
    return {"pixels": int(v.size), "sum": float(v.sum()), "mean": float(v.mean()), "max": float(v.max())}


def analyze_volume(volume: np.ndarray, axes: Sequence[np.ndarray], space: str = "q",
                   n_peaks: int = 5, box: Optional[Sequence[Sequence[float]]] = None) -> dict:
    """Statistics and brightest peaks of the regridded volume, in axis units (Q or HKL)."""
    a = np.asarray(volume, dtype=np.float64)
    axes = [np.asarray(ax, dtype=np.float64) for ax in axes]
    names = {"q": ("Qx", "Qy", "Qz"), "hkl": ("H", "K", "L"), "index": ("z", "y", "x")}.get(space.lower(), ("x", "y", "z"))
    unit = {"q": "1/Angstrom", "hkl": "r.l.u.", "index": "voxels"}.get(space.lower(), "axis units")
    steps = [float(ax[1] - ax[0]) if ax.size > 1 else 0.0 for ax in axes]
    n_peaks = max(1, min(int(n_peaks), MAX_PEAKS))
    peaks = []
    for idx in _find_peaks(a, n_peaks, min_separation=max(2, min(a.shape) // 40)):
        info = _peak_shape(a, idx, radius=max(3, min(a.shape) // 30))
        p = {names[i]: round(float(axes[i][idx[i]]), 5) for i in range(3)}
        p.update(value=info["value"], local_background=info["local_background"],
                 integrated_above_bg=info["integrated_above_bg"])
        if "centroid_index" in info:
            p["centroid"] = {names[i]: round(float(np.interp(info["centroid_index"][i], np.arange(axes[i].size), axes[i])), 5)
                             for i in range(3)}
            p["fwhm"] = {
                names[i]: None if info["fwhm_index"][i] is None else round(info["fwhm_index"][i] * abs(steps[i]), 5)
                for i in range(3)
            }
        if space.lower() in ("q", "hkl"):
            p["norm"] = round(float(np.sqrt(sum(p[n] ** 2 for n in names))), 5)
        peaks.append(p)
    out = {
        "space": space,
        "units": unit,
        "axes_range": {names[i]: [round(float(axes[i].min()), 5), round(float(axes[i].max()), 5)] for i in range(3)},
        "stats": _stats(a),
        "peaks": peaks,
    }
    if box is not None:
        sl = []
        for i, (lo, hi) in enumerate(box):
            lo, hi = sorted((float(lo), float(hi)))
            i0, i1 = np.searchsorted(axes[i], lo), np.searchsorted(axes[i], hi, side="right")
            sl.append(slice(int(i0), int(i1)))
        out["box"] = {"ranges": {names[i]: list(map(float, sorted(box[i]))) for i in range(3)}, **_box_stats(a[tuple(sl)])}
    return out


def encode_jpeg(rgb: np.ndarray, max_edge: int = 768, quality: int = 85) -> str:
    """Encode an (H, W, 3) uint8 array as a JPEG data URL, downscaled to ``max_edge``."""
    from PIL import Image

    img = Image.fromarray(np.ascontiguousarray(rgb[..., :3]).astype(np.uint8), mode="RGB")
    scale = max_edge / float(max(img.size))
    if scale < 1.0:
        img = img.resize((max(1, round(img.width * scale)), max(1, round(img.height * scale))), Image.LANCZOS)
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=quality)
    return "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode("ascii")


def frame_to_rgb(frame: np.ndarray, log: bool = True, colormap: str = "viridis") -> np.ndarray:
    """Render a detector frame with robust contrast and a colormap (row 0 at the top)."""
    from voxel.visualization.colormaps import _cmap_rgb, _robust_percentiles

    a = np.asarray(frame, dtype=np.float32)
    a = np.log1p(np.maximum(a, 0)) if log else a
    lo, hi = _robust_percentiles(a, (1.0, 99.8))
    t = np.clip((np.nan_to_num(a, nan=lo) - lo) / (hi - lo or 1.0), 0, 1)
    lut = _cmap_rgb(colormap, 256)
    if lut is None:
        g = (t * 255).astype(np.uint8)
        return np.stack([g, g, g], axis=-1)
    return (lut[(t * 255).astype(int)] * 255).astype(np.uint8)
