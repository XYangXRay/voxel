"""Regression tests for voxel.services.beam_center on synthetic SAXS/WAXS frames."""

import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from voxel.services.beam_center import estimate_beam_center  # noqa: E402


def synth(shape, center, radii, widths=None, amps=None, noise=True, beamstop=True, gaps=True,
          aniso=0.0, seed=0):
    """Rings on a SAXS-like power-law background, with optional beam stop, gaps and Poisson noise."""
    rng = np.random.default_rng(seed)
    h, w = shape
    y, x = np.mgrid[0:h, 0:w].astype(float)
    cy, cx = center
    r = np.hypot(y - cy, x - cx)
    img = 2e4 / (1.0 + (r / 30.0) ** 2.5) + 5.0
    phi = np.arctan2(y - cy, x - cx)
    for i, r0 in enumerate(radii):
        wd = (widths or [3.0] * len(radii))[i]
        amp = (amps or [200.0] * len(radii))[i]
        texture = 1.0 + aniso * np.cos(2 * phi + i)  # anisotropic arcs (textured sample)
        img += amp * texture * np.exp(-((r - r0) ** 2) / (2 * wd**2))
    if noise:
        img = rng.poisson(img).astype(float)
    if beamstop:
        img[r < 25] = 0.0
        img[(np.abs(x - cx) < 6) & (y < cy)] = 0.0  # beam-stop arm
    if gaps:
        for gx in range(w // 3, w, w // 3):
            img[:, gx:gx + 7] = -1.0  # module gaps
        img[h // 2:h // 2 + 17, :] = -1.0
    return img


CASES = {
    # name: (shape, true (row, col), radii, kwargs)
    "saxs_centered": ((600, 700), (300.3, 260.7), [80, 150, 230], {}),
    "saxs_offset": ((600, 700), (120.4, 540.2), [60, 140, 260, 380], {}),
    "waxs_center_off_detector": ((500, 600), (-60.0, 310.5), [180, 260, 340, 420], {}),
    "textured_arcs": ((600, 600), (310.6, 290.2), [90, 170, 250], {"aniso": 0.8}),
    "weak_rings_noisy": ((600, 600), (280.0, 330.0), [100, 200], {"amps": [25.0, 15.0], "widths": [4.0, 5.0]}),
}


def test_beam_center_synthetic(verbose=False):
    worst = 0.0
    for name, (shape, true, radii, kw) in CASES.items():
        img = synth(shape, true, radii, **kw)
        t0 = time.perf_counter()
        res = estimate_beam_center(img)
        dt = time.perf_counter() - t0
        err = float(np.hypot(res.row - true[0], res.col - true[1]))
        worst = max(worst, err)
        if verbose:
            print(f"RESULT {name:<26} true=({true[0]:.1f},{true[1]:.1f}) est=({res.row:.2f},{res.col:.2f}) "
                  f"err={err:.2f}px q={res.quality:.2f} contrast={res.contrast:.2f} unc={res.uncertainty_px} "
                  f"rings={[round(r) for r in res.ring_radii_px]} {dt:.1f}s")
        assert err < 1.0, f"{name}: error {err:.2f}px"
        assert res.reliable, f"{name}: correct center not flagged reliable"
    # A pattern with no rings must not be reported as reliable.
    noise = np.random.default_rng(1).poisson(50.0, (400, 400)).astype(float)
    res = estimate_beam_center(noise)
    if verbose:
        print(f"RESULT pure_noise                 est=({res.row:.1f},{res.col:.1f}) contrast={res.contrast:.2f} "
              f"reliable={res.reliable}")
    assert not res.reliable, "pure noise flagged reliable"
    # Guess + search radius path.
    img = synth((600, 700), (300.3, 260.7), [80, 150, 230])
    res = estimate_beam_center(img, guess=(310, 250), search_radius=30)
    assert np.hypot(res.row - 300.3, res.col - 260.7) < 1.0
    if verbose:
        print(f"RESULT worst error {worst:.2f}px")


if __name__ == "__main__":
    test_beam_center_synthetic(verbose=True)
    print("OK")
