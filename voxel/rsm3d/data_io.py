#!/usr/bin/env python3
import contextlib
import numbers
import os
import re
import warnings
from pathlib import Path
from typing import Tuple

import h5py
import numpy as np
import pandas as pd
import tifffile
import vtk
import yaml
from vtk.util import numpy_support

try:
    import dask.dataframe as dd
    from dask import delayed

    DASK_AVAILABLE = True
except ImportError:
    DASK_AVAILABLE = False

from .spec_parser import SpecParser


# =============================================================================
# DATA PIPELINE OVERVIEW: from raw input files to a reciprocal-space map (RSM)
# =============================================================================
# The RSM pipeline has three stages, and the first two live in this module:
#
#   1. LOAD (this file): turn the user's input files into a uniform table.
#        * ExperimentSetup.from_yaml(...) parses the YAML setup file for the
#          detector geometry (distance, pixel pitch, beam center, pixel counts)
#          and the photon energy/wavelength.
#        * A loader (RSMDataLoader_ISR, RSMDataloader_CMS or the tiled-based
#          RSMDataLoader_CSX) reads the detector
#          frames plus their per-frame metadata (goniometer angles,
#          scan numbers, and a UB orientation matrix), and returns the triple
#          (setup, UB, df). `df` has one row per detector frame: a 2D intensity
#          image ("intensity") together with the motor angles for that frame.
#
#   2. BUILD (rsm3d.py): RSMBuilder.compute_full() uses xrayutilities to convert
#        every detector pixel of every frame into a reciprocal-space coordinate
#        (Q in Å⁻¹, or HKL via the UB matrix). RSMBuilder.regrid_xu() then bins
#        that scattered point cloud onto a regular 3D grid -> a dense volume.
#
#   3. VISUALIZE / EXPORT: the dense 3D volume is rendered or written to disk.
#
# SAME CORE, TWO FRONT-ENDS:
#   The napari plugin (data_viz.py) and the trame web app (web_app.py) share
#   stages 1 and 2 verbatim -- both call these loaders and RSMBuilder. They only
#   diverge at stage 3:
#     * napari (data_viz.RSMNapariViewer): hands the NumPy volume to
#       `viewer.add_image(..., scale=, translate=)`; napari owns the GPU volume
#       rendering, camera, colormap and contrast in a desktop Qt window.
#     * trame + VTK (web_app.py): wraps the SAME NumPy volume in a
#       `vtkImageData` (axis spacing/origin taken from the regrid axes), feeds a
#       `vtkSmartVolumeMapper` / `vtkVolume` with explicit color + opacity
#       transfer functions, renders OFF-SCREEN on the server, and streams the
#       frames to the browser through trame's `VtkRemoteView`. Same data, but
#       the transfer functions/colormap are built by hand instead of by napari,
#       and rendering is server-side and remote rather than local.
#
# write_rsm_volume_to_vtr() (bottom of this file) is the export path used by the
# web app's "Export VTR" button; it serializes the same volume to a VTK file.
# =============================================================================


class RSMDataLoader_ISR:
    """
    Load and merge SPEC metadata with TIFF intensity frames.
    Provides (setup, UB, merged DataFrame).
    """

    def __init__(
        self,
        spec_file: str,
        setup_file: str,
        tiff_dir: str,
        *,
        use_dask: bool = False,
        process_hklscan_only: bool = False,
        selected_scans=None,
    ):
        self.spec_file = spec_file
        self.setup_file = setup_file
        self.tiff_dir = tiff_dir
        self.use_dask = use_dask
        self.process_hklscan_only = process_hklscan_only
        self.selected_scans = selected_scans

    def load(self):
        # ISR mode = SPEC + TIFF. Three sources are joined here:
        #   (a) ExperimentSetup: detector geometry + wavelength from the YAML.
        #   (b) SpecParser: per-frame metadata (goniometer angles, scan/data
        #       numbers, UB matrix) parsed from the SPEC log.
        #   (c) ReadFrame: the raw 2D intensity images from the TIFF directory.
        # The output (setup, UB, df) is exactly what RSMBuilder consumes, and is
        # identical whether this runs under napari or under the trame web app.
        setup = ExperimentSetup.from_yaml(self.setup_file)
        exp = SpecParser(
            self.spec_file, self.setup_file, selected_scans=self.selected_scans
        )
        df_meta = exp.to_pandas()
        df_meta["scan_number"] = df_meta["scan_number"].astype(int)
        df_meta["data_number"] = df_meta["data_number"].astype(int)

        selected_list: list[int] = []
        wanted: set[int] | None = None
        if self.selected_scans is not None:
            if isinstance(self.selected_scans, numbers.Integral):
                selected_list = [int(self.selected_scans)]
            else:
                try:
                    selected_list = [int(s) for s in self.selected_scans]
                except TypeError:
                    selected_list = [int(self.selected_scans)]
            wanted = set(selected_list)
            df_meta = df_meta[df_meta["scan_number"].isin(wanted)]
            if df_meta.empty:
                raise ValueError("No metadata rows match selected_scans.")

        # 2. Load TIFF frames
        rd = ReadFrame(self.tiff_dir, use_dask=self.use_dask)
        df_int = rd.load_data()

        # 3. If selected_scans provided, prune TIFF frames before merge
        if wanted is not None:
            df_int = df_int[df_int["scan_number"].isin(wanted)]
            if len(df_int) == 0:
                raise ValueError("No TIFF frames match selected_scans.")

        # 4. Merge only the needed scans
        # Join metadata rows with their matching TIFF frame on (scan, data).
        # After this, each row carries both the angles AND the 2D image, which
        # is the per-frame structure RSMBuilder.compute_full() iterates over.
        df = pd.merge(
            df_meta, df_int, on=["scan_number", "data_number"], how="inner"
        )
        if df.empty:
            raise ValueError("No frames after merging metadata and TIFF data.")

        # 5. Now apply hklscan filtering (order changed per requirement)
        if self.process_hklscan_only:
            df = df[df["type"].str.lower().fillna("") == "hklscan"]
            if df.empty:
                raise ValueError(
                    "No frames remain after applying hklscan filter."
                )

        df = df.reset_index(drop=True)

        fallback_ub = np.asarray(exp.crystal.UB, dtype=np.float64)

        # Resolve a default UB matrix, preferring scan-specific entries when a selection is provided.
        def _resolve_default_ub(
            df_frames: pd.DataFrame, scans_to_check: list[int]
        ) -> np.ndarray:
            if "ub" not in df_frames.columns:
                if scans_to_check:
                    raise ValueError(
                        "SPEC metadata is missing UB matrices for the selected scans."
                    )
                return fallback_ub

            def _scan_ub(scan_id: int) -> np.ndarray | None:
                rows = df_frames[df_frames["scan_number"] == scan_id]
                if rows.empty:
                    return None
                candidates = []
                for val in rows["ub"]:
                    if val is None:
                        continue
                    arr = np.asarray(val, dtype=np.float64)
                    if arr.shape != (3, 3):
                        continue
                    candidates.append(arr)
                if not candidates:
                    return None
                base = candidates[0]
                for other in candidates[1:]:
                    if not np.allclose(base, other):
                        raise ValueError(
                            f"Inconsistent UB matrices encountered within scan {scan_id}."
                        )
                return base

            if scans_to_check:
                for scan_id in scans_to_check:
                    scan_ub = _scan_ub(scan_id)
                    if scan_ub is not None:
                        return scan_ub.copy()
                raise ValueError(
                    "Failed to locate a UB matrix for the requested scan(s)."
                )

            for scan_id in df_frames["scan_number"].unique():
                scan_ub = _scan_ub(int(scan_id))
                if scan_ub is not None:
                    return scan_ub.copy()
            return fallback_ub

        UB = _resolve_default_ub(df, selected_list)

        # The canonical RSM input triple consumed by RSMBuilder:
        #   setup -> detector geometry + wavelength (for the pixel->Q mapping)
        #   UB    -> 3x3 orientation matrix (maps Q -> HKL)
        #   df    -> one row per frame: 2D "intensity" image + motor angles
        return setup, UB, df


class RSMDataloader_CMS:
    """
    CMS TIFF loader using pathlib + pandas.

    Behavior:
    - Automatically detects .tif/.tiff files
    - Extracts 6 or 7 digit non-zero scan number
    - If filename contains phi OR th → use that value as TH
    - phi column is always 0.0
    - If no angle found in any file → synthesize TH using:
          th = (scan_number - first_scan) * angle_step
    - Returns: setup, UB (identity), df
    """

    SCAN_REGEX = r"(?<!\d)([1-9]\d{5,6})(?!\d)"
    PHI_REGEX = r"phi[-_]?(-?\d+(?:\.\d+)?)"
    TH_REGEX = r"th[-_]?(-?\d+(?:\.\d+)?)"

    def __init__(
        self,
        setup_file: str,
        tiff_dir: str,
        *,
        use_dask: bool = False,  # kept for compatibility
        selected_scans=None,
        crop_window: Tuple[Tuple[int, int], Tuple[int, int]] | None = None,
        angle_step: float = 1.0,
    ):
        self.setup_file = setup_file
        self.tiff_dir = Path(tiff_dir)
        self.use_dask = use_dask
        self.selected_scans = selected_scans
        self.crop_window = crop_window
        self.angle_step = float(angle_step)

    # ---------------------------------------------------------------------
    # Crop helper
    # ---------------------------------------------------------------------
    @staticmethod
    def _crop_image(image, crop_window):
        arr = np.asarray(image)
        (r0, r1), (c0, c1) = crop_window
        return arr[r0:r1, c0:c1]

    # ---------------------------------------------------------------------
    # Load
    # ---------------------------------------------------------------------
    def load(self):
        setup = ExperimentSetup.from_yaml(self.setup_file)

        if not self.tiff_dir.exists():
            raise ValueError(
                f"RSMDataloader_CMS: directory not found: {self.tiff_dir}"
            )

        files = sorted(
            list(self.tiff_dir.glob("*.tif"))
            + list(self.tiff_dir.glob("*.tiff"))
        )

        if not files:
            raise ValueError("RSMDataloader_CMS: no TIFF files found.")

        df_meta = pd.DataFrame({"path": files})
        df_meta["fname"] = df_meta["path"].apply(lambda p: p.name)

        # Extract scan number
        df_meta["scan_number"] = df_meta["fname"].str.extract(
            self.SCAN_REGEX, expand=False
        )

        df_meta = df_meta.dropna(subset=["scan_number"])
        if df_meta.empty:
            raise ValueError(
                "RSMDataloader_CMS: no valid scan numbers detected."
            )

        df_meta["scan_number"] = df_meta["scan_number"].astype(int)

        # Extract angles (phi OR th) → always assign to TH
        phi_extract = df_meta["fname"].str.extract(
            self.PHI_REGEX, expand=False
        )

        th_extract = df_meta["fname"].str.extract(self.TH_REGEX, expand=False)

        # Prefer th if present, otherwise phi
        df_meta["th"] = (
            th_extract.fillna(phi_extract).fillna(0.0).astype(float)
        )

        # Apply selected_scans filtering
        if self.selected_scans is not None:
            if isinstance(self.selected_scans, numbers.Integral):
                selected = {int(self.selected_scans)}
            else:
                selected = {int(s) for s in self.selected_scans}
            df_meta = df_meta[df_meta["scan_number"].isin(selected)]

            if df_meta.empty:
                raise ValueError(
                    "RSMDataloader_CMS: no TIFF frames match selected_scans."
                )

        df_meta = df_meta.sort_values(
            "scan_number", kind="stable"
        ).reset_index(drop=True)

        # Load intensity images
        intensities = []
        for path in df_meta["path"]:
            img = tifffile.imread(path)
            if self.crop_window is not None:
                img = self._crop_image(img, self.crop_window)
            intensities.append(img)

        # If ALL extracted angles are zero → synthesize TH
        if np.allclose(df_meta["th"].values, 0.0):
            first_scan = df_meta["scan_number"].min()
            df_meta["th"] = (df_meta["scan_number"] - first_scan).astype(
                float
            ) * self.angle_step

        # Final DataFrame (same structure as original CMS loader)
        # CMS frames have no SPEC log, so most goniometer angles are fixed at 0
        # and only "th" varies (one angle per scan). The column layout still
        # matches the ISR loader's output so RSMBuilder treats both identically.
        df = pd.DataFrame(
            {
                "scan_number": df_meta["scan_number"].values,
                "intensity": intensities,
                "tth": 0.0,
                "th": df_meta["th"].values,
                "chi": 0.0,
                "phi": 0.0,  # always zero for CMS
            }
        )

        # CMS provides no orientation matrix, so HKL is undefined; an identity
        # UB means "HKL == Q" downstream. Reciprocal-space maps in Q are still
        # fully valid; only the HKL-labeled view is not physically meaningful.
        UB = np.eye(3, dtype=float)
        return setup, UB, df


class RSMDataLoader_CDI:
    """
    CDI loader for Dectris Eiger NeXus files (e.g. CHX ``*_master.h5``).

    Each ``<run-uid>_<seq>_master.h5`` is one rocking-curve point. Its frames
    (``entry/data/data_*``, linked to ``*_data_00000N.h5``) are repeated
    exposures at the same angle and are summed into one image; pixels flagged
    by the detector pixel mask (or stored as the 2**32-1 overflow value) are
    set to 0. Detector distance, pixel size, beam center and energy come from
    the first selected master file, so no YAML setup file is needed.

    The goniometer fields in these files are not populated (all 0), so the
    rocking angle is synthesized from the sequence number:
        th = angle_start + (seq - first_selected_seq) * angle_step
    Returns: setup, UB (identity), df (same columns as the CMS loader).
    """

    MASTER_GLOB = "*_master.h5"
    SEQ_REGEX = r"_(\d+)_master\.h5$"
    _DET = "entry/instrument/detector"

    def __init__(
        self,
        data_dir: str,
        *,
        selected_scans=None,
        angle_start: float = 0.0,
        angle_step: float = 1.0,
        crop_window: Tuple[Tuple[int, int], Tuple[int, int]] | None = None,
        progress_callback=None,
    ):
        self.data_dir = Path(data_dir)
        self.selected_scans = selected_scans
        self.angle_start = float(angle_start)
        self.angle_step = float(angle_step)
        self.crop_window = crop_window
        self.progress_callback = progress_callback

    @classmethod
    def master_files(cls, data_dir) -> dict:
        """Map sequence number -> master file path for ``data_dir``."""
        pattern = re.compile(cls.SEQ_REGEX)
        found = {}
        for path in Path(data_dir).expanduser().glob(cls.MASTER_GLOB):
            match = pattern.search(path.name)
            if match:
                found[int(match.group(1))] = path
        return found

    @classmethod
    def _setup_from_master(cls, f) -> "ExperimentSetup":
        det = f[cls._DET]
        spec = det["detectorSpecific"]
        energy_ev = float(spec["photon_energy"][()])
        wavelength = None
        if "entry/instrument/beam/incident_wavelength" in f:
            wavelength = float(f["entry/instrument/beam/incident_wavelength"][()])
        return ExperimentSetup(
            distance=float(det["detector_distance"][()]),
            pitch=float(det["x_pixel_size"][()]),
            ycenter=int(round(float(det["beam_center_y"][()]))),
            xcenter=int(round(float(det["beam_center_x"][()]))),
            xpixels=int(spec["x_pixels_in_detector"][()]),
            ypixels=int(spec["y_pixels_in_detector"][()]),
            energy=energy_ev / 1000.0 if energy_ev > 0 else None,
            wavelength=wavelength if energy_ev <= 0 else None,
        )

    @classmethod
    def _summed_image(cls, f, mask) -> np.ndarray:
        total = None
        for name in sorted(f["entry/data"]):
            stack = np.asarray(f["entry/data"][name][()])
            if stack.ndim == 2:
                stack = stack[None]
            bad = stack >= np.iinfo(stack.dtype).max if stack.dtype.kind == "u" else ~np.isfinite(stack)
            frames = np.where(bad, 0, stack).astype(np.float64).sum(axis=0)
            total = frames if total is None else total + frames
        if total is None:
            raise ValueError("no frames in entry/data")
        if mask is not None and mask.shape == total.shape:
            total[mask] = 0.0
        return total.astype(np.float32)

    def load(self):
        try:
            import hdf5plugin  # noqa: F401  (registers the Eiger LZ4/bitshuffle filters)
        except ImportError as exc:
            raise ImportError("RSMDataLoader_CDI needs the 'hdf5plugin' package to read Eiger data.") from exc

        if not self.data_dir.expanduser().is_dir():
            raise ValueError(f"RSMDataLoader_CDI: directory not found: {self.data_dir}")
        files = self.master_files(self.data_dir)
        if not files:
            raise ValueError(f"RSMDataLoader_CDI: no '{self.MASTER_GLOB}' files in {self.data_dir}")

        seqs = sorted(files)
        if self.selected_scans is not None:
            if isinstance(self.selected_scans, numbers.Integral):
                wanted = {int(self.selected_scans)}
            else:
                wanted = {int(s) for s in self.selected_scans}
            seqs = [s for s in seqs if s in wanted]
            if not seqs:
                raise ValueError("RSMDataLoader_CDI: no master files match selected_scans.")

        setup = None
        mask = None
        images, runs, nframes = [], [], []
        for i, seq in enumerate(seqs):
            path = files[seq]
            try:
                with h5py.File(path, "r") as f:
                    if setup is None:
                        setup = self._setup_from_master(f)
                        mask_key = f"{self._DET}/detectorSpecific/pixel_mask"
                        if mask_key in f:
                            mask = np.asarray(f[mask_key][()]) != 0
                    nframes.append(int(f[f"{self._DET}/detectorSpecific/nimages"][()]))
                    img = self._summed_image(f, mask)
            except (OSError, KeyError, ValueError) as exc:
                raise ValueError(f"RSMDataLoader_CDI: cannot read {path.name}: {exc}") from exc
            if self.crop_window is not None:
                (r0, r1), (c0, c1) = self.crop_window
                img = img[r0:r1, c0:c1]
            images.append(img)
            runs.append(re.sub(self.SEQ_REGEX, "", path.name))
            if self.progress_callback is not None:
                self.progress_callback(i + 1, len(seqs))

        seq_arr = np.asarray(seqs, dtype=float)
        df = pd.DataFrame(
            {
                "scan_number": seqs,
                "intensity": images,
                "tth": 0.0,
                "th": self.angle_start + (seq_arr - seq_arr[0]) * self.angle_step,
                "chi": 0.0,
                "phi": 0.0,
                "run": runs,
                "nframes": nframes,
            }
        )
        df.attrs["cdi"] = {
            "runs": sorted(set(runs)),
            "frames_summed": int(sum(nframes)),
            "energy_keV": setup.energy_keV,
            "distance_m": setup.distance,
        }
        # No orientation matrix in the files: identity UB, i.e. HKL == Q.
        return setup, np.eye(3, dtype=float), df


_TILED_CLIENTS: dict = {}


class TiledLoginCancelled(Exception):
    pass


def _device_code_login(http_client, spec, on_code=None, cancel=None):
    """OAuth2 device-code login that reports (url, code, expires_s) via ``on_code``."""
    import time

    import httpx
    from tiled.client.utils import handle_error

    auth_endpoint = spec.links["auth_endpoint"]
    client_id = spec.links.get("client_id")
    token_endpoint = spec.links.get("token_endpoint")
    oauth2 = bool(client_id and token_endpoint)
    if oauth2:
        scopes = " ".join(sorted({"openid", "offline_access"} | set(spec.extra_scopes or [])))
        verification = handle_error(
            http_client.post(auth_endpoint, data={"client_id": client_id, "scope": scopes})
        ).json()
        url = next(
            verification[k]
            for k in ("verification_uri_complete", "verification_uri", "verification_url")
            if verification.get(k)
        )
    else:
        verification = handle_error(http_client.post(auth_endpoint)).json()
        token_endpoint = verification["verification_uri"]
        url = verification["authorization_uri"]
    expires = float(verification["expires_in"])
    if on_code is not None:
        on_code(url, verification["user_code"], expires)
    else:
        print(f"Visit {url} and enter the code {verification['user_code']}")

    deadline = time.monotonic() + expires
    interval = float(verification.get("interval", 5))
    while time.monotonic() < deadline:
        if cancel is not None and cancel.wait(interval):
            raise TiledLoginCancelled("Login cancelled.")
        if cancel is None:
            time.sleep(interval)
        grant = {"device_code": verification["device_code"],
                 "grant_type": "urn:ietf:params:oauth:grant-type:device_code"}
        if oauth2:
            resp = http_client.post(token_endpoint, data={**grant, "client_id": client_id})
        else:
            resp = http_client.post(token_endpoint, json=grant, auth=None)
        if resp.status_code == httpx.codes.BAD_REQUEST:
            body = resp.json()
            error = body.get("error") if oauth2 else (body.get("detail") or {}).get("error")
            if error == "authorization_pending":
                continue
            if error == "slow_down":
                interval += 5
                continue
            resp.raise_for_status()
        return handle_error(resp).json()
    raise TimeoutError("Login code expired; connect again.")


def tiled_connect(uri, *, api_key=None, on_code=None, cancel=None):
    """Connect to a tiled server (cached per uri/api_key).

    Uses an API key or cached login tokens when available; otherwise runs the
    device-code login, reporting the sign-in URL and code through
    ``on_code(url, code, expires_s)`` instead of the terminal.
    """
    key = (str(uri).rstrip("/"), api_key or None)
    if key in _TILED_CLIENTS:
        return _TILED_CLIENTS[key]
    from tiled.client.constructors import from_context
    from tiled.client.context import Context

    context, parts = Context.from_any_uri(key[0], api_key=api_key or None)
    providers = context.server_info.authentication.providers or []
    if not context.authenticated and providers:
        try:
            cached = context.use_cached_tokens()
        except Exception:
            context.http_client.auth = None
            cached = False
        if not cached:
            spec = next((p for p in providers if p.mode == "external"), None)
            if spec is None:
                raise RuntimeError("This tiled server uses password login; provide an API key.")
            tokens = _device_code_login(context.http_client, spec, on_code, cancel)
            context.configure_auth(tokens, remember_me=True)
    client = from_context(context, node_path_parts=parts)
    _TILED_CLIENTS[key] = client
    return client


def tiled_is_connected(uri, api_key=None) -> bool:
    return (str(uri).rstrip("/"), api_key or None) in _TILED_CLIENTS


# FastCCD pixel encoding (csxtools/src/fastccd.h)
_FCCD_GAIN_2 = 0x8000
_FCCD_GAIN_1 = 0xC000
_FCCD_BAD_PIXEL = 0x2000
_FCCD_PIXEL_MASK = 0x1FFF


def fastccd_correct(raw, dark=None, flat=None, gain=(1, 4, 8)):
    """NumPy port of ``csxtools.fastccd.correct_images`` (raw orientation).

    Decodes the gain bits, subtracts the per-gain dark ``dark[0..2]``
    (gain 8, 2, 1), multiplies by the gain factor and the flat field, and sets
    bad pixels to NaN. Returns float32 with the shape of ``raw``.
    """
    raw = np.asarray(raw).astype(np.uint16, copy=False)
    vals = (raw & _FCCD_PIXEL_MASK).astype(np.float32)
    g1 = (raw & _FCCD_GAIN_1) == _FCCD_GAIN_1
    g2 = ~g1 & ((raw & _FCCD_GAIN_2) == _FCCD_GAIN_2)
    if dark is None:
        dark = np.zeros((3,) + raw.shape[-2:], dtype=np.float32)
    dark = np.asarray(dark, dtype=np.float32)
    out = np.where(
        g1,
        gain[2] * (vals - dark[2]),
        np.where(g2, gain[1] * (vals - dark[1]), gain[0] * (vals - dark[0])),
    ).astype(np.float32, copy=False)
    if flat is not None:
        out *= np.asarray(flat, dtype=np.float32)
    out[(raw & _FCCD_BAD_PIXEL) == _FCCD_BAD_PIXEL] = np.nan
    return out


class RSMDataLoader_CSX:
    """
    CSX (NSLS-II 23-ID-1) loader: Bluesky runs read from a tiled server.

    Everything needed for the RSM is taken from the run metadata:
    runs are found by ``scan_id``; theta/delta/gamma per point (primary
    stream, else baseline); the UB from the ``tardis`` configuration; the
    photon energy as ``harmonic * (pgm_energy_setpoint + energy_shift)`` with
    ``energy_shift`` from the start document and the harmonic parsed from its
    ``purpose`` (e.g. "110 lam/3" -> 3); the beam center from
    ``fccd_intersection``; and the FastCCD darks (gain auto/x2/x1) as the
    dark runs closest in time with the same exposure. Distance and pixel size
    are not recorded at CSX (defaults 0.33 m, 30 um).

    Each scan point becomes one frame (its FastCCD frames are averaged).
    Images are gain-decoded and dark-subtracted like
    ``csxtools.helpers.fastccd.get_fastccd_images_sized`` ("beamline view",
    960 x 960, seen from the detector looking upstream), then
    transposed/flipped into the RSMBuilder convention (rows -> lab -z,
    columns -> lab +x).

    Geometry (``tardis``: hklpy E6C with theta->mu, delta->gamma, gamma->delta):
    theta rotates the sample about libhkl +z, delta (in-plane 2theta) and
    gamma (out-of-plane) rotate the detector about +z and -y. In the
    RSMBuilder lab frame (beam +y) these are sample 'z+' and detector
    ('z+', 'x+'); use ``RSMDataLoader_CSX.BUILDER_KWARGS``. The hklpy UB
    (includes 2pi) is rotated into the same frame.

    Frame columns: ``th`` = theta, ``tth`` = delta, ``tth2`` = gamma,
    ``chi`` = ``phi`` = 0, ``energy`` (eV) and ``wavelength`` (Angstrom, used
    per frame so fixed-Q energy scans map correctly). ``df.attrs["csx"]``
    holds the per-scan metadata that was used.

    Parameters
    ----------
    scans : int | Iterable[int]
        CSX ``scan_id``(s), e.g. ``range(149289, 149319)``. In a series, dark
        runs (``fccd.image == 'dark'``) and flatfield runs (``purpose ==
        'flatfield'``) are not loaded as frames; a flatfield run in the
        series is used as the flat field.
    catalog : tiled container, optional
        Already-connected ``csx/raw`` container. If omitted, connects to
        ``uri`` + ``path`` (NSLS-II login may be required).
    beam_center : (V, H), optional
        Overrides ``fccd_intersection`` (beamline-view pixel of delta = gamma = 0).
    energy_eV, energy_offset_eV, harmonic : optional
        Override the monochromator energy, ``energy_shift`` and the harmonic.
    ub : (3, 3) array, optional
        Overrides ``tardis_UB`` (libhkl frame, includes 2pi).
    dark_scans : (auto, x2, x1) scan ids, optional
        Overrides the automatic dark search (None entries are skipped).
    dark : (3, Y, X) array, optional
        Precomputed darks in raw orientation (overrides dark_scans/auto).
    auto_dark : bool
        Search for darks when none are given.
    flat : (Y, X) array, optional
        Flat field in raw orientation.
    flat_scan : int, optional
        Flatfield run to compute ``flat`` from (csxtools ``calculate_flatfield``).
    normalize_exposure : bool
        Divide each frame by the FastCCD exposure time (ADU/s) so scans with
        different counting times can be combined.
    progress_callback : callable(done, total), optional
        Called after each scan point is read.
    """

    TILED_URI = "https://tiled.nsls2.bnl.gov"
    TILED_PATH = "csx/raw"
    ENERGY_KEYS = ("pgm_energy_setpoint", "pgm_energy_readback", "pgm_energy")
    DARK_GAINS = ("auto", "x2", "x1")
    BUILDER_KWARGS = {
        "sample_axes": ("z+", "x+", "y+"),
        "detector_axes": ("z+", "x+"),
        "ub_includes_2pi": True,
    }
    # libhkl lab frame (x: beam, z: theta axis) -> RSMBuilder frame (y: beam)
    _HKL_TO_LAB = np.array([[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]])
    _HARMONIC_RE = re.compile(r"lam(?:bda)?\s*/\s*(\d+)", re.IGNORECASE)

    def __init__(
        self,
        scans,
        *,
        catalog=None,
        uri: str = TILED_URI,
        path: str = TILED_PATH,
        api_key: str | None = None,
        detector: str = "fccd",
        distance: float = 0.33,
        pitch: float = 30e-6,
        beam_center: Tuple[float, float] | None = None,
        energy_eV: float | None = None,
        energy_offset_eV: float | None = None,
        harmonic: int | None = None,
        ub=None,
        dark_scans=None,
        dark=None,
        auto_dark: bool = True,
        dark_search_s: float = 1800.0,
        flat=None,
        flat_scan: int | None = None,
        auto_flat: bool = True,
        normalize_exposure: bool = True,
        gain=(1, 4, 8),
        workers: int = 6,
        progress_callback=None,
    ):
        if isinstance(scans, numbers.Integral):
            scans = [scans]
        self.scans = [int(s) for s in scans]
        if not self.scans:
            raise ValueError("RSMDataLoader_CSX: no scans given.")
        self.catalog = catalog
        self.uri = uri
        self.path = path
        self.api_key = api_key
        self.detector = detector
        self.distance = float(distance)
        self.pitch = float(pitch)
        self.beam_center = beam_center
        self.energy_eV = energy_eV
        self.energy_offset_eV = energy_offset_eV
        self.harmonic = harmonic
        self.ub = ub
        self.dark_scans = dark_scans
        self.dark = dark
        self.auto_dark = bool(auto_dark)
        self.dark_search_s = float(dark_search_s)
        self.flat = flat
        self.flat_scan = flat_scan
        self.auto_flat = bool(auto_flat)
        self.normalize_exposure = bool(normalize_exposure)
        self.gain = tuple(gain)
        self.workers = max(1, int(workers))
        self.progress_callback = progress_callback

    # ------------------------------------------------------------------
    # tiled access (works with old "data"-container and newer flat streams)
    # ------------------------------------------------------------------
    def _connect(self):
        if self.catalog is None:
            node = tiled_connect(self.uri, api_key=self.api_key)
            for part in filter(None, self.path.split("/")):
                node = node[part]
            self.catalog = node
        return self.catalog

    def _find_run(self, scan):
        cat = self._connect()
        if not hasattr(cat, "search"):
            return cat[scan]
        from tiled.queries import Key

        hits = cat.search(Key("scan_id") == int(scan))
        if len(hits) == 0:
            raise ValueError(f"RSMDataLoader_CSX: scan_id {scan} not found.")
        return hits.values().last()

    def _find_runs(self, scans):
        """{scan_id: run} for all requested scans (one range query on tiled)."""
        cat = self._connect()
        wanted = set(scans)
        if not hasattr(cat, "search"):
            return {s: cat[s] for s in scans}
        from tiled.queries import Key

        hits = cat.search(Key("scan_id") >= min(wanted)).search(Key("scan_id") <= max(wanted))
        runs = {}
        for run in hits.values():
            sid = run.metadata["start"].get("scan_id")
            if sid in wanted:
                runs[int(sid)] = run
        missing = sorted(wanted - set(runs))
        if missing:
            raise ValueError(f"RSMDataLoader_CSX: scan_id(s) not found: {missing}")
        return runs

    def _run_kind(self, run):
        start = run.metadata.get("start", {})
        if (start.get(self.detector) or {}).get("image") == "dark":
            return "dark"
        if str(start.get("purpose") or "").strip().lower() == "flatfield":
            return "flatfield"
        return "light"

    @staticmethod
    def _stream(run, name):
        stream = run[name]
        return stream["data"] if "data" in stream else stream

    @staticmethod
    def _read(node):
        if hasattr(node, "read"):
            node = node.read()
        return np.asarray(getattr(node, "values", node))

    @staticmethod
    def _config(run, device):
        """Configuration of ``device`` from the primary, else baseline, descriptor."""
        for stream in ("primary", "baseline"):
            if stream not in run:
                continue
            md = run[stream].metadata or {}
            for desc in md.get("descriptors") or [md]:
                conf = (desc.get("configuration") or {}).get(device)
                if conf and conf.get("data"):
                    return conf["data"]
        return {}

    def _value(self, run, key, npts):
        """Per-point values from the primary stream, else the baseline reading."""
        prim = self._stream(run, "primary")
        if key in prim:
            return self._read(prim[key]).astype(float).reshape(-1)[:npts]
        if "baseline" in run:
            base = self._stream(run, "baseline")
            if key in base:
                return np.full(npts, float(self._read(base[key]).reshape(-1)[0]))
        return None

    # ------------------------------------------------------------------
    # FastCCD images
    # ------------------------------------------------------------------
    def _concat_cols(self, img, conf):
        """Remove the virtual columns between the two FastCCD halves."""
        total = img.shape[-1]
        rows, offset = conf.get(f"{self.detector}_fccd1_rows"), conf.get(f"{self.detector}_fccd1_row_offset")
        if rows is not None and offset is not None:
            rows, offset = int(rows), int(offset)
            l0, l1 = offset + 1, rows + offset
            r0, r1 = total - offset - rows, total - offset + 1
        elif total > 1001:
            l0, l1, r0, r1 = 486, 966, 1034, 1514
        elif total == 1000:
            l0, l1, r0, r1 = 7, 486, 514, 995
        else:
            return img
        return np.concatenate((img[..., l0:l1], img[..., r0:r1]), axis=-1)

    def _find_darks(self, run):
        """scan_ids of the closest successful dark runs (auto, x2, x1) with the same exposure."""
        cat = self._connect()
        if not hasattr(cat, "search"):
            return None
        from tiled.queries import Key

        t0 = float(run.metadata["start"]["time"])
        exp = self._config(run, self.detector).get(f"{self.detector}_cam_acquire_time")
        near = cat.search(Key("time") > t0 - self.dark_search_s).search(
            Key("time") < t0 + self.dark_search_s
        ).search(Key(f"{self.detector}.image") == "dark")
        found = []
        for g in self.DARK_GAINS:
            best = None
            for dark_run in near.search(Key(f"{self.detector}.gain") == g).values():
                md = dark_run.metadata
                if (md.get("stop") or {}).get("exit_status") != "success":
                    continue
                if exp is not None:
                    dexp = self._config(dark_run, self.detector).get(f"{self.detector}_cam_acquire_time")
                    if dexp is None or abs(float(dexp) - float(exp)) > 0.002:
                        continue
                dt = abs(float(md["start"]["time"]) - t0)
                if best is None or dt < best[0]:
                    best = (dt, int(md["start"]["scan_id"]))
            found.append(best[1] if best else None)
        return tuple(found) if any(s is not None for s in found) else None

    def _darks(self, dark_scans):
        planes = [None, None, None]
        for i, scan in enumerate(list(dark_scans)[:3]):
            if scan is None:
                continue
            node = self._stream(self._find_run(int(scan)), "primary")[f"{self.detector}_image"]
            raw = self._read(node)
            frames = fastccd_correct(raw, gain=(1, 1, 1)).reshape((-1,) + raw.shape[-2:])
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", RuntimeWarning)
                planes[i] = np.nanmean(frames, axis=0)
        shape = next((p.shape for p in planes if p is not None), None)
        if shape is None:
            return None
        return np.stack([p if p is not None else np.zeros(shape, np.float32) for p in planes])

    def _point_image(self, node, i, conf, dark, flat=None, exposure=None):
        """Mean beamline-view image (V, H) of scan point ``i``."""
        raw = np.asarray(node[i])
        frames = fastccd_correct(raw, dark, flat, self.gain)
        frames = frames.reshape((-1,) + raw.shape[-2:])
        frames = self._concat_cols(np.rot90(frames, k=-1, axes=(-2, -1)), conf)
        ok = np.isfinite(frames)
        with np.errstate(invalid="ignore", divide="ignore"):
            img = (np.where(ok, frames, 0).sum(0) / ok.sum(0)).astype(np.float32)
        if exposure:
            img /= float(exposure)
        return img

    def _flat_from_run(self, run, dark, limits=(0.6, 1.4), chunk=20):
        """csxtools ``calculate_flatfield`` on a flatfield run (raw orientation)."""
        node = self._stream(run, "primary")[f"{self.detector}_image"]
        total = np.zeros(node.shape[-2:], np.float64)
        count = np.zeros(node.shape[-2:], np.int64)
        for p in range(int(node.shape[0])):
            nframes = int(node.shape[1]) if len(node.shape) > 3 else 1
            for a in range(0, nframes, chunk):
                raw = np.asarray(node[p, a:a + chunk] if len(node.shape) > 3 else node[p])
                img = fastccd_correct(raw, dark, None, self.gain).reshape((-1,) + raw.shape[-2:])
                ok = np.isfinite(img)
                total += np.where(ok, img, 0).sum(0)
                count += ok.sum(0)
        with np.errstate(invalid="ignore", divide="ignore"):
            mean = (total / count).astype(np.float32)
        # Median over illuminated pixels only: half of the CSX FastCCD is dead,
        # which would otherwise drag csxtools' median-based window to ~0.
        lit = mean[np.isfinite(mean) & (mean > 0.1 * np.nanpercentile(mean, 99))]
        lo, hi = np.median(lit) * np.asarray(limits)
        mean[(mean < lo) | (mean > hi)] = np.nan
        return (np.nanmean(mean) / mean).astype(np.float32)

    # ------------------------------------------------------------------
    # Load
    # ------------------------------------------------------------------
    def _ub_lab(self, ub_hkl):
        return self._HKL_TO_LAB @ np.asarray(ub_hkl, dtype=np.float64).reshape(3, 3)

    def _harmonic(self, start):
        if self.harmonic is not None:
            return int(self.harmonic)
        m = self._HARMONIC_RE.search(str(start.get("purpose") or ""))
        return int(m.group(1)) if m else 1

    def _scan_meta(self, scan, run):
        """Image node and the per-point angles/energy/UB of one scan."""
        start = run.metadata.get("start", {})
        prim = self._stream(run, "primary")
        key = f"{self.detector}_image"
        if key not in prim:
            raise ValueError(f"RSMDataLoader_CSX: scan {scan} has no '{key}' data.")
        node = prim[key]
        npts = int(node.shape[0])

        angles = {m: self._value(run, f"tardis_{m}", npts) for m in ("theta", "delta", "gamma")}
        missing = [m for m, v in angles.items() if v is None]
        if missing:
            raise ValueError(f"RSMDataLoader_CSX: scan {scan} lacks tardis {', '.join(missing)}.")

        if self.energy_eV is not None:
            mono = np.full(npts, float(self.energy_eV))
        else:
            mono = next(
                (v for v in (self._value(run, k, npts) for k in self.ENERGY_KEYS) if v is not None),
                None,
            )
            if mono is None:
                raise ValueError(f"RSMDataLoader_CSX: no beamline energy in scan {scan}; pass energy_eV.")
        shift = (
            float(self.energy_offset_eV)
            if self.energy_offset_eV is not None
            else float(start.get("energy_shift") or 0.0)
        )
        harmonic = self._harmonic(start)
        energy = harmonic * (mono + shift)

        ub = self.ub if self.ub is not None else self._config(run, "tardis").get("tardis_UB")
        if ub is None:
            raise ValueError(f"RSMDataLoader_CSX: scan {scan} has no tardis_UB; pass ub.")

        if self.dark is not None:
            dark_scans = None
        elif self.dark_scans:
            dark_scans = tuple(self.dark_scans)
        else:
            dark_scans = self._find_darks(run) if self.auto_dark else None

        conf = self._config(run, self.detector)
        exposure = conf.get(f"{self.detector}_cam_acquire_time")
        exposure = float(exposure) if exposure else None

        info = {
            "scan_id": scan,
            "plan_name": start.get("plan_name"),
            "purpose": start.get("purpose"),
            "sample": start.get("sample"),
            "npts": npts,
            "frames_per_point": int(np.prod(node.shape[1:-2])) if len(node.shape) > 3 else 1,
            "exposure_s": exposure,
            "energy_eV": [float(energy.min()), float(energy.max())],
            "energy_shift_eV": shift,
            "harmonic": harmonic,
            "beam_center": start.get(f"{self.detector}_intersection"),
            "dark_scans": dark_scans,
            "ub_hkl": np.asarray(ub, dtype=float).tolist(),
        }
        return {
            "run": run, "node": node, "npts": npts, "angles": angles, "energy": energy,
            "ub": self._ub_lab(ub), "dark_scans": dark_scans,
            "conf": conf, "exposure": exposure, "info": info,
        }

    def _dark_for(self, dark_scans, cache):
        if self.dark is not None:
            return np.asarray(self.dark, dtype=np.float32)
        if not dark_scans:
            return None
        if dark_scans not in cache:
            cache[dark_scans] = self._darks(dark_scans)
        return cache[dark_scans]

    def load(self):
        from concurrent.futures import ThreadPoolExecutor

        runs = self._find_runs(self.scans)
        kinds = {s: self._run_kind(runs[s]) for s in self.scans}
        light = [s for s in self.scans if kinds[s] == "light"]
        if not light:
            raise ValueError("RSMDataLoader_CSX: no light (data) runs among the requested scans.")
        skipped = {s: k for s, k in kinds.items() if k != "light"}

        dark_cache = {}
        flat, flat_scan = self.flat, self.flat_scan
        if flat is None and flat_scan is None and self.auto_flat:
            flat_scan = next((s for s in self.scans if kinds[s] == "flatfield"), None)
        if flat is None and flat_scan is not None:
            frun = runs.get(flat_scan) or self._find_run(flat_scan)
            fdarks = self.dark_scans or (self._find_darks(frun) if self.auto_dark else None)
            flat = self._flat_from_run(frun, self._dark_for(tuple(fdarks) if fdarks else None, dark_cache))

        metas = [self._scan_meta(scan, runs[scan]) for scan in light]
        total = sum(m["npts"] for m in metas)
        done = 0

        rows = []
        ubs = []
        view_shape = None
        for scan, meta in zip(light, metas):
            dark = self._dark_for(meta["dark_scans"], dark_cache)
            exposure = meta["exposure"] if self.normalize_exposure else None

            node, conf, angles, energy = meta["node"], meta["conf"], meta["angles"], meta["energy"]
            with ThreadPoolExecutor(max_workers=self.workers) as pool:
                futures = [
                    pool.submit(self._point_image, node, i, conf, dark, flat, exposure)
                    for i in range(meta["npts"])
                ]
                for i, fut in enumerate(futures):
                    img = fut.result()
                    done += 1
                    if self.progress_callback is not None:
                        self.progress_callback(done, total)
                    if view_shape is None:
                        view_shape = img.shape
                    elif img.shape != view_shape:
                        raise ValueError("RSMDataLoader_CSX: inconsistent image shapes across scans.")
                    rows.append(
                        {
                            "scan_number": scan,
                            "data_number": i + 1,
                            # beamline view -> builder view: B[i, j] = A[nV-1-j, nH-1-i]
                            "intensity": np.ascontiguousarray(img[::-1, ::-1].T),
                            "th": angles["theta"][i],
                            "chi": 0.0,
                            "phi": 0.0,
                            "tth": angles["delta"][i],
                            "tth2": angles["gamma"][i],
                            "energy": energy[i],
                            "wavelength": 12398.419843320026 / energy[i],
                        }
                    )
                    ubs.append(meta["ub"])

        if not rows:
            raise ValueError("RSMDataLoader_CSX: no frames loaded.")
        df = pd.DataFrame(rows)

        UB = ubs[0]
        if not all(np.allclose(u, UB) for u in ubs):
            df["ub"] = ubs

        n_v, n_h = view_shape
        beam_center = self.beam_center or next(
            (m["info"]["beam_center"] for m in metas if m["info"]["beam_center"] is not None), None
        )
        if beam_center is None:
            beam_center = ((n_v - 1) / 2.0, (n_h - 1) / 2.0)
        v0, h0 = (float(c) for c in beam_center)
        setup = ExperimentSetup(
            distance=self.distance,
            pitch=self.pitch,
            ycenter=round(n_h - 1 - h0),
            xcenter=round(n_v - 1 - v0),
            xpixels=n_v,
            ypixels=n_h,
            energy=float(np.mean(df["energy"])) / 1000.0,
        )
        df.attrs["csx"] = {
            "scans": [m["info"] for m in metas],
            "skipped": skipped,
            "flat_scan": flat_scan,
            "intensity_units": "ADU/s" if self.normalize_exposure else "ADU",
            "beam_center_view": [v0, h0],
            "distance_m": self.distance,
            "pitch_m": self.pitch,
        }
        return setup, UB, df


class ExperimentSetup:
    """
    Load experiment parameters from a YAML file. Wavelength is optional:
      • if energy is supplied (>0 keV), wavelength is computed from energy
      • if energy is omitted/null, a valid wavelength must be provided
      • sub-micrometer wavelengths (<1e-3) are interpreted as meters and converted to Å
    Required keys (either top-level or inside `ExperimentSetup:`):
      distance, pitch, ycenter, xcenter, xpixels, ypixels
    One of energy or wavelength must be present.
    """

    REQUIRED_KEYS = (
        "distance",
        "pitch",
        "ycenter",
        "xcenter",
        "xpixels",
        "ypixels",
        "energy",
    )

    def __init__(
        self,
        distance: float,
        pitch: float,
        ycenter: int,
        xcenter: int,
        xpixels: int,
        ypixels: int,
        energy: float | None = None,
        wavelength: float | None = None,
    ):
        self.distance = float(distance)
        self.pitch = float(pitch)
        self.ycenter = int(ycenter)
        self.xcenter = int(xcenter)
        self.xpixels = int(xpixels)
        self.ypixels = int(ypixels)

        if self.distance <= 0:
            raise ValueError("ExperimentSetup: 'distance' must be > 0")
        if self.pitch <= 0:
            raise ValueError("ExperimentSetup: 'pitch' must be > 0")
        if self.xpixels <= 0 or self.ypixels <= 0:
            raise ValueError(
                "ExperimentSetup: 'xpixels' and 'ypixels' must be > 0"
            )

        lam_input: float | None = None
        if wavelength is not None:
            if isinstance(wavelength, str):
                cleaned = wavelength.strip().lower()
                if cleaned not in {"", "none", "null"}:
                    try:
                        lam_input = float(wavelength)
                    except ValueError as exc:
                        raise ValueError(
                            "ExperimentSetup: wavelength must be numeric"
                        ) from exc
            else:
                lam_input = float(wavelength)

        if lam_input is not None and 0.0 < lam_input < 1e-3:
            lam_input *= 1e10

        self.energy = None
        self.energy_keV = None

        if energy is not None:
            self.energy = float(energy)
            self.energy_keV = self.energy
            if self.energy_keV <= 0:
                raise ValueError("ExperimentSetup: 'energy' (keV) must be > 0")
            self.wavelength = self._energy_keV_to_lambda_A(self.energy_keV)
        else:
            if lam_input is None or lam_input <= 0.0:
                raise ValueError(
                    "ExperimentSetup: wavelength must be provided and positive when energy is missing"
                )
            self.wavelength = lam_input
            self.energy_keV = self._lambda_A_to_energy_keV(self.wavelength)
            if self.energy_keV <= 0.0:
                raise ValueError(
                    "ExperimentSetup: derived energy from wavelength is non-positive"
                )
            self.energy = self.energy_keV

    @staticmethod
    def _energy_keV_to_lambda_A(E_keV: float) -> float:
        return 12.398419843320026 / float(E_keV)

    @staticmethod
    def _lambda_A_to_energy_keV(lambda_A: float) -> float:
        return 12.398419843320026 / float(lambda_A)

    @staticmethod
    def _to_float(value):
        if value is None:
            return None
        try:
            return float(value)
        except (TypeError, ValueError):
            try:
                return float(str(value).replace("_", "").strip())
            except Exception as exc:
                raise ValueError(
                    f"Expected float-compatible value, got {value!r}"
                ) from exc

    @staticmethod
    def _to_int(value):
        if value is None:
            return None
        try:
            return int(value)
        except (TypeError, ValueError):
            try:
                return int(float(str(value).replace("_", "").strip()))
            except Exception as exc:
                raise ValueError(
                    f"Expected int-compatible value, got {value!r}"
                ) from exc

    @classmethod
    def from_yaml(cls, path: str | Path):
        p = Path(path)
        if not p.is_file():
            raise FileNotFoundError(f"Experiment YAML not found: {p}")
        with p.open("r", encoding="utf-8") as f:
            doc = yaml.safe_load(f) or {}

        # Try new profile-based structure first (new metadata format)
        sec = None
        if isinstance(doc.get("profiles"), dict):
            # Find active profile or default to first available
            active_profile = doc.get("active_profile")
            profiles = doc["profiles"]

            if active_profile and active_profile in profiles:
                profile_data = profiles[active_profile]
            elif profiles:
                # fallback to first profile if active_profile not set
                active_profile = next(iter(profiles.keys()))
                profile_data = profiles[active_profile]
            else:
                profile_data = None

            if isinstance(profile_data, dict):
                sec = profile_data.get("ExperimentSetup", {})

        # Fallback to old flat structure if new structure not found
        if sec is None:
            sec = cls._extract_section(doc)

        merged = {}
        for k in cls.REQUIRED_KEYS + ("wavelength",):
            if k in sec:
                merged[k] = sec[k]
            elif k in doc:
                merged[k] = doc[k]

        missing = [
            k
            for k in cls.REQUIRED_KEYS
            if k != "energy" and merged.get(k) in (None, "", "None", "null")
        ]
        if missing:
            raise ValueError(f"Missing required keys in YAML: {missing}")

        energy_raw = merged.get("energy")
        if isinstance(energy_raw, str) and energy_raw.strip().lower() in {
            "",
            "none",
            "null",
        }:
            energy_raw = None

        wavelength_raw = merged.get("wavelength")
        if isinstance(
            wavelength_raw, str
        ) and wavelength_raw.strip().lower() in {"", "none", "null"}:
            wavelength_raw = None

        if energy_raw is None and wavelength_raw is None:
            raise ValueError(
                "Experiment YAML must provide either energy or wavelength."
            )

        params = {
            "distance": cls._to_float(merged["distance"]),
            "pitch": cls._to_float(merged["pitch"]),
            "ycenter": cls._to_int(merged["ycenter"]),
            "xcenter": cls._to_int(merged["xcenter"]),
            "xpixels": cls._to_int(merged["xpixels"]),
            "ypixels": cls._to_int(merged["ypixels"]),
            "energy": (
                cls._to_float(energy_raw) if energy_raw is not None else None
            ),
            "wavelength": (
                cls._to_float(wavelength_raw)
                if wavelength_raw is not None
                else None
            ),
        }
        return cls(**params)

    def __repr__(self):
        energy_display = (
            self.energy_keV if self.energy_keV is not None else "N/A"
        )
        return (
            f"<ExperimentSetup: distance={self.distance} m, pitch={self.pitch} m, "
            f"xcenter={self.xcenter}, ycenter={self.ycenter}, "
            f"xpixels={self.xpixels}, ypixels={self.ypixels}, "
            f"energy={energy_display} keV, wavelength={self.wavelength} Å>"
        )

    @staticmethod
    def _to_int(v):
        """Convert a value from YAML to an integer, handling common pitfalls."""
        if isinstance(v, str):
            cleaned = v.strip().lower()
            if cleaned in {"", "none", "null"}:
                return None
            try:
                return int(float(v))
            except ValueError as err:
                raise ValueError(f"Cannot convert to int: {v}") from err
        return int(v)

    @classmethod
    def _extract_section(cls, data: dict) -> dict:
        if not isinstance(data, dict):
            raise ValueError(
                "Top-level YAML must be a mapping of keys to values."
            )
        for key in ("ExperimentSetup", "experiment", "experiment_setup"):
            section = data.get(key)
            if isinstance(section, dict):
                return section
        if any(k in data for k in cls.REQUIRED_KEYS):
            return data
        for value in data.values():
            if isinstance(value, dict) and any(
                k in value for k in cls.REQUIRED_KEYS
            ):
                return value
        raise ValueError(
            "Could not locate experiment setup configuration in YAML; "
            "expected an 'ExperimentSetup' section or flat keys."
        )


class ReadFrame:
    """
    Scan a directory for TIFF files, capture scan/data numbers, store 2D arrays.
    """

    def __init__(self, directory, pattern=None, use_dask=False):
        r"""
        Parameters
        ----------
        directory : str
            Root directory containing TIFF frames.
        pattern : str | None, optional
            Regex with two capturing groups for scan_number and data_number.
            Defaults to r"^(?:[^_]+_)*(\d+)_(\d+)_.*\.tiff$".
        use_dask : bool, optional
            Enable Dask-backed loading when the dependency is available.
        """
        self.directory = directory
        self.use_dask = use_dask and DASK_AVAILABLE
        if use_dask and not DASK_AVAILABLE:
            raise ImportError(
                "Dask libraries not found. Install dask to use Dask functionality."
            )
        default_pattern = r"^(?:[^_]+_)*(\d+)_(\d+)_.*\.tiff$"
        pattern_str = pattern or default_pattern
        self._pattern = re.compile(pattern_str)

    def _process_file(self, fname):
        match = self._pattern.match(fname)
        if not match:
            return None

        numeric_groups = [
            g
            for g in (match.groups() or ())
            if g and re.fullmatch(r"-?\d+", g)
        ]
        if not numeric_groups:
            return None
        path = os.path.join(self.directory, fname)
        img = tifffile.imread(path)

        if len(numeric_groups) == 1:
            scan_number = int(numeric_groups[0])
            return pd.DataFrame(
                [
                    {
                        "scan_number": scan_number,
                        "intensity": img,
                    }
                ]
            )

        scan_number = int(numeric_groups[0])
        data_number = int(numeric_groups[1])
        return pd.DataFrame(
            [
                {
                    "scan_number": scan_number,
                    "data_number": data_number,
                    "intensity": img,
                }
            ]
        )

    def load_data(self):
        files = [
            f for f in os.listdir(self.directory) if self._pattern.match(f)
        ]
        if not files:
            return pd.DataFrame(
                columns=["scan_number", "data_number", "intensity"]
            )

        valid_files = []
        group_counts = set()
        for fname in files:
            sample_match = self._pattern.match(fname)
            numeric_groups = (
                [
                    g
                    for g in (sample_match.groups() or ())
                    if g and re.fullmatch(r"-?\d+", g)
                ]
                if sample_match
                else []
            )
            if not numeric_groups:
                raise ValueError(
                    f"Filename '{fname}' does not produce integer capture groups with the provided pattern."
                )
            group_counts.add(1 if len(numeric_groups) == 1 else 2)
            valid_files.append(fname)

        if not valid_files:
            return pd.DataFrame(
                columns=["scan_number", "data_number", "intensity"]
            )
        if len(group_counts) != 1:
            raise ValueError(
                "Filename pattern yields inconsistent integer captures; ensure a uniform regex."
            )
        single_group = group_counts.pop() == 1

        if self.use_dask:
            delayed_dfs = [delayed(self._process_file)(f) for f in valid_files]
            if single_group:
                meta = pd.DataFrame(
                    {
                        "scan_number": pd.Series(dtype="int64"),
                        "intensity": pd.Series(dtype="object"),
                    }
                )
            else:
                meta = pd.DataFrame(
                    {
                        "scan_number": pd.Series(dtype="int64"),
                        "data_number": pd.Series(dtype="int64"),
                        "intensity": pd.Series(dtype="object"),
                    }
                )
            return dd.from_delayed(delayed_dfs, meta=meta)

        dfs = [self._process_file(f) for f in valid_files]
        dfs = [df for df in dfs if df is not None]
        if not dfs:
            columns = (
                ["scan_number", "intensity"]
                if single_group
                else ["scan_number", "data_number", "intensity"]
            )
            return pd.DataFrame(columns=columns)

        result = pd.concat(dfs, ignore_index=True)
        if single_group:
            return result[["scan_number", "intensity"]]
        return result


def write_rsm_vtk(polydata, scalar_name, filename):
    """
    Write a vtk XML PolyData (.vtp) file from a vtkPolyData object.

    Parameters:
      polydata   : vtkPolyData with points and arrays set
      scalar_name: name of the scalar array to set for coloring
      filename   : output .vtp filename
    """
    writer = vtk.vtkXMLPolyDataWriter()
    writer.SetFileName(filename)
    writer.SetInputData(polydata)
    writer.Write()


def export_rsm_vtps(Q_samp, hkl, intensity, prefix):
    """
    Export two .vtp files: one at Q-space coordinates, one at hkl indices.

    Files:
      {prefix}_q.vtp   : Q-space point cloud
      {prefix}_hkl.vtp : hkl-space point cloud
    """
    # flatten
    points_q = Q_samp.reshape(-1, 3)
    points_hkl = hkl.reshape(-1, 3)
    intens = intensity.ravel()

    # common vtkPolyData setup for both
    def make_poly(points):
        poly = vtk.vtkPolyData()
        pts = vtk.vtkPoints()
        pts.SetData(numpy_support.numpy_to_vtk(points, deep=True))
        poly.SetPoints(pts)
        return poly

    # build and write Q-space
    poly_q = make_poly(points_q)
    arr_I = numpy_support.numpy_to_vtk(intens, deep=True)
    arr_I.SetName("intensity")
    poly_q.GetPointData().SetScalars(arr_I)
    write_rsm_vtk(poly_q, "intensity", f"{prefix}_q.vtp")

    # build and write hkl-space
    poly_h = make_poly(points_hkl)
    poly_h.GetPointData().SetScalars(arr_I)
    write_rsm_vtk(poly_h, "intensity", f"{prefix}_hkl.vtp")


def write_polydata_legacy(polydata, filename, binary=False):
    """
    Write a vtk PolyData to a legacy .vtk file.

    Parameters:
        polydata : vtkPolyData
        filename : str, output path ending in .vtk
        binary   : bool, if True writes binary, otherwise ASCII
    """
    writer = vtk.vtkPolyDataWriter()
    writer.SetFileName(filename)
    writer.SetInputData(polydata)
    if binary:
        writer.SetFileTypeToBinary()
    else:
        writer.SetFileTypeToASCII()
    writer.Write()


def write_rsm_volume_to_vtk(rsm, edges, filename, binary=False):
    """
    Write a 3D RSM volume to a legacy VTK RectilinearGrid (.vtk).

    Parameters:
        rsm      : ndarray of shape (nx, ny, nz), the binned intensities
        edges    : list of three 1D arrays [x_edges, y_edges, z_edges], each
                   of length (n+1) for the bin boundaries along that axis
        filename : str, output filename ending in .vtk
        binary   : bool, whether to write in binary (True) or ASCII (False)
    """
    # Unpack edges
    x_edges, y_edges, z_edges = edges
    nx, ny, nz = rsm.shape

    # Create the rectilinear grid, dimensions = number of points = bins+1
    grid = vtk.vtkRectilinearGrid()
    grid.SetDimensions(nx + 1, ny + 1, nz + 1)

    # Helper to make VTK coord arrays
    def _make_coord_array(arr):
        vtk_arr = numpy_support.numpy_to_vtk(arr.astype(np.float32), deep=True)
        vtk_arr.SetName("coord")
        return vtk_arr

    # Assign the coordinates (these are the *point* locations)
    grid.SetXCoordinates(_make_coord_array(x_edges))
    grid.SetYCoordinates(_make_coord_array(y_edges))
    grid.SetZCoordinates(_make_coord_array(z_edges))

    # Now attach the intensity as *cell* data (one cell per bin)
    cell_data = grid.GetCellData()
    vtk_int = numpy_support.numpy_to_vtk(rsm.ravel(order="C"), deep=True)
    vtk_int.SetName("intensity")
    cell_data.SetScalars(vtk_int)

    # Choose the legacy writer
    writer = vtk.vtkRectilinearGridWriter()
    writer.SetFileName(filename)
    writer.SetInputData(grid)
    writer.SetFileTypeToBinary() if binary else writer.SetFileTypeToASCII()
    writer.Write()


def write_rsm_volume_to_vtr(rsm, coords, filename, binary=True, compress=True):
    """
    Write a 3D RSM volume to VTK XML RectilinearGrid (.vtr).

    This is the on-disk EXPORT counterpart to the live VTK rendering. The trame
    web app's "Export VTR" button calls this with the very same (volume, axes)
    that it also pushes into an in-memory `vtkImageData` for interactive
    display. The difference: here the grid is RECTILINEAR (explicit per-axis bin
    edges, so non-uniform spacing is preserved exactly) and serialized to a
    portable .vtr file (openable in ParaView), whereas the live web view uses a
    uniform `vtkImageData` (single spacing/origin) for fast GPU volume mapping.
    napari likewise consumes the same volume but through `viewer.add_image`.

    Parameters
    ----------
    rsm : (nx, ny, nz) ndarray
        Cell-centered intensities (one value per bin).
    coords : [x_coords, y_coords, z_coords]
        For each axis, you may pass either:
          * bin EDGES of length n+1, or
          * bin CENTERS of length n (edges will be inferred).
        Arrays may be ascending or descending; descending inputs are handled.
    filename : str
        Output path; '.vtr' will be enforced if missing.
    binary : bool
        Appended (binary) vs ASCII XML data.
    compress : bool
        Enable zlib compression when binary=True (if available in your VTK).
    """
    x_c, y_c, z_c = [np.asarray(a, dtype=np.float64) for a in coords]
    nx, ny, nz = map(int, rsm.shape)

    def _as_edges(arr, n):
        """Return edges of length n+1, from either edges (n+1) or centers (n)."""
        m = arr.size
        if m == n + 1:
            return arr.copy()
        if m == n:
            # infer edges from centers: interior = midpoints, ends extrapolated
            edges = np.empty(n + 1, dtype=np.float64)
            edges[1:-1] = 0.5 * (arr[1:] + arr[:-1])
            # use local spacing at each end
            edges[0] = arr[0] - 0.5 * (arr[1] - arr[0])
            edges[-1] = arr[-1] + 0.5 * (arr[-1] - arr[-2])
            return edges
        raise ValueError(
            f"Coordinate array must have length {n} or {n+1}; got {m}."
        )

    x_edges = _as_edges(x_c, nx)
    y_edges = _as_edges(y_c, ny)
    z_edges = _as_edges(z_c, nz)

    # Ensure each axis is ascending; if not, flip both coords and data
    rsm_work = np.asarray(rsm, dtype=np.float32)
    if x_edges[1] < x_edges[0]:
        x_edges = x_edges[::-1].copy()
        rsm_work = np.flip(rsm_work, axis=0)
    if y_edges[1] < y_edges[0]:
        y_edges = y_edges[::-1].copy()
        rsm_work = np.flip(rsm_work, axis=1)
    if z_edges[1] < z_edges[0]:
        z_edges = z_edges[::-1].copy()
        rsm_work = np.flip(rsm_work, axis=2)

    # Basic sanity: positive widths
    if (
        (np.diff(x_edges) <= 0).any()
        or (np.diff(y_edges) <= 0).any()
        or (np.diff(z_edges) <= 0).any()
    ):
        raise ValueError("Non-positive bin width detected after adjustment.")

    # Build rectilinear grid
    grid = vtk.vtkRectilinearGrid()
    grid.SetDimensions(nx + 1, ny + 1, nz + 1)
    grid.SetExtent(0, nx, 0, ny, 0, nz)

    # Coordinate arrays (vtkDoubleArray)
    def _vtk_coords(arr):
        return numpy_support.numpy_to_vtk(arr, deep=True)

    grid.SetXCoordinates(_vtk_coords(x_edges))
    grid.SetYCoordinates(_vtk_coords(y_edges))
    grid.SetZCoordinates(_vtk_coords(z_edges))

    # Cell data: sanitize + Fortran order so I (x) is fastest (VTK IJK)
    np.nan_to_num(rsm_work, copy=False)
    intens = rsm_work.ravel(order="F")
    vtk_int = numpy_support.numpy_to_vtk(intens, deep=True)
    vtk_int.SetName("intensity")
    grid.GetCellData().SetScalars(vtk_int)
    grid.GetCellData().SetActiveScalars("intensity")

    # Writer
    if not filename.lower().endswith(".vtr"):
        base = filename.rsplit(".", 1)[0] if "." in filename else filename
        filename = base + ".vtr"

    w = vtk.vtkXMLRectilinearGridWriter()
    try:
        w.SetInputData(grid)
    except AttributeError:
        w.SetInput(grid)
    w.SetFileName(filename)

    if binary:
        try:
            w.SetDataModeToAppended()
        except AttributeError:
            with contextlib.suppress(AttributeError):
                w.SetDataModeToBinary()
        if compress:
            try:
                w.SetCompressorTypeToZLib()
            except AttributeError:
                with contextlib.suppress(Exception):
                    w.SetCompressor(vtk.vtkZLibDataCompressor())
    else:
        with contextlib.suppress(AttributeError):
            w.SetDataModeToAscii()

    if w.Write() != 1:
        raise RuntimeError(f"Failed to write VTR file: {filename}")


def read_hdf5_tiff_data(directory):
    """
    Reads TIFF-like data stored at '/entry/data/data' from all HDF5 files in the specified directory,
    but only processes files that contain 'data' in the filename.

    Parameters:
        directory (str): The path to the directory containing HDF5 files.

    Returns:
        A dictionary containing the TIFF data from each file, with filenames as keys.
    """
    tiff_data_dict = {}

    # Iterate over all files in the directory
    for filename in os.listdir(directory):
        # Process only files that contain 'data' in their filename
        if "data" in filename and filename.endswith(".h5"):
            file_path = os.path.join(directory, filename)
            try:
                # Open the HDF5 file
                with h5py.File(file_path, "r") as hdf_file:
                    # Access the data at the specified path
                    if "/entry/data" in hdf_file:
                        tiff_data = np.squeeze(
                            np.array(hdf_file["/entry/data/data"])
                        )
                        tiff_data_dict[filename] = tiff_data
                        print(f"Successfully read TIFF data from: {filename}")
                    else:
                        print(f"/entry/data not found in {filename}")
            except (OSError, KeyError, ValueError) as e:
                print(f"Failed to read {filename}: {e}")

    return tiff_data_dict


def save_tiff_data(
    tiff_data, output_dir, original_filename, normalize=True, overwrite=False
):
    """
    Saves the given TIFF data as an image file in the specified output directory.

    The function converts the data to 32-bit unsigned integers while preserving the original data range.
    This means that no scaling is applied.

    Parameters:
        tiff_data (numpy array): The TIFF data array.
        output_dir (str): The directory to save the TIFF file.
        original_filename (str): The original HDF5 filename used for naming the output TIFF file.
        normalize (bool): This flag is ignored; original data range is preserved.
        overwrite (bool): If True, existing files are replaced.
    """
    # Create output filename with .tiff extension
    output_filename = os.path.splitext(original_filename)[0] + ".tiff"
    output_path = os.path.join(output_dir, output_filename)

    if not overwrite and os.path.exists(output_path):
        print(f"File {output_path} already exists. Skipping save.")
        return

    # Ensure the data is numeric
    if tiff_data.dtype.kind in {"U", "S"}:
        print(
            f"Data is not numerical: {tiff_data.dtype}. Skipping conversion for {original_filename}."
        )
        return

    # Preserve original data range by converting directly to uint32.
    if np.issubdtype(tiff_data.dtype, np.integer):
        out_data = tiff_data.astype(np.uint32)
    elif np.issubdtype(tiff_data.dtype, np.floating):
        # For floats, round before converting to uint32
        out_data = np.rint(tiff_data).astype(np.uint32)
    else:
        out_data = tiff_data

    try:
        tifffile.imwrite(output_path, out_data)
        print(f"Saved TIFF to {output_path}")
    except (OSError, ValueError, TypeError) as e:
        print(f"Failed to save {output_path}: {e}")


def remove_extreme(image: np.ndarray, threshold: float) -> np.ndarray:
    """
    Replace every pixel > threshold by the average of its 8-connected neighbors,
    excluding any neighbors that are themselves > threshold.
    Pure NumPy, fully vectorized.

    Parameters
    ----------
    image : np.ndarray
        2D grayscale image.
    threshold : float
        Pixels strictly > threshold will be replaced.

    Returns
    -------
    np.ndarray
        New image of same shape and dtype, with extreme pixels replaced.
    """
    if image.ndim != 2:
        raise ValueError("Only 2D arrays supported")

    # Work in float
    arr = image.astype(float)
    mask = arr > threshold  # pixels to replace

    # Reflect‐pad for edge handling
    p = np.pad(arr, 1, mode="reflect")
    pm = np.pad(mask, 1, mode="reflect")

    # Extract the 8 neighbors and their masks
    p00, m00 = p[0:-2, 0:-2], pm[0:-2, 0:-2]
    p01, m01 = p[0:-2, 1:-1], pm[0:-2, 1:-1]
    p02, m02 = p[0:-2, 2:], pm[0:-2, 2:]
    p10, m10 = p[1:-1, 0:-2], pm[1:-1, 0:-2]
    p12, m12 = p[1:-1, 2:], pm[1:-1, 2:]
    p20, m20 = p[2:, 0:-2], pm[2:, 0:-2]
    p21, m21 = p[2:, 1:-1], pm[2:, 1:-1]
    p22, m22 = p[2:, 2:], pm[2:, 2:]

    # Sum only non-extreme neighbors
    valid = [~m for m in (m00, m01, m02, m10, m12, m20, m21, m22)]
    vals = [p00, p01, p02, p10, p12, p20, p21, p22]
    neighbor_sum = sum(
        v.astype(float) * val.astype(float)
        for v, val in zip(vals, valid, strict=False)
    )
    neighbor_count = sum(val.astype(float) for val in valid)

    # Compute mean, avoid division by zero
    nbr_mean = np.zeros_like(arr)
    nz = neighbor_count > 0
    nbr_mean[nz] = neighbor_sum[nz] / neighbor_count[nz]
    # For isolated extremes with no valid neighbors, clamp to threshold
    nbr_mean[~nz] = threshold

    # Build result
    result = arr.copy()
    result[mask] = nbr_mean[mask]

    # Cast back to original dtype if integer
    if np.issubdtype(image.dtype, np.integer):
        result = np.rint(result).astype(image.dtype)

    return result


def hdf2tiff(
    input_directory: str,
    output_directory: str,
    overwrite: bool = False,
    extreme_threshold: float = None,
):
    """
    Main function to read HDF5 files, extract TIFF data, optionally remove extreme pixel values,
    and save them as TIFFs.

    Parameters:
        input_directory (str): Path to the input directory containing HDF5 files.
        output_directory (str): Path to the output directory for saving TIFF files.
        overwrite (bool): If True, existing TIFF files will be replaced.
        extreme_threshold (float, optional): If provided, every pixel value greater than this threshold
                                               will be replaced by the average of its valid 8-connected neighbors.
    """
    # Ensure the output directory exists
    if not os.path.exists(output_directory):
        os.makedirs(output_directory)

    # Read HDF5 files and extract TIFF data
    tiff_data_dict = read_hdf5_tiff_data(input_directory)

    # Save TIFF data to the output directory
    for file_name, data in tiff_data_dict.items():
        if extreme_threshold is not None:
            data = remove_extreme(data, extreme_threshold)
        save_tiff_data(data, output_directory, file_name, overwrite=overwrite)
