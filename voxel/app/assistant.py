"""LLM chat assistant: drives the RSM workflow from natural-language requests.

The assistant talks to an OpenAI-compatible server (see
:mod:`voxel.services.llm`) and exposes the app's steps (load / build / regrid /
view / export ...) and whitelisted UI parameters as tools. The shell hands it
the step callables, so it never reaches into ``create_server`` internals.
"""

from __future__ import annotations

import asyncio
import html as _html
import inspect
import json
import os
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Optional

from trame.widgets import html

from voxel.services.llm import LLMClient, LLMError
from voxel.app.sandbox import Grant, Sandbox, SandboxError, resolve_grant
from voxel.metadata import META, env_or

_CFG = META["assistant"]
MAX_TOOL_ROUNDS = _CFG["max_tool_rounds"]
MAX_DIR_ENTRIES = _CFG["max_dir_entries"]
MAX_IMAGES_IN_CONTEXT = _CFG["max_images_in_context"]
MAX_IMAGE_EDGE = _CFG["max_image_edge"]
PY_TIMEOUT = env_or("VOXEL_CHAT_PY_TIMEOUT", float(_CFG["python"]["timeout"]))
PY_MAX_OUTPUT = _CFG["python"]["max_output"]
# Opt-in: run model-written Python without asking first (new file access still asks).
PY_AUTO_RUN = env_or("VOXEL_CHAT_PY_AUTORUN", bool(_CFG["python"]["auto_run"]))
_PY_CMD_RE = re.compile(r"^/py(?:thon)?\b\s*(.*)$", re.S)
_ALLOW_CMD_RE = re.compile(r"^/allow\s+(.+?)(?:\s+(rw|ro))?\s*$")
_REVOKE_CMD_RE = re.compile(r"^/revoke\s+(.+?)\s*$")
_MODEL_CMD_RE = re.compile(r"^/models?\b\s*(.*)$", re.S)


def model_choices() -> list[dict]:
    """Menu entries ``{value: "<provider>::<model>", text}`` from the configured providers."""
    out = []
    for name, prov in META["assistant"]["llm"]["providers"].items():
        for model in prov.get("models") or [prov.get("model", "")]:
            if model:
                out.append({"value": f"{name}::{model}", "text": f"{prov.get('label', name)} · {model}"})
    return out

# key -> (type, description). Only these keys may be written by the assistant.
PARAMS: dict[str, tuple[type, str]] = {
    # Data
    "loader_mode": (str, "Beamline loader: 'CMS', 'ISR', 'CSX' (NSLS-II tiled; scan_range = scan_id(s)) or 'CDI' (Eiger *_master.h5 in tiff_dir; scan_range = master-file seq numbers)"),
    "tiff_dir": (str, "Directory containing the detector frames (TIFF, or Eiger *_master.h5 for CDI)"),
    "spec_path": (str, "SPEC file path (ISR only)"),
    "setup_path": (str, "YAML setup/profile file"),
    "scan_range": (str, "Scans to load, e.g. '17-20, 30'; blank = all"),
    "only_hkl": (bool, "ISR only: load only HKL scans"),
    "cms_angle_step": (float, "CMS angle step in degrees (0-360)"),
    "cdi_angle_start": (float, "CDI rocking angle of the first selected master file (degrees)"),
    "cdi_angle_step": (float, "CDI rocking angle step per master-file sequence number (degrees)"),
    "csx_energy_offset": (str, "CSX: eV added to pgm_energy_setpoint; blank = start-doc energy_shift"),
    "csx_harmonic": (str, "CSX: photon energy harmonic (3 for lambda/3); blank = parsed from 'purpose'"),
    "csx_dark_scans": (str, "CSX: dark scan_ids for gain auto, x2, x1; blank = nearest darks"),
    "csx_flat_scan": (str, "CSX: flatfield scan_id; blank = flatfield run in the series"),
    "csx_norm_exposure": (bool, "CSX: divide frames by exposure time to combine counting times"),
    "exp_distance": (float, "Sample-detector distance (m)"),
    "exp_pitch": (float, "Detector pixel pitch (m)"),
    "exp_det_h": (int, "Detector height (px)"),
    "exp_det_w": (int, "Detector width (px)"),
    "exp_bc_h": (int, "Beam center row (px)"),
    "exp_bc_w": (int, "Beam center column (px)"),
    "exp_energy": (float, "X-ray energy (keV); wavelength updates automatically"),
    "exp_wavelength": (float, "X-ray wavelength (Angstrom); energy updates automatically"),
    "crop_row_min": (int, "Crop top row (auto-filled from the ROI box; set only to override it)"),
    "crop_row_max": (int, "Crop bottom row (auto-filled from the ROI box)"),
    "crop_col_min": (int, "Crop left column (auto-filled from the ROI box)"),
    "crop_col_max": (int, "Crop right column (auto-filled from the ROI box)"),
    # Build
    "ub_matrix": (str, "UB matrix, 3 rows separated by newlines"),
    "ub_includes_2pi": (bool, "UB matrix includes the 2*pi factor"),
    "one_based_center": (bool, "Beam center is 1-based"),
    "sample_axes": (str, "Sample goniometer axes, e.g. 'x+, y+, z-'"),
    "detector_axes": (str, "Detector axes, e.g. 'x+'"),
    "space": (str, "Regrid space: 'q' or 'hkl'"),
    "grid_shape": (str, "Grid 'nx,ny,nz'; ny/nz may be '*' to auto-scale, e.g. '200,*,*'"),
    "normalize": (str, "Regrid normalization: 'mean' or 'sum'"),
    "fuzzy_gridder": (bool, "Use the fuzzy gridder"),
    "width_fuzzy": (float, "Fuzzy gridder width"),
    "polarization_enabled": (bool, "Apply polarization correction during build_rsm (off by default; enable only if asked)"),
    "polarization_fraction": (float, "Horizontal polarization fraction (0-1), e.g. 0.99 for synchrotron"),
    "lorentz_enabled": (bool, "Apply Lorentz correction during build_rsm (off by default; enable only if asked)"),
    "lorentz_mode": (str, "Lorentz factor used when lorentz_enabled: 'rotation' (1/|e.(s0 x s1)|) or 'sin2theta'"),
    "lorentz_axis": (str, "Lab rotation/scan axis for rotation Lorentz: 'z' (vertical), 'x' or 'y'"),
    "symmetry_fill": (str, "Full-space fill during regrid when beam center is at the ROI edge: 'none', 'mirror_y' (Qy->-Qy) or 'friedel' (Q->-Q)"),
    # View
    "log_view": (bool, "Display log1p of intensity"),
    "rendering": (str, "Volume rendering: 'attenuated_mip', 'mip' or 'translucent'"),
    "contrast_lo": (float, "Lower contrast percentile (0-100)"),
    "contrast_hi": (float, "Upper contrast percentile (0-100)"),
    "colormap": (str, "Volume colormap name, e.g. viridis, turbo, plasma, inferno, magma, gray"),
    "opacity_scale": (float, "Volume opacity scale"),
    "shade": (bool, "Enable shading (translucent mode only)"),
    "export_path": (str, "VTR export path"),
    "export_tiff_path": (str, "Grid TIFF export path"),
    "export_npz_path": (str, "Grid+edges NPZ export path"),
    # Analyze
    "slice_x_pos": (float, "X slice position (0-100 %)"),
    "slice_y_pos": (float, "Y slice position (0-100 %)"),
    "slice_z_pos": (float, "Z slice position (0-100 %)"),
    "slice_x_tiltz": (float, "X slice tilt about z (deg)"),
    "slice_x_tilty": (float, "X slice tilt about y (deg)"),
    "slice_y_tiltz": (float, "Y slice tilt about z (deg)"),
    "slice_y_tiltx": (float, "Y slice tilt about x (deg)"),
    "slice_z_tiltx": (float, "Z slice tilt about x (deg)"),
    "slice_z_tilty": (float, "Z slice tilt about y (deg)"),
    "slice_opacity": (float, "Orthogonal slice opacity (0-1)"),
    "slice_cmap": (str, "Orthogonal slice colormap"),
    "cyl_radius": (float, "Cylindrical slice radius (Q units)"),
    "cyl_samples": (int, "Cylindrical slice sampling"),
    "cyl_opacity": (float, "Cylinder opacity (0-1)"),
    "cyl_cmap": (str, "Cylinder colormap"),
    "cyl_tiltx": (float, "Cylinder axis tilt about x (deg)"),
    "cyl_tilty": (float, "Cylinder axis tilt about y (deg)"),
    "sph_radius": (float, "Spherical slice radius (Q units)"),
    "sph_samples": (int, "Spherical slice sampling"),
    "sph_opacity": (float, "Sphere opacity (0-1)"),
    "sph_cmap": (str, "Sphere colormap"),
}

# Applied (and flushed) first: their change observers re-seed other fields.
_PRIORITY_KEYS = ("loader_mode", "tiff_dir")
_REFRESH_KEYS = {"log_view", "rendering", "opacity_scale", "shade"}
_SLICE_PREFIXES = ("slice_", "cyl_", "sph_")

STEPS = {
    "load_data": "Load detector frames from tiff_dir (needs loader_mode, tiff_dir, scan_range; spec_path for ISR).",
    "view_intensity": "Show the loaded 2D detector frames with the ROI box (after load_data).",
    "crop_from_roi": "Crop the loaded frames in place to the selected ROI (crop_row/col_* bounds) and shift the beam center. Discards any build/regrid.",
    "build_rsm": "Compute the Q/HKL mapping (after load_data).",
    "regrid": "Regrid onto a uniform 3D grid (after build_rsm).",
    "view_rsm": "Display the regridded 3D volume (after regrid).",
    "refresh_rendering": "Re-apply view settings to the displayed volume.",
    "navigate_to_volume": "Reset the camera to frame the volume.",
    "export_vtr": "Export displayed volume to export_path (.vtr).",
    "export_tiff": "Export regridded grid to export_tiff_path (.tiff).",
    "export_npz": "Export grid + axes to export_npz_path (.npz).",
    "stop_task": "Cancel the running load/build/regrid.",
}

LAYERS = ["volume", "outline", "coords", "world_axes", "phi0",
          "slice_x", "slice_y", "slice_z", "cylinder", "sphere"]


def _fn(name: str, description: str, properties: Optional[dict] = None, required: Optional[list] = None) -> dict:
    params: dict[str, Any] = {"type": "object", "properties": properties or {}}
    if required:
        params["required"] = required
    return {"type": "function", "function": {"name": name, "description": description, "parameters": params}}


@dataclass
class AssistantProfile:
    """What the assistant may do in one app (RSM, tomography, ...)."""

    name: str
    system_prompt: str
    params: dict  # key -> (type, description); the only state keys the assistant may write
    steps: dict  # run_step name -> description; callables come from ChatAssistant.actions
    layers: list = field(default_factory=list)
    priority_keys: tuple = ()  # applied first: their observers re-seed other fields
    refresh_keys: frozenset = frozenset()  # trigger actions["refresh_rendering"] when a volume is shown
    slice_prefixes: tuple = ()  # trigger actions["update_slices"] when a volume is shown
    tools: tuple = ("get_state", "set_parameters", "run_step", "list_directory", "run_python",
                    "view_image", "analyze_data")
    extra_tools: list = field(default_factory=list)  # schemas handled by ChatAssistant.handlers
    view_image_desc: str = ""
    view_sources: tuple = ("view", "frame", "frames_max")
    analyze_desc: str = ""
    analyze_targets: tuple = ("frame", "frames_sum", "volume")


def build_tools(p: AssistantProfile) -> list:
    specs = {
        "get_state": _fn(
            "get_state",
            "Return pipeline progress and all current parameter values.",
        ),
        "set_parameters": _fn(
            "set_parameters",
            "Set one or more UI parameters. Allowed keys:\n"
            + "\n".join(f"- {k} ({t.__name__}): {d}" for k, (t, d) in p.params.items()),
            {"params": {"type": "object", "description": "Mapping of parameter key to new value."}},
            ["params"],
        ),
        "run_step": _fn(
            "run_step",
            "Run one workflow step and wait for it to finish. Steps:\n"
            + "\n".join(f"- {k}: {d}" for k, d in p.steps.items()),
            {"step": {"type": "string", "enum": list(p.steps)}},
            ["step"],
        ),
        "set_layer_visibility": _fn(
            "set_layer_visibility",
            "Show or hide a scene layer (slices/cylinder/sphere need a displayed volume).",
            {"layer": {"type": "string", "enum": list(p.layers)}, "visible": {"type": "boolean"}},
            ["layer", "visible"],
        ),
        "list_directory": _fn(
            "list_directory",
            "List files and sub-directories of a directory (to locate data files).",
            {"path": {"type": "string"}},
            ["path"],
        ),
        "run_python": _fn(
            "run_python",
            "Run a Python script in an OS sandbox using the app's environment (numpy, scipy, "
            "pandas, h5py, tifffile, matplotlib, voxel ...). The sandbox has no network and no file "
            "access except a private scratch dir (the cwd; save outputs there). To read or write any "
            "other file/folder, list it in read_paths/write_paths (absolute paths); the user must "
            "approve the code and each path. Returns stdout/stderr, exit code and scratch_dir. It "
            "cannot access live app state.",
            {
                "code": {"type": "string", "description": "Python source to run."},
                "read_paths": {"type": "array", "items": {"type": "string"},
                               "description": "Absolute files/folders the code needs to read."},
                "write_paths": {"type": "array", "items": {"type": "string"},
                                "description": "Absolute files/folders the code needs to write (outside scratch)."},
            },
            ["code"],
        ),
        "view_image": _fn(
            "view_image",
            p.view_image_desc,
            {
                "source": {"type": "string", "enum": list(p.view_sources)},
                "frame_index": {"type": "integer", "description": "Frame for source='frame' (default: the frame shown)."},
            },
            ["source"],
        ),
        "analyze_data": _fn(
            "analyze_data",
            p.analyze_desc,
            {
                "target": {"type": "string", "enum": list(p.analyze_targets)},
                "frame_index": {"type": "integer", "description": "Frame for target='frame' (default: the frame shown)."},
                "n_peaks": {"type": "integer", "description": "Number of peaks to report (1-20, default 5)."},
                "box": {
                    "type": "array",
                    "description": (
                        "Optional integration box. frame: [row_min, row_max, col_min, col_max] in pixels. "
                        "volume: [[min, max], [min, max], [min, max]] along the volume's three axes, in axis units."
                    ),
                },
            },
            ["target"],
        ),
        "find_beam_center": _fn(
            "find_beam_center",
            "Estimate the beam center (center of the SAXS/WAXS scattering rings) from the loaded "
            "detector data by maximizing ring concentricity. Works with partial rings, gaps, a beam "
            "stop, and centers outside the detector. Returns row/col (pixels, row 0 at top), "
            "'reliable' (based on how sharply the fit locks), uncertainty and ring radii. With "
            "apply=true a reliable result is written into the beam-center fields (exp_bc_h/exp_bc_w).",
            {
                "source": {"type": "string", "enum": ["frames_sum", "frame"],
                           "description": "frames_sum (default, best signal) or a single frame."},
                "frame_index": {"type": "integer"},
                "apply": {"type": "boolean", "description": "Write the result into the beam-center fields."},
            },
        ),
    }
    return [specs[name] for name in p.tools] + list(p.extra_tools)


_COMMON_RULES = """
- Use tools to act; do not just describe what the user should click.
- Call get_state first if you are unsure what has already been done.
- Only use parameter keys listed in set_parameters. Use list_directory to locate files rather than guessing paths.
- Use run_python only for custom analysis or file inspection that the other tools cannot do; \
keep scripts short and print concise results. Request only the paths you need. \
If the user declines a run or a path, do not retry it.
- Keep the final reply short: what you did and the result.
- For questions about what the data looks like, call view_image; for any number (peak position, \
width, intensity, counts), call analyze_data and quote its values. Say when a statement is only a visual estimate."""

SYSTEM_PROMPT = """You are the assistant inside Voxel, a web app for building and \
visualizing 3D X-ray reciprocal space maps (RSM).
Workflow: set data parameters -> run_step load_data -> (optional view_intensity) \
-> build_rsm -> regrid -> view_rsm -> adjust view/analysis -> export.
Rules:
- After each run_step, read the returned status; stop and report if it contains an error.
- To crop to the selected ROI: run_step crop_from_roi directly (data must be loaded). Do NOT set crop_* \
parameters unless the user gives explicit pixel bounds, and never run load_data afterwards (reloading discards the crop). \
After cropping, build_rsm and regrid must be re-run.""" + _COMMON_RULES

RSM_PROFILE = AssistantProfile(
    name="rsm",
    system_prompt=SYSTEM_PROMPT,
    params=PARAMS,
    steps=STEPS,
    layers=LAYERS,
    priority_keys=_PRIORITY_KEYS,
    refresh_keys=frozenset(_REFRESH_KEYS),
    slice_prefixes=_SLICE_PREFIXES,
    tools=("get_state", "set_parameters", "run_step", "set_layer_visibility", "list_directory",
           "run_python", "view_image", "analyze_data", "find_beam_center"),
    view_image_desc=(
        "Look at the data: attaches an image for you to inspect visually. source='view' is a "
        "snapshot of the current 3D view (or intensity viewer); source='frame' renders one "
        "detector frame (log scale, row 0 at top); source='frames_max' renders the per-pixel max "
        "over all loaded frames. Visual estimates of positions are approximate; use analyze_data "
        "for exact numbers."
    ),
    analyze_desc=(
        "Exact quantitative analysis of data loaded in the app: statistics (min/max/mean/median/"
        "percentiles/sum, saturation hint), the brightest peaks with position, background-"
        "subtracted centroid, FWHM and integrated intensity, and optional box integration. "
        "target='frame' (pixels: row, col), 'frames_sum' (sum over all frames), or 'volume' "
        "(regridded RSM in Qx/Qy/Qz or H/K/L units)."
    ),
)
TOOLS = build_tools(RSM_PROFILE)


_FENCE_RE = re.compile(r"```[^\n`]*\n?(.*?)(?:```|$)", re.S)
_STASH_RE = re.compile(r"\x00(\d+)\x00")
_TABLE_SEP_RE = re.compile(r"^\|?\s*:?-{2,}:?\s*(\|\s*:?-{2,}:?\s*)*\|?$")


def _inline_md(text: str) -> str:
    """Inline Markdown on one line; the input is HTML-escaped first."""
    codes: list[str] = []

    def _code(m):
        codes.append(f"<code>{m.group(1)}</code>")
        return f"\x01{len(codes) - 1}\x01"

    s = _html.escape(text, quote=True)
    s = re.sub(r"`([^`]+)`", _code, s)
    s = re.sub(r"\*\*(.+?)\*\*|__(.+?)__", lambda m: f"<strong>{m.group(1) or m.group(2)}</strong>", s)
    # Italic only when `*` follows whitespace, so values like "200,*,*" stay literal.
    s = re.sub(r"(?<!\S)\*(?![\s*])(.+?)(?<![\s*])\*(?!\w)", r"<em>\1</em>", s)
    s = re.sub(r"~~(.+?)~~", r"<del>\1</del>", s)
    # Only http(s) links; the URL is already escaped, so it cannot break out of the attribute.
    s = re.sub(
        r"\[([^\]]+)\]\((https?://[^\s)]+)\)",
        r'<a href="\2" target="_blank" rel="noopener noreferrer">\1</a>',
        s,
    )
    return re.sub(r"\x01(\d+)\x01", lambda m: codes[int(m.group(1))], s)


def _table_md(rows: list[str]) -> str:
    def cells(row):
        return [c.strip() for c in row.strip().strip("|").split("|")]

    head, body = cells(rows[0]), [cells(r) for r in rows[2:]]
    out = ["<table><thead><tr>", *(f"<th>{_inline_md(c)}</th>" for c in head), "</tr></thead><tbody>"]
    for r in body:
        out += ["<tr>", *(f"<td>{_inline_md(c)}</td>" for c in r), "</tr>"]
    out.append("</tbody></table>")
    return "".join(out)


def render_markdown(text: str) -> str:
    """Render a safe subset of Markdown to HTML. All raw HTML in ``text`` is escaped."""
    blocks: list[str] = []

    def _fence(m):
        blocks.append(f"<pre><code>{_html.escape(m.group(1).rstrip(chr(10)))}</code></pre>")
        return f"\n\x00{len(blocks) - 1}\x00\n"

    text = _FENCE_RE.sub(_fence, text or "")
    out: list[str] = []
    para: list[str] = []
    table: list[str] = []
    list_tag: Optional[str] = None

    def flush():
        nonlocal list_tag
        if para:
            out.append("<p>" + "<br>".join(para) + "</p>")
            para.clear()
        if table:
            if len(table) >= 2 and _TABLE_SEP_RE.match(table[1].strip()):
                out.append(_table_md(table))
            else:
                out.append("<p>" + "<br>".join(_inline_md(r) for r in table) + "</p>")
            table.clear()
        if list_tag:
            out.append(f"</{list_tag}>")
            list_tag = None

    for line in text.split("\n"):
        s = line.strip()
        if m := _STASH_RE.fullmatch(s):
            flush()
            out.append(blocks[int(m.group(1))])
        elif not s:
            flush()
        elif s.startswith("|"):
            if not table:
                flush()
            table.append(s)
        elif m := re.match(r"(#{1,6})\s+(.*)", s):
            flush()
            level = min(6, len(m.group(1)) + 2)
            out.append(f"<h{level}>{_inline_md(m.group(2))}</h{level}>")
        elif re.fullmatch(r"(-{3,}|\*{3,}|_{3,})", s):
            flush()
            out.append("<hr>")
        elif (m := re.match(r"[-*+]\s+(.*)", s)) or (n := re.match(r"\d+[.)]\s+(.*)", s)):
            tag = "ul" if m else "ol"
            item = (m or n).group(1)
            if list_tag != tag:
                flush()
                out.append(f"<{tag}>")
                list_tag = tag
            out.append(f"<li>{_inline_md(item)}</li>")
        elif s.startswith(">"):
            flush()
            out.append(f"<blockquote>{_inline_md(s.lstrip('> '))}</blockquote>")
        else:
            if table or list_tag:
                flush()
            para.append(_inline_md(s))
    flush()
    return "".join(out)


def _strip_fence(code: str) -> str:
    m = re.fullmatch(r"\s*```[\w+-]*\n(.*?)\n?```\s*", code, re.S)
    return m.group(1) if m else code


def _coerce(value: Any, typ: type) -> Any:
    if typ is bool:
        if isinstance(value, str):
            return value.strip().lower() in ("1", "true", "yes", "on")
        return bool(value)
    if typ is int:
        return int(float(value))
    if typ is float:
        return float(value)
    if typ is str and isinstance(value, list):
        # e.g. a UB matrix given as nested lists
        if value and isinstance(value[0], list):
            return "\n".join(" ".join(str(x) for x in row) for row in value)
        return ", ".join(str(x) for x in value)
    return str(value)


class ChatAssistant:
    """Runs the tool-calling loop and mirrors the conversation into trame state.

    Args:
        state: trame state.
        actions: step name -> callable (sync, or returning an awaitable); must
            cover :data:`STEPS` plus ``set_layer_visibility(layer, visible)``.
        summary: returns a dict describing pipeline progress.
        browse_root: if set, ``list_directory`` is confined to this subtree.
    """

    def __init__(
        self,
        state,
        actions: dict[str, Callable[..., Any]],
        summary: Callable[[], dict],
        browse_root: Optional[Path] = None,
        data: Optional[Callable[[], dict]] = None,
        profile: Optional[AssistantProfile] = None,
        handlers: Optional[dict[str, Callable[[dict], Any]]] = None,
    ):
        self.state = state
        self.actions = actions
        self.summary = summary
        self.data = data
        self.profile = profile or RSM_PROFILE
        self.tools = build_tools(self.profile)
        # App-specific tools (profile.extra_tools): name -> fn(args) returning a dict (sync or async).
        self.handlers = handlers or {}
        self.browse_root = browse_root.resolve() if browse_root else None
        self.client = LLMClient()
        self.history: list[dict] = []
        self._task: Optional[asyncio.Task] = None
        self._approval: Optional[asyncio.Future] = None
        self.sandbox = Sandbox()
        self.grants: dict[str, Grant] = {}

        state.setdefault("chat_open", False)
        state.setdefault("chat_busy", False)
        state.setdefault("chat_input", "")
        state.setdefault("chat_messages", [])
        state.setdefault("chat_model", f"{self.client.model} @ {self.client.base_url}")
        options = model_choices()
        current = self._llm_value()
        if current not in [o["value"] for o in options]:
            options.insert(0, {"value": current, "text": f"{self.client.provider} · {self.client.model or 'auto'}"})
        state.setdefault("chat_llm_options", options)
        state.setdefault("chat_llm", current)
        state.setdefault("chat_pending_code", "")
        state.setdefault("chat_pending_paths", [])
        state.setdefault("chat_grants", [])
        state.setdefault("chat_sandbox", self.sandbox.backend or "unavailable")

    # ---- UI-facing -------------------------------------------------------
    def _post(self, role: str, text: str, src: Optional[str] = None):
        msg = {"role": role, "text": text}
        if role == "assistant":
            msg["html"] = render_markdown(text)
        if src:
            msg["src"] = src
        self.state.chat_messages = list(self.state.chat_messages or []) + [msg]
        self.state.flush()

    def send(self, text: Optional[str] = None):
        text = (text if isinstance(text, str) else self.state.chat_input or "").strip()
        if not text or self.state.chat_busy:
            return
        self.state.chat_input = ""
        self._post("user", text)
        if self._model_command(text) or self._grant_command(text):
            return
        self.state.chat_busy = True
        self.state.flush()
        py = _PY_CMD_RE.match(text)
        coro = self._run_user_python(_strip_fence(py.group(1))) if py else self._run(text)
        self._task = asyncio.get_event_loop().create_task(coro)

    def stop(self):
        self._resolve_approval("deny")
        if self._task is not None and not self._task.done():
            self._task.cancel()

    def clear(self):
        self.stop()
        self.history = []
        self.state.chat_messages = []

    def approve(self, scope: str = "once"):
        self._resolve_approval("session" if scope == "session" else "once")

    def deny(self):
        self._resolve_approval("deny")

    def _resolve_approval(self, decision: str):
        if self._approval is not None and not self._approval.done():
            self._approval.set_result(decision)

    # ---- model selection -------------------------------------------------
    def _llm_value(self) -> str:
        return f"{self.client.provider}::{self.client.model or ''}"

    def set_model(self, value: Optional[str] = None):
        """Switch provider/model (``"<provider>::<model>"``); the conversation is kept."""
        value = str(value if isinstance(value, str) else self.state.chat_llm or "")
        if value == self._llm_value():
            return
        if self.state.chat_busy:
            self.state.chat_llm = self._llm_value()
            self._post("error", "Wait for the current reply (or Stop it) before switching models.")
            return
        provider, _, model = value.partition("::")
        try:
            client = LLMClient(provider=provider, model=model or None)
        except LLMError as exc:
            self.state.chat_llm = self._llm_value()
            self._post("error", str(exc))
            return
        self.client = client
        self.state.chat_llm = self._llm_value()
        self.state.chat_model = f"{client.model or 'auto'} @ {client.base_url}"
        self._post("tool", f"⚙ model: {client.model or 'auto'} ({provider})")

    def _model_command(self, text: str) -> bool:
        """Handle ``/model`` (list) and ``/model <name>`` (switch); True if ``text`` was one."""
        m = _MODEL_CMD_RE.match(text.strip())
        if not m:
            return False
        arg = m.group(1).strip()
        options = self.state.chat_llm_options or []
        if not arg:
            lines = [("▸ " if o["value"] == self._llm_value() else "  ") + o["text"] for o in options]
            self._post("tool", "Models (/model <name> to switch):\n" + "\n".join(lines))
            return True
        value = next(
            (o["value"] for o in options if arg in (o["value"], o["value"].partition("::")[2])),
            arg if "::" in arg else f"{self.client.provider}::{arg}",
        )
        self.set_model(value)
        return True

    # ---- file-system grants ----------------------------------------------
    def _sync_grants(self):
        self.state.chat_grants = [
            {"path": g.path, "label": g.label()} for g in sorted(self.grants.values(), key=lambda g: g.path)
        ]
        self.state.flush()

    def _add_grants(self, grants: list[Grant]):
        for g in grants:
            prev = self.grants.get(g.path)
            self.grants[g.path] = Grant(g.path, g.write or bool(prev and prev.write))
        self._sync_grants()

    def revoke(self, path: str):
        if self.grants.pop(str(path), None) is not None:
            self._post("tool", f"🔒 revoked: {path}")
            self._sync_grants()

    def _covered(self, req: Grant) -> bool:
        for g in self.grants.values():
            inside = req.path == g.path or req.path.startswith(g.path.rstrip(os.sep) + os.sep)
            if inside and (g.write or not req.write):
                return True
        return False

    def _grant_command(self, text: str) -> bool:
        """Handle /allow, /revoke and /grants; True if ``text`` was one of them."""
        if text.strip() == "/grants":
            lines = [g.label() for g in self.grants.values()] or ["(none)"]
            self._post("tool", "🔒 sandbox access grants:\n" + "\n".join(lines)
                       + f"\nscratch (always read-write): {self.sandbox.scratch}")
            return True
        if m := _ALLOW_CMD_RE.match(text):
            try:
                g = resolve_grant(m.group(1), write=m.group(2) == "rw")
            except SandboxError as exc:
                self._post("error", f"/allow: {exc}")
                return True
            self._add_grants([g])
            self._post("tool", f"🔓 granted {g.label()}")
            return True
        if m := _REVOKE_CMD_RE.match(text):
            path = os.path.realpath(os.path.expanduser(m.group(1)))
            if path in self.grants:
                self.revoke(path)
            else:
                self._post("error", f"/revoke: no grant for {path}")
            return True
        return False

    async def _ask(self, code: str, new_grants: list[Grant]) -> str:
        """Show the approval box; resolves to 'deny', 'once' or 'session'."""
        self._approval = asyncio.get_event_loop().create_future()
        self.state.chat_pending_code = code
        self.state.chat_pending_paths = [g.label() for g in new_grants]
        self.state.flush()
        try:
            return await self._approval
        finally:
            self._approval = None
            self.state.chat_pending_code = ""
            self.state.chat_pending_paths = []
            self.state.flush()

    # ---- python execution ------------------------------------------------
    async def _exec_python(self, code: str, extra: Optional[list[Grant]] = None) -> dict:
        grants = list(self.grants.values()) + list(extra or [])
        return await self.sandbox.run(code, grants, timeout=PY_TIMEOUT, max_output=PY_MAX_OUTPUT)

    def _post_py_result(self, result: dict):
        head = f"exit {result['exit_code']}" + (f" · {result['error']}" if "error" in result else "")
        body = result["output"].rstrip() or "(no output)"
        if result.get("blocked_paths"):
            body += "\n🔒 Blocked by the sandbox: " + ", ".join(result["blocked_paths"])
            body += "\nGrant access with: /allow <path> [rw]"
        elif "hint" in result:
            body += "\n🔒 " + result["hint"]
        self._post("error" if result["exit_code"] else "tool", f"▶ python ({head})\n{body}")

    async def _run_user_python(self, code: str):
        try:
            if not code.strip():
                self._post("error", "Usage: /py <python code>  (a ```python fenced block also works)")
                return
            result = await self._exec_python(code)
            self._post_py_result(result)
            # Let the model see what the user ran, so follow-up questions have context.
            self.history.append({
                "role": "user",
                "content": f"I ran this Python:\n```python\n{code}\n```\nResult: "
                + json.dumps(result)[:PY_MAX_OUTPUT],
            })
        except asyncio.CancelledError:
            self._post("assistant", "(Cancelled.)")
        except Exception as exc:
            self._post("error", f"{type(exc).__name__}: {exc}")
        finally:
            self.state.chat_busy = False
            self.state.flush()

    async def _tool_run_python(self, code: str, read_paths=None, write_paths=None) -> dict:
        if not code.strip():
            return {"error": "empty code"}
        requested, errors = [], []
        for paths, write in ((read_paths, False), (write_paths, True)):
            for p in paths if isinstance(paths, list) else []:
                try:
                    requested.append(resolve_grant(str(p), write=write))
                except SandboxError as exc:
                    errors.append(str(exc))
        if errors:
            return {"error": "Invalid paths: " + "; ".join(errors)}
        new = [g for g in requested if not self._covered(g)]
        if new or not PY_AUTO_RUN:
            decision = await self._ask(code, new)
            if decision == "deny":
                self._post("tool", "✖ python run declined")
                return {"error": "The user declined to run this code."}
            if decision == "session":
                self._add_grants(new)
        result = await self._exec_python(code, extra=new)
        self._post_py_result(result)
        return result

    # ---- agent loop ------------------------------------------------------
    async def _run(self, text: str):
        loop = asyncio.get_event_loop()
        self.history.append({"role": "user", "content": text})
        try:
            await loop.run_in_executor(None, self.client.resolve_model)
            self.state.chat_model = f"{self.client.model} @ {self.client.base_url}"
            pending_images: list[tuple[str, str, str]] = []
            for _ in range(MAX_TOOL_ROUNDS):
                reply = await self._chat_with_images(loop)
                calls = reply["tool_calls"]
                entry: dict[str, Any] = {"role": "assistant", "content": reply["content"]}
                if calls:
                    entry["tool_calls"] = calls
                self.history.append(entry)
                if reply["content"]:
                    self._post("assistant", reply["content"])
                if not calls:
                    break
                for call in calls:
                    fn = call.get("function", {})
                    name = fn.get("name", "")
                    try:
                        args = fn.get("arguments") or {}
                        if isinstance(args, str):
                            args = json.loads(args or "{}")
                    except json.JSONDecodeError as exc:
                        result = {"error": f"Invalid JSON arguments: {exc}"}
                    else:
                        shown = "" if name == "run_python" else json.dumps(args)[:200]
                        self._post("tool", f"\u2699 {name}({shown})")
                        result = await self._call_tool(name, args)
                    image = result.pop("_image", None) if isinstance(result, dict) else None
                    self.history.append(
                        {
                            "role": "tool",
                            "tool_call_id": call.get("id", ""),
                            "content": json.dumps(result, default=str)[:8000],
                        }
                    )
                    if image:
                        pending_images.append((name, result.get("description", ""), image))
                # Images can't go in tool messages, so attach them as a user turn after all tool results.
                for name, desc, url in pending_images:
                    self.history.append({
                        "role": "user",
                        "content": [
                            {"type": "text", "text": f"[Image returned by {name}: {desc}]"},
                            {"type": "image_url", "image_url": {"url": url}},
                        ],
                    })
                pending_images.clear()
            else:
                self._post("assistant", "(Stopped: too many tool steps.)")
        except asyncio.CancelledError:
            self._post("assistant", "(Cancelled.)")
        except LLMError as exc:
            self._post("error", str(exc))
        except Exception as exc:  # keep the UI alive on unexpected errors
            self._post("error", f"{type(exc).__name__}: {exc}")
        finally:
            self.state.chat_busy = False
            self.state.flush()

    async def _call_tool(self, name: str, args: dict) -> dict:
        try:
            if name == "get_state":
                return self._get_state()
            if name == "set_parameters":
                return await self._set_parameters(args.get("params") or {})
            if name == "run_step":
                return await self._run_step(str(args.get("step", "")))
            if name == "set_layer_visibility":
                layer = str(args.get("layer", ""))
                if layer not in self.profile.layers:
                    return {"error": f"Unknown layer '{layer}'. Use one of {self.profile.layers}."}
                await self._invoke("set_layer_visibility", layer, _coerce(args.get("visible", True), bool))
                return {"ok": True, "pipeline": self.summary()}
            if name == "list_directory":
                return self._list_directory(str(args.get("path", "")))
            if name == "run_python":
                return await self._tool_run_python(
                    str(args.get("code", "")), args.get("read_paths"), args.get("write_paths")
                )
            if name == "view_image":
                return await self._tool_view_image(str(args.get("source", "view")), args.get("frame_index"))
            if name == "analyze_data":
                return await self._tool_analyze(
                    str(args.get("target", "frame")), args.get("frame_index"),
                    args.get("n_peaks", 5), args.get("box"),
                )
            if name == "find_beam_center":
                return await self._tool_find_beam_center(
                    str(args.get("source", "frames_sum")), args.get("frame_index"),
                    _coerce(args.get("apply", False), bool),
                )
            if name in self.handlers:
                result = await self._maybe_await(self.handlers[name](args))
                return result if isinstance(result, dict) else {"result": result}
            return {"error": f"Unknown tool '{name}'."}
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            return {"error": f"{type(exc).__name__}: {exc}"}

    async def _invoke(self, action: str, *args):
        result = self.actions[action](*args)
        if inspect.isawaitable(result):
            await result

    # ---- image + analysis tools ------------------------------------------
    def _messages(self) -> list[dict]:
        """System prompt + history, keeping image parts only in the most recent image turns."""
        keep = MAX_IMAGES_IN_CONTEXT
        out = []
        for msg in reversed(self.history):
            content = msg.get("content")
            if isinstance(content, list) and any(p.get("type") == "image_url" for p in content):
                if keep > 0:
                    keep -= 1
                else:
                    text = " ".join(p.get("text", "") for p in content if p.get("type") == "text")
                    msg = {**msg, "content": text + " (image no longer attached)"}
            out.append(msg)
        return [{"role": "system", "content": self.profile.system_prompt}] + out[::-1]

    def _drop_images(self):
        for i, msg in enumerate(self.history):
            content = msg.get("content")
            if isinstance(content, list):
                text = " ".join(p.get("text", "") for p in content if p.get("type") == "text")
                self.history[i] = {**msg, "content": text + " (image could not be sent: the LLM server has image input disabled)"}

    async def _chat_with_images(self, loop):
        try:
            return await loop.run_in_executor(None, self.client.chat, self._messages(), self.tools)
        except LLMError as exc:
            if "image" not in str(exc).lower() or not any(isinstance(m.get("content"), list) for m in self.history):
                raise
            self._drop_images()
            self._post("error", "The LLM server rejected the image (image input disabled); continuing without it. "
                                "Use a vision-capable model to enable it.")
            return await loop.run_in_executor(None, self.client.chat, self._messages(), self.tools)

    @staticmethod
    def _frames(data: dict):
        """Frame stack (list of 2D arrays or a 3D array), or None if nothing is loaded."""
        frames = data.get("frames")
        return frames if frames is not None and len(frames) else None

    def _pick_frame(self, data: dict, frame_index) -> tuple[int, Any]:
        frames = self._frames(data)
        if frames is None:
            raise ValueError("No frames loaded yet.")
        idx = data.get("frame_index", 0) if frame_index is None else int(frame_index)
        if not 0 <= idx < len(frames):
            raise ValueError(f"frame_index must be in [0, {len(frames) - 1}]")
        return idx, frames[idx]

    async def _tool_view_image(self, source: str, frame_index) -> dict:
        from voxel.app import analysis

        if self.data is None:
            return {"error": "Data access is not available."}
        data = self.data()
        loop = asyncio.get_event_loop()
        if source == "view":
            if data.get("view_mode") == "empty":
                return {"error": "Nothing is displayed yet."}
            rgb = await self._invoke_result("capture_view")
            desc = f"snapshot of the current {data.get('view_mode')} view"
        elif source in ("frame", "frames_max"):
            kind = data.get("frame_kind", "detector frame")
            if source == "frame":
                idx, frame = self._pick_frame(data, frame_index)
                desc = f"{kind} {idx} ({'log' if data['log_view'] else 'linear'} scale, row 0 at top)"
            else:
                frames = self._frames(data)
                if frames is None:
                    return {"error": "No frames loaded yet."}
                frame = await loop.run_in_executor(None, lambda: analysis.np.max(analysis.np.stack(list(frames)), axis=0))
                desc = f"per-pixel max over {len(frames)} {kind}s ({'log' if data['log_view'] else 'linear'} scale)"
            rgb = await loop.run_in_executor(
                None, analysis.frame_to_rgb, frame, data["log_view"], data["colormap"]
            )
            desc += f", {frame.shape[0]}x{frame.shape[1]} px"
        else:
            return {"error": "source must be 'view', 'frame' or 'frames_max'"}
        url = await loop.run_in_executor(None, analysis.encode_jpeg, rgb, MAX_IMAGE_EDGE)
        self._post("image", desc, src=url)
        return {"ok": True, "description": desc, "_image": url}

    async def _invoke_result(self, action: str, *args):
        result = self.actions[action](*args)
        return await result if inspect.isawaitable(result) else result

    async def _tool_find_beam_center(self, source: str, frame_index, apply: bool) -> dict:
        import numpy as np

        from voxel.services.beam_center import estimate_beam_center

        if self.data is None:
            return {"error": "Data access is not available."}
        data = self.data()
        frames = self._frames(data)
        if frames is None:
            return {"error": "No detector frames loaded. Run load_data first."}
        loop = asyncio.get_event_loop()
        if source == "frame":
            idx, frame = self._pick_frame(data, frame_index)
            img, used = frame, f"frame {idx}"
        else:
            img = await loop.run_in_executor(None, lambda: np.sum(np.stack(list(frames)), axis=0))
            used = f"sum of {len(frames)} frames"
        res = await loop.run_in_executor(None, estimate_beam_center, img)
        out = {"source": used, **res.as_dict(),
               "previous_beam_center": {"row": data["beam_center"][0], "col": data["beam_center"][1]}}
        if not res.reliable:
            out["warning"] = "Not a clear lock (low contrast or large uncertainty); verify visually before using it."
        if apply and res.reliable:
            out["applied"] = (await self._set_parameters(
                {"exp_bc_h": round(res.row), "exp_bc_w": round(res.col)}
            ))["applied"]
        elif apply:
            out["applied"] = None
            out["note"] = "Not applied automatically because the result is not reliable; ask the user first."
        return out

    async def _tool_analyze(self, target: str, frame_index, n_peaks, box) -> dict:
        from voxel.app import analysis

        if self.data is None:
            return {"error": "Data access is not available."}
        data = self.data()
        loop = asyncio.get_event_loop()
        n = max(1, min(int(n_peaks or 5), analysis.MAX_PEAKS))
        bc = data.get("beam_center")
        if target == "volume":
            if data.get("volume") is None:
                return {"error": "No 3D volume available yet."}
            fn = lambda: analysis.analyze_volume(data["volume"], data["axes"], data["space"], n, box)  # noqa: E731
        elif target == "frame":
            idx, frame = self._pick_frame(data, frame_index)
            fn = lambda: {"frame_index": idx, **analysis.analyze_frame(frame, n, box, bc)}  # noqa: E731
        elif target == "frames_sum":
            frames = self._frames(data)
            if frames is None:
                return {"error": "No frames loaded yet."}
            fn = lambda: {  # noqa: E731
                "n_frames": len(frames),
                **analysis.analyze_frame(analysis.np.sum(analysis.np.stack(list(frames)), axis=0), n, box, bc),
            }
        else:
            return {"error": "target must be 'frame', 'frames_sum' or 'volume'"}
        return await loop.run_in_executor(None, fn)

    def _get_state(self) -> dict:
        out = {
            "pipeline": self.summary(),
            "params": {k: getattr(self.state, k, None) for k in self.profile.params},
        }
        if self.state.status_log is not None:
            out["recent_status"] = list(self.state.status_log or [])[-5:]
        return out

    @staticmethod
    async def _maybe_await(value):
        return await value if inspect.isawaitable(value) else value

    async def _set_parameters(self, params: dict) -> dict:
        if not isinstance(params, dict):
            return {"error": "params must be an object"}
        prof = self.profile
        unknown = [k for k in params if k not in prof.params]
        applied, errors = {}, {}
        ordered = [k for k in prof.priority_keys if k in params] + [
            k for k in params if k in prof.params and k not in prof.priority_keys
        ]
        for key in ordered:
            typ = prof.params[key][0]
            try:
                value = _coerce(params[key], typ)
            except (TypeError, ValueError) as exc:
                errors[key] = str(exc)
                continue
            if typ is str and key.endswith(("_dir", "_path")):
                value = os.path.expanduser(value)
            setattr(self.state, key, value)
            # Flush per key so change observers run in order.
            self.state.flush()
            applied[key] = value
        if self.summary().get("volume_shown"):
            if prof.refresh_keys & applied.keys() and "refresh_rendering" in self.actions:
                await self._invoke("refresh_rendering")
            elif prof.slice_prefixes and "update_slices" in self.actions and any(
                k.startswith(prof.slice_prefixes) for k in applied
            ):
                await self._invoke("update_slices")
        out: dict[str, Any] = {"applied": applied}
        if unknown:
            out["unknown_keys"] = unknown
        if errors:
            out["errors"] = errors
        return out

    async def _run_step(self, step: str) -> dict:
        steps = self.profile.steps
        if step not in steps:
            return {"error": f"Unknown step '{step}'. Use one of {list(steps)}."}
        before = len(self.state.status_log or [])
        result = await self._invoke_result(step)
        out: dict[str, Any] = {"pipeline": self.summary()}
        if self.state.status_log is not None:
            out["status"] = list(self.state.status_log or [])[before:][-6:]
        if result is not None:
            out["result"] = result
        return out

    def _list_directory(self, path: str) -> dict:
        target = Path(os.path.expanduser(path or "~")).resolve()
        if self.browse_root is not None and not target.is_relative_to(self.browse_root):
            return {"error": f"Path must be inside {self.browse_root}"}
        if not target.is_dir():
            return {"error": f"Not a directory: {target}"}
        dirs, files = [], []
        for item in sorted(target.iterdir(), key=lambda p: p.name.lower()):
            if item.name.startswith("."):
                continue
            (dirs if item.is_dir() else files).append(item.name)
        total = len(files)
        if total > MAX_DIR_ENTRIES:
            files = files[:20] + [f"... ({total - 40} more) ..."] + files[-20:]
        return {"path": str(target), "dirs": dirs[:MAX_DIR_ENTRIES], "files": files, "n_files": total}


# Client-side drag of the panel by its header (no server round-trip); buttons stay clickable.
# Vue templates don't expose document/window, so reach them through the event.
_DRAG_JS = (
    "if($event.button!==0||$event.target.closest('button,select')){return;}"
    "$event.preventDefault();"
    "var p=$event.currentTarget.parentElement;"
    "var d=$event.currentTarget.ownerDocument, w=$event.view;"
    "var r=p.getBoundingClientRect();"
    "var ox=$event.clientX-r.left, oy=$event.clientY-r.top;"
    "p.style.right='auto'; p.style.bottom='auto';"
    "p.style.left=r.left+'px'; p.style.top=r.top+'px';"
    "function mv(e){"
    "var x=Math.max(0, Math.min(w.innerWidth-r.width, e.clientX-ox));"
    "var y=Math.max(0, Math.min(w.innerHeight-40, e.clientY-oy));"
    "p.style.left=x+'px'; p.style.top=y+'px';"
    "}"
    "function up(){"
    "d.removeEventListener('pointermove',mv,true);"
    "d.removeEventListener('pointerup',up,true);"
    "d.body.style.userSelect='';"
    "}"
    "d.body.style.userSelect='none';"
    "d.addEventListener('pointermove',mv,true);"
    "d.addEventListener('pointerup',up,true);"
)


def build_chat_panel(assistant: ChatAssistant):
    """Emit the floating, draggable chat panel (fixed over the whole app)."""
    with html.Div(
        id="voxel_chat_panel",
        v_show="chat_open",
        style=(
            "position:fixed; right:24px; bottom:24px; z-index:1100; "
            "width:400px; max-width:calc(100vw - 16px); height:520px; max-height:calc(100vh - 16px); "
            "min-width:280px; min-height:240px; resize:both; "
            "display:flex; flex-direction:column; background:#ffffff; color:#1f2633; "
            "border:1px solid #d6dfec; border-radius:12px; box-shadow:0 12px 36px rgba(15,42,77,0.28); "
            "overflow:hidden;"
        ),
    ):
        with html.Div(
            mousedown=_DRAG_JS,
            title="Drag to move",
            style=(
                "display:flex; align-items:center; gap:8px; padding:9px 12px; "
                "background:#f3f7ff; border-bottom:1px solid #dbe6fa; "
                "cursor:move; user-select:none; touch-action:none;"
            )
        ):
            html.Img(src="logo.png", alt="", style="width:22px; height:22px; flex:none; pointer-events:none;")
            with html.Div(style="flex:1; min-width:0;"):
                html.Strong("Assistant", style="color:#0f2a4d; font-size:0.92rem;")
                with html.Select(
                    v_model=("chat_llm",),
                    change=(assistant.set_model, "[$event.target.value]"),
                    disabled=("chat_busy",),
                    title=("chat_model",),
                    style=(
                        "display:block; width:100%; margin-top:2px; font-size:0.72rem; color:#4a5568; "
                        "padding:1px 4px; border:1px solid #d6dfec; border-radius:6px; background:#ffffff; cursor:pointer;"
                    ),
                ):
                    html.Option("{{ o.text }}", v_for="o in chat_llm_options", key="o.value", value=("o.value",))
            html.Button("Clear", click=assistant.clear, style="padding:4px 10px; cursor:pointer;")
            html.Button("\u2715", click="chat_open = false", title="Close", style="padding:4px 9px; cursor:pointer;")
        with html.Div(
            style=(
                "flex:1; overflow-y:auto; padding:12px; display:flex; "
                "flex-direction:column-reverse; gap:8px; background:#f8fafc;"
            )
        ):
            html.Div("Thinking\u2026", v_show="chat_busy", style="font-size:0.8rem; color:#8a93a3; font-style:italic;")
            with html.Div(
                v_for="(m, i) in [...chat_messages].reverse()",
                key="i",
                style=(
                    "`white-space:pre-wrap; word-break:break-word; font-size:0.85rem; line-height:1.45; "
                    "padding:7px 11px; max-width:88%; "
                    "border-radius:${m.role === 'user' ? '12px 12px 4px 12px' : '12px 12px 12px 4px'}; "
                    "align-self:${m.role === 'user' ? 'flex-end' : 'flex-start'}; "
                    "background:${m.role === 'user' ? '#3a7bff' : m.role === 'tool' ? '#eef2f8' "
                    ": m.role === 'error' ? '#fdecec' : '#ffffff'}; "
                    "color:${m.role === 'user' ? '#ffffff' : m.role === 'tool' ? '#4a5568' "
                    ": m.role === 'error' ? '#a12626' : '#1f2633'}; "
                    "font-family:${m.role === 'tool' ? 'ui-monospace, Menlo, monospace' : 'inherit'}; "
                    "font-size:${m.role === 'tool' ? '0.75rem' : '0.85rem'}; "
                    "border:1px solid ${m.role === 'user' ? '#3a7bff' : m.role === 'error' ? '#f5c2c2' : '#e3e8f0'};`",
                ),
            ):
                # m.html is produced by render_markdown(), which escapes all raw HTML.
                with html.Div(v_if="m.src"):
                    html.Img(
                        src=("m.src",),
                        style="display:block; max-width:100%; border-radius:6px; margin-bottom:4px;",
                    )
                    html.Span("\U0001F441 {{ m.text }}", style="font-size:0.72rem; color:#6b7385;")
                html.Div(v_else_if="m.html", v_html="m.html", classes="vx-md")
                html.Span("{{ m.text }}", v_else=True)
        with html.Div(
            v_if="chat_pending_code",
            style=(
                "padding:10px 12px; border-top:1px solid #f0d58a; background:#fff8e1; "
                "display:flex; flex-direction:column; gap:8px; max-height:45%;"
            ),
        ):
            html.Div(
                "\u26a0 The assistant wants to run this Python code in the sandbox:",
                style="font-size:0.8rem; font-weight:600; color:#7a4a00;",
            )
            html.Pre(
                "{{ chat_pending_code }}",
                style=(
                    "margin:0; padding:8px 10px; overflow:auto; background:#1e2430; color:#e6edf7; "
                    "border-radius:6px; font-size:0.75rem; font-family:ui-monospace, Menlo, monospace;"
                ),
            )
            with html.Div(v_if="chat_pending_paths.length", style="font-size:0.78rem; color:#7a4a00;"):
                html.Div("\U0001F4C1 It also requests file-system access to:", style="font-weight:600;")
                html.Div(
                    "{{ p }}",
                    v_for="(p, i) in chat_pending_paths",
                    key="i",
                    style="font-family:ui-monospace, Menlo, monospace; word-break:break-all; padding-left:8px;",
                )
            with html.Div(style="display:flex; gap:8px; justify-content:flex-end; flex-wrap:wrap;"):
                html.Button("Deny", click=assistant.deny, style="padding:5px 14px; cursor:pointer;")
                html.Button(
                    "Allow for session",
                    v_if="chat_pending_paths.length",
                    click=(assistant.approve, "['session']"),
                    title="Run, and keep the requested file access for this session",
                    style="padding:5px 14px; cursor:pointer;",
                )
                html.Button(
                    "\u25b6 Run once", click=(assistant.approve, "['once']"), classes="vx-primary",
                    style="padding:5px 14px; cursor:pointer;",
                )
        with html.Div(
            v_if="chat_grants.length",
            style=(
                "padding:6px 12px; border-top:1px solid #e6e9ef; background:#f7f9fc; "
                "font-size:0.72rem; color:#4a5568; display:flex; flex-wrap:wrap; gap:6px; align-items:center;"
            ),
        ):
            html.Span("\U0001F513 Access:", style="font-weight:600;")
            with html.Span(
                v_for="g in chat_grants",
                key="g.path",
                title=("g.label",),
                style=(
                    "display:inline-flex; align-items:center; gap:4px; padding:1px 6px; "
                    "background:#ffffff; border:1px solid #d6dfec; border-radius:10px; max-width:100%;"
                ),
            ):
                html.Span(
                    "{{ g.label }}",
                    style="overflow:hidden; text-overflow:ellipsis; white-space:nowrap; max-width:260px;",
                )
                html.Span(
                    "\u2715",
                    click=(assistant.revoke, "[g.path]"),
                    title="Revoke",
                    style="cursor:pointer; color:#a12626;",
                )
        with html.Div(style="display:flex; gap:8px; padding:10px; border-top:1px solid #e6e9ef; background:#ffffff;"):
            html.Textarea(
                v_model=("chat_input", ""),
                rows="2",
                placeholder="Ask the assistant; /model lists or switches models; /py <code> runs sandboxed Python; /allow <path> [rw] grants access",
                disabled=("chat_busy",),
                v_on_keydown_enter_exact_prevent=(assistant.send, "[chat_input]"),
                style="flex:1; resize:none; font-size:0.85rem; padding:8px 10px;",
            )
            html.Button(
                "Send",
                v_show="!chat_busy",
                click=(assistant.send, "[chat_input]"),
                classes="vx-primary",
                style="padding:0 16px; cursor:pointer;",
            )
            html.Button(
                "Stop",
                v_show="chat_busy",
                click=assistant.stop,
                style="padding:0 16px; cursor:pointer;",
            )
