"""LLM chat assistant: drives the RSM workflow from natural-language requests.

The assistant talks to an OpenAI-compatible server (see
:mod:`voxel.services.llm`) and exposes the app's steps (load / build / regrid /
view / export ...) and whitelisted UI parameters as tools. The shell hands it
the step callables, so it never reaches into ``create_server`` internals.
"""

from __future__ import annotations

import asyncio
import inspect
import json
import os
from pathlib import Path
from typing import Any, Callable, Optional

from trame.widgets import html

from voxel.services.llm import LLMClient, LLMError

MAX_TOOL_ROUNDS = 12
MAX_DIR_ENTRIES = 200

# key -> (type, description). Only these keys may be written by the assistant.
PARAMS: dict[str, tuple[type, str]] = {
    # Data
    "loader_mode": (str, "Beamline loader: 'CMS' or 'ISR'"),
    "tiff_dir": (str, "Directory containing the detector TIFF frames"),
    "spec_path": (str, "SPEC file path (ISR only)"),
    "setup_path": (str, "YAML setup/profile file"),
    "scan_range": (str, "Scans to load, e.g. '17-20, 30'; blank = all"),
    "only_hkl": (bool, "ISR only: load only HKL scans"),
    "cms_angle_step": (float, "CMS angle step in degrees (0-360)"),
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
    "polarization_enabled": (bool, "Apply polarization correction during build_rsm"),
    "polarization_fraction": (float, "Horizontal polarization fraction (0-1), e.g. 0.99 for synchrotron"),
    "lorentz_mode": (str, "Lorentz correction during build_rsm: 'none', 'rotation' (1/|e.(s0 x s1)|) or 'sin2theta'"),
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

TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "get_state",
            "description": "Return pipeline progress (data loaded / built / regridded / displayed) and all current parameter values.",
            "parameters": {"type": "object", "properties": {}},
        },
    },
    {
        "type": "function",
        "function": {
            "name": "set_parameters",
            "description": "Set one or more UI parameters. Allowed keys:\n"
            + "\n".join(f"- {k} ({t.__name__}): {d}" for k, (t, d) in PARAMS.items()),
            "parameters": {
                "type": "object",
                "properties": {
                    "params": {
                        "type": "object",
                        "description": "Mapping of parameter key to new value.",
                    }
                },
                "required": ["params"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "run_step",
            "description": "Run one workflow step and wait for it to finish. Steps:\n"
            + "\n".join(f"- {k}: {d}" for k, d in STEPS.items()),
            "parameters": {
                "type": "object",
                "properties": {"step": {"type": "string", "enum": list(STEPS)}},
                "required": ["step"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "set_layer_visibility",
            "description": "Show or hide a scene layer (slices/cylinder/sphere need a displayed volume).",
            "parameters": {
                "type": "object",
                "properties": {
                    "layer": {"type": "string", "enum": LAYERS},
                    "visible": {"type": "boolean"},
                },
                "required": ["layer", "visible"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "list_directory",
            "description": "List files and sub-directories of a directory (to find TIFF folders, SPEC or YAML files).",
            "parameters": {
                "type": "object",
                "properties": {"path": {"type": "string"}},
                "required": ["path"],
            },
        },
    },
]

SYSTEM_PROMPT = """You are the assistant inside Voxel, a web app for building and \
visualizing 3D X-ray reciprocal space maps (RSM).
Workflow: set data parameters -> run_step load_data -> (optional view_intensity) \
-> build_rsm -> regrid -> view_rsm -> adjust view/analysis -> export.
Rules:
- Use tools to act; do not just describe what the user should click.
- Call get_state first if you are unsure what has already been done.
- After each run_step, read the returned status; stop and report if it contains an error.
- To crop to the selected ROI: run_step crop_from_roi directly (data must be loaded). Do NOT set crop_* \
parameters unless the user gives explicit pixel bounds, and never run load_data afterwards (reloading discards the crop). \
After cropping, build_rsm and regrid must be re-run.
- Only use parameter keys listed in set_parameters. Use list_directory to locate files rather than guessing paths.
- Keep the final reply short: what you did and the result."""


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
    ):
        self.state = state
        self.actions = actions
        self.summary = summary
        self.browse_root = browse_root.resolve() if browse_root else None
        self.client = LLMClient()
        self.history: list[dict] = []
        self._task: Optional[asyncio.Task] = None

        state.setdefault("chat_open", False)
        state.setdefault("chat_busy", False)
        state.setdefault("chat_input", "")
        state.setdefault("chat_messages", [])
        state.setdefault("chat_model", self.client.base_url)

    # ---- UI-facing -------------------------------------------------------
    def _post(self, role: str, text: str):
        self.state.chat_messages = list(self.state.chat_messages or []) + [
            {"role": role, "text": text}
        ]
        self.state.flush()

    def send(self, text: Optional[str] = None):
        text = (text if isinstance(text, str) else self.state.chat_input or "").strip()
        if not text or self.state.chat_busy:
            return
        self.state.chat_input = ""
        self._post("user", text)
        self.state.chat_busy = True
        self.state.flush()
        self._task = asyncio.get_event_loop().create_task(self._run(text))

    def stop(self):
        if self._task is not None and not self._task.done():
            self._task.cancel()

    def clear(self):
        self.stop()
        self.history = []
        self.state.chat_messages = []

    # ---- agent loop ------------------------------------------------------
    async def _run(self, text: str):
        loop = asyncio.get_event_loop()
        self.history.append({"role": "user", "content": text})
        try:
            await loop.run_in_executor(None, self.client.resolve_model)
            self.state.chat_model = f"{self.client.model} @ {self.client.base_url}"
            for _ in range(MAX_TOOL_ROUNDS):
                messages = [{"role": "system", "content": SYSTEM_PROMPT}] + self.history
                reply = await loop.run_in_executor(None, self.client.chat, messages, TOOLS)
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
                        self._post("tool", f"\u2699 {name}({json.dumps(args)[:200]})")
                        result = await self._call_tool(name, args)
                    self.history.append(
                        {
                            "role": "tool",
                            "tool_call_id": call.get("id", ""),
                            "content": json.dumps(result, default=str)[:8000],
                        }
                    )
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
                if layer not in LAYERS:
                    return {"error": f"Unknown layer '{layer}'. Use one of {LAYERS}."}
                await self._invoke("set_layer_visibility", layer, _coerce(args.get("visible", True), bool))
                return {"ok": True, "pipeline": self.summary()}
            if name == "list_directory":
                return self._list_directory(str(args.get("path", "")))
            return {"error": f"Unknown tool '{name}'."}
        except Exception as exc:
            return {"error": f"{type(exc).__name__}: {exc}"}

    async def _invoke(self, action: str, *args):
        result = self.actions[action](*args)
        if inspect.isawaitable(result):
            await result

    def _get_state(self) -> dict:
        return {
            "pipeline": self.summary(),
            "params": {k: getattr(self.state, k, None) for k in PARAMS},
            "recent_status": list(self.state.status_log or [])[-5:],
        }

    async def _set_parameters(self, params: dict) -> dict:
        if not isinstance(params, dict):
            return {"error": "params must be an object"}
        unknown = [k for k in params if k not in PARAMS]
        applied, errors = {}, {}
        ordered = [k for k in _PRIORITY_KEYS if k in params] + [
            k for k in params if k in PARAMS and k not in _PRIORITY_KEYS
        ]
        for key in ordered:
            typ = PARAMS[key][0]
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
            if _REFRESH_KEYS & applied.keys():
                await self._invoke("refresh_rendering")
            elif any(k.startswith(_SLICE_PREFIXES) for k in applied):
                await self._invoke("update_slices")
        out: dict[str, Any] = {"applied": applied}
        if unknown:
            out["unknown_keys"] = unknown
        if errors:
            out["errors"] = errors
        return out

    async def _run_step(self, step: str) -> dict:
        if step not in STEPS:
            return {"error": f"Unknown step '{step}'. Use one of {list(STEPS)}."}
        before = len(self.state.status_log or [])
        await self._invoke(step)
        new_status = list(self.state.status_log or [])[before:]
        return {"status": new_status[-6:], "pipeline": self.summary()}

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
    "if($event.button!==0||$event.target.closest('button')){return;}"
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
            "position:fixed; right:24px; bottom:24px; z-index:900; "
            "width:400px; max-width:calc(100vw - 16px); height:520px; max-height:calc(100vh - 16px); "
            "min-width:280px; min-height:240px; resize:both; "
            "display:flex; flex-direction:column; background:#ffffff; color:rgba(0,0,0,0.87); "
            "border:1px solid #c8d4e6; border-radius:8px; box-shadow:0 6px 24px rgba(0,0,0,0.35); "
            "font-family:sans-serif; overflow:hidden;"
        ),
    ):
        with html.Div(
            mousedown=_DRAG_JS,
            title="Drag to move",
            style=(
                "display:flex; align-items:center; gap:8px; padding:8px 10px; "
                "background:#d4e4fa; border-bottom:1px solid #a0b8d4; "
                "cursor:move; user-select:none; touch-action:none;"
            )
        ):
            with html.Div(style="flex:1; min-width:0;"):
                html.Strong("Assistant")
                html.Div(
                    "{{ chat_model }}",
                    style="font-size:0.7rem; color:#555; white-space:nowrap; overflow:hidden; text-overflow:ellipsis;",
                )
            html.Button("Clear", click=assistant.clear, style="padding:3px 8px; cursor:pointer;")
            html.Button("\u2715", click="chat_open = false", title="Close", style="padding:3px 8px; cursor:pointer;")
        with html.Div(
            style=(
                "flex:1; overflow-y:auto; padding:10px; display:flex; "
                "flex-direction:column-reverse; gap:6px; background:#fafafa;"
            )
        ):
            html.Div("Thinking\u2026", v_show="chat_busy", style="font-size:0.8rem; color:#888; font-style:italic;")
            html.Div(
                "{{ m.text }}",
                v_for="(m, i) in [...chat_messages].reverse()",
                key="i",
                style=(
                    "`white-space:pre-wrap; word-break:break-word; font-size:0.85rem; "
                    "padding:6px 9px; border-radius:6px; max-width:92%; "
                    "align-self:${m.role === 'user' ? 'flex-end' : 'flex-start'}; "
                    "background:${m.role === 'user' ? '#3a7bff' : m.role === 'tool' ? '#eef1f5' "
                    ": m.role === 'error' ? '#fde2e2' : '#ffffff'}; "
                    "color:${m.role === 'user' ? '#ffffff' : m.role === 'tool' ? '#556' : '#222'}; "
                    "font-family:${m.role === 'tool' ? 'monospace' : 'inherit'}; "
                    "border:1px solid ${m.role === 'user' ? '#3a7bff' : '#e0e0e0'};`",
                ),
            )
        with html.Div(style="display:flex; gap:6px; padding:8px; border-top:1px solid #e0e0e0;"):
            html.Textarea(
                v_model=("chat_input", ""),
                rows="2",
                placeholder="e.g. load CMS data from ~/data/run5 scans 10-40, build, regrid 200 and show it",
                disabled=("chat_busy",),
                v_on_keydown_enter_exact_prevent=(assistant.send, "[chat_input]"),
                style="flex:1; resize:none; font-size:0.85rem; padding:6px;",
            )
            html.Button(
                "Send",
                v_show="!chat_busy",
                click=(assistant.send, "[chat_input]"),
                style="padding:0 12px; cursor:pointer;",
            )
            html.Button(
                "Stop",
                v_show="chat_busy",
                click=assistant.stop,
                style="padding:0 12px; cursor:pointer;",
            )
