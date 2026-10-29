"""Chat-assistant profile and pipeline tools for the tomography app."""

from __future__ import annotations

import os
from typing import Any, Callable

from voxel.app.assistant import AssistantProfile, _COMMON_RULES, _fn
from voxel.features.tomo import ui as tomo_ui

TOMO_PARAMS: dict[str, tuple[type, str]] = {
    "colormap": (str, "Colormap name, e.g. gray, viridis, plasma, inferno, magma, cividis, turbo"),
    "contrast_low": (float, "Lower contrast limit as a fraction of the data range (0-1)"),
    "contrast_high": (float, "Upper contrast limit as a fraction of the data range (0-1)"),
    "blend_mode": (int, "Volume blend mode: 0 composite, 1 maximum intensity, 2 minimum intensity, 3 average"),
    "opacity_scale": (float, "Global volume opacity multiplier"),
    "shade": (bool, "Volume shading on/off"),
    "show_outline": (bool, "Show the bounding box"),
    "ambient": (float, "Lighting ambient coefficient (0-1)"),
    "diffuse": (float, "Lighting diffuse coefficient (0-1)"),
    "specular": (float, "Lighting specular coefficient (0-1)"),
    "slice_x_min": (float, "Clip volume: lower x bound as a fraction (0-1)"),
    "slice_x_max": (float, "Clip volume: upper x bound as a fraction (0-1)"),
    "slice_y_min": (float, "Clip volume: lower y bound as a fraction (0-1)"),
    "slice_y_max": (float, "Clip volume: upper y bound as a fraction (0-1)"),
    "slice_z_min": (float, "Clip volume: lower z bound as a fraction (0-1)"),
    "slice_z_max": (float, "Clip volume: upper z bound as a fraction (0-1)"),
    "tomo_projection_index": (int, "Frame shown in the 2D viewer (projection or z-slice index)"),
    "tomo_volume_mode": (str, "How a reconstructed volume is shown: '3d' (volume rendering) or 'slices' (z-slice viewer)"),
}

TOMO_STEPS = {
    "run_pipeline": "Run the pipeline up to (not including) Reconstruct and display the result. "
                    "This also happens automatically after every pipeline change.",
    "reconstruct": "Run the whole pipeline including the Reconstruct block and display the volume (can take a while).",
    "clear_pipeline": "Remove all pipeline blocks (unloads the data).",
    "reset_camera": "Reset the camera to frame the data.",
}

TOMO_SYSTEM_PROMPT = """You are the assistant inside Voxel -> Tomography, a web app for \
tomographic reconstruction and 3D visualization (TomoPy based).
The app is driven by a pipeline of blocks, run top to bottom on the loaded data:
open_data (Projections = tilt series / sinograms, or Volume = an already reconstructed stack) \
-> pre-processing (e.g. normalize, minus_log, remove_stripe) -> alignment / find_center -> recon \
-> visualization substeps.
Rules:
- Call list_operations to get valid op ids and their params before adding operations.
- Load data with open_data (use list_directory to find the file). Then add operations with add_operation \
and edit them with set_operation_params; block ids come from get_pipeline / add_operation.
- The pipeline re-runs automatically (stopping before Reconstruct) after each change; \
use run_step reconstruct to actually reconstruct, then report errors from its result.
- select_operation shows the data as it is after that block.""" + _COMMON_RULES

TOMO_EXTRA_TOOLS = [
    _fn("list_operations", "List all pipeline operations (op id, label, category, params with type/default/choices)."),
    _fn("get_pipeline", "Return the current pipeline blocks (id, op, label, enabled, parent, params) and the selected block."),
    _fn(
        "open_data",
        "Load a dataset (TIFF stack, HDF5/NeXus, .npy or Zarr) as the pipeline's Data block. "
        "data_type='Projections' for a tilt series, 'Volume' for a reconstructed stack. Angles for "
        "projections come from the file, from angles_path, or from ang_start/ang_end (degrees).",
        {
            "path": {"type": "string"},
            "data_type": {"type": "string", "enum": ["Projections", "Volume"]},
            "angles_path": {"type": "string"},
            "ang_start": {"type": "number"},
            "ang_end": {"type": "number"},
        },
        ["path", "data_type"],
    ),
    _fn(
        "add_operation",
        "Append an operation block (op_id from list_operations) with optional params; "
        "visualization ops attach to the last/selected Reconstruct block. Returns the new block id.",
        {"op_id": {"type": "string"}, "params": {"type": "object"}},
        ["op_id"],
    ),
    _fn(
        "set_operation_params",
        "Set parameters of an existing block (values are clamped/validated like the Properties panel).",
        {"block_id": {"type": "string"}, "params": {"type": "object"}},
        ["block_id", "params"],
    ),
    _fn("remove_operation", "Remove a block (a Reconstruct block also removes its substeps).",
        {"block_id": {"type": "string"}}, ["block_id"]),
    _fn("set_operation_enabled", "Enable or disable a block without removing it.",
        {"block_id": {"type": "string"}, "enabled": {"type": "boolean"}}, ["block_id", "enabled"]),
    _fn("move_operation", "Move a block up (delta=-1) or down (delta=1).",
        {"block_id": {"type": "string"}, "delta": {"type": "integer"}}, ["block_id", "delta"]),
    _fn("select_operation", "Select a block and display the data as it is after that block.",
        {"block_id": {"type": "string"}}, ["block_id"]),
]

TOMO_PROFILE = AssistantProfile(
    name="tomo",
    system_prompt=TOMO_SYSTEM_PROMPT,
    params=TOMO_PARAMS,
    steps=TOMO_STEPS,
    extra_tools=TOMO_EXTRA_TOOLS,
    view_image_desc=(
        "Look at the data: attaches an image for you to inspect visually. source='view' is a "
        "snapshot of the current view (3D volume or 2D projection/slice viewer); source='frame' "
        "renders one projection (or z-slice of a reconstructed volume, in 'slices' mode), row 0 at "
        "top; source='frames_max' renders the per-pixel max over the stack. Visual estimates are "
        "approximate; use analyze_data for exact numbers."
    ),
    analyze_desc=(
        "Exact quantitative analysis of the current data: statistics (min/max/mean/median/"
        "percentiles/sum), the brightest features with position, centroid, FWHM and integrated "
        "intensity, and optional box integration. target='frame' (one projection or z-slice; "
        "pixels row, col), 'frames_sum' (sum over the stack), or 'volume' (the current 3D volume "
        "in voxel indices z, y, x)."
    ),
)


def _op_catalog() -> list[dict]:
    category = {}
    for menu, ops in tomo_ui.TOMO_MENUS:
        for op in ops:
            category.setdefault(op["id"], menu)
    for cat, ops in tomo_ui.MENU_SUBGROUPS.get("Tomography", []):
        for op in ops:
            category[op["id"]] = f"Tomography / {cat}"
    out = []
    for op_id, spec in tomo_ui.TOMO_OPS.items():
        params = []
        for p in spec.get("params", []):
            entry = {"name": p["name"], "type": p["type"], "default": p.get("default", "")}
            if p.get("choices"):
                entry["choices"] = p["choices"]
            if p.get("show_if"):
                entry["only_when"] = p["show_if"]
            params.append(entry)
        out.append({"op_id": op_id, "label": spec["label"], "category": category.get(op_id, ""), "params": params})
    return out


def make_tomo_handlers(state, ctrl, flush_status: Callable[[], dict]) -> dict[str, Callable[[dict], Any]]:
    """Tool handlers that drive the tomography pipeline through its existing controllers."""

    def _find(block_id):
        return next((b for b in state.pipeline or [] if b["id"] == str(block_id)), None)

    def _after():
        # Server-side changes only fire the pipeline observers (auto-run) on flush.
        state.flush()
        return flush_status()

    def list_operations(_args):
        return {"operations": _op_catalog()}

    def get_pipeline(_args):
        return {
            "blocks": [
                {k: b.get(k) for k in ("id", "op", "label", "enabled", "parent", "params")}
                for b in state.pipeline or []
            ],
            "selected_block": state.selected_op_id,
        }

    def open_data(args):
        path = os.path.expanduser(str(args.get("path", "")).strip())
        if not path or not os.path.exists(path):
            return {"error": f"Path does not exist: {path}"}
        params = {"path": path, "data_type": args.get("data_type", "Projections")}
        for key in ("angles_path", "ang_start", "ang_end"):
            if args.get(key) not in (None, ""):
                params[key] = os.path.expanduser(args[key]) if key == "angles_path" else args[key]
        block = next((b for b in state.pipeline or [] if b.get("op") == "open_data"), None)
        if block is None:
            ctrl.tomo_add_op("open_data", label="Data", params=params)
        else:
            for name, value in params.items():
                ctrl.tomo_set_param(block["id"], name, value)
        return {"ok": True, **_after()}

    def add_operation(args):
        op_id = str(args.get("op_id", ""))
        if op_id not in tomo_ui.TOMO_OPS:
            return {"error": f"Unknown op_id '{op_id}'. Call list_operations."}
        params = args.get("params") if isinstance(args.get("params"), dict) else None
        before = {b["id"] for b in state.pipeline or []}
        ctrl.tomo_add_op(op_id, params=params)
        new = [b["id"] for b in state.pipeline or [] if b["id"] not in before]
        if not new:
            return {"error": f"'{op_id}' was not added (visualization ops need a Reconstruct block first)."}
        return {"block_id": new[0], **_after()}

    def set_operation_params(args):
        block = _find(args.get("block_id"))
        if block is None:
            return {"error": f"No block '{args.get('block_id')}'. Call get_pipeline."}
        params = args.get("params") or {}
        if not isinstance(params, dict):
            return {"error": "params must be an object"}
        known = {p["name"] for p in tomo_ui.TOMO_OPS[block["op"]].get("params", [])}
        unknown = [k for k in params if k not in known]
        for name, value in params.items():
            if name in known:
                ctrl.tomo_set_param(block["id"], name, value)
        out = {"params": (_find(block["id"]) or {}).get("params"), **_after()}
        if unknown:
            out["unknown_params"] = unknown
        return out

    def remove_operation(args):
        if _find(args.get("block_id")) is None:
            return {"error": f"No block '{args.get('block_id')}'."}
        ctrl.tomo_remove_op(str(args["block_id"]))
        return _after()

    def set_operation_enabled(args):
        block = _find(args.get("block_id"))
        if block is None:
            return {"error": f"No block '{args.get('block_id')}'."}
        if bool(block.get("enabled", True)) != bool(args.get("enabled", True)):
            ctrl.tomo_toggle_op(block["id"])
        return _after()

    def move_operation(args):
        if _find(args.get("block_id")) is None:
            return {"error": f"No block '{args.get('block_id')}'."}
        ctrl.tomo_move_op(str(args["block_id"]), int(args.get("delta", 0)))
        return _after()

    def select_operation(args):
        if _find(args.get("block_id")) is None:
            return {"error": f"No block '{args.get('block_id')}'."}
        state.selected_op_id = str(args["block_id"])
        return _after()

    return {
        "list_operations": list_operations,
        "get_pipeline": get_pipeline,
        "open_data": open_data,
        "add_operation": add_operation,
        "set_operation_params": set_operation_params,
        "remove_operation": remove_operation,
        "set_operation_enabled": set_operation_enabled,
        "move_operation": move_operation,
        "select_operation": select_operation,
    }
