import os
import asyncio
import base64
import gc
import io
import math
import time
from pathlib import Path
import pathlib
from typing import Optional, Tuple
import importlib
import sys
import types
import argparse

import matplotlib
matplotlib.use("Agg") # use non-interactive backend for colormap rendering (Agg means "Anti-Grain Geometry")
import matplotlib.pyplot as plt          # noqa: E402
import matplotlib.cm as mpl_cm            # noqa: E402
import numpy as np

from trame.app import get_server # Trame server framework
from trame.ui.vuetify3 import SinglePageWithDrawerLayout 
from trame.ui.vuetify3 import SinglePageLayout 
from trame.widgets import vuetify3 as v3, vtk as vtk_widgets, html

from vtkmodules.vtkCommonDataModel import (
    vtkPlane, # for slicing the volume with axis-aligned planes
    vtkPiecewiseFunction, # for defining the opacity transfer function (mapping scalar values to opacity)
    vtkImageData, # in-memory 3D image the pipeline's NumPy result is wrapped in for display
)

from vtkmodules.vtkFiltersModeling import vtkOutlineFilter # to create a wireframe box around the volume
from vtkmodules.vtkIOImage import vtkTIFFReader # to read 3D TIFF files as vtkImageData
from vtkmodules.vtkRenderingCore import (
    vtkActor, # for rendering the outline box
    vtkColorTransferFunction, # for defining the color transfer function (mapping scalar values to colors)
    vtkPolyDataMapper, # to map the outline geometry to graphics primitives
    vtkRenderer, # the main rendering engine that manages the scene
    vtkRenderWindow, # the window that displays the rendered scene
    vtkRenderWindowInteractor, # handles user interaction (mouse, keyboard) with the render window
    vtkVolume, # the actor type for volume rendering
    vtkVolumeProperty, # holds the properties of the volume rendering (color, opacity, shading, etc.)
    vtkImageSlice,
    vtkWindowToImageFilter,  # reads the rendered view back for the assistant's snapshots
)
from vtkmodules.vtkRenderingVolumeOpenGL2 import vtkSmartVolumeMapper # the GPU-accelerated volume mapper that does the actual rendering of the 3D data
from vtkmodules.vtkRenderingImage import vtkImageResliceMapper # maps a 3D volume to a 2D slice plane
from vtkmodules.util import numpy_support

from vtkmodules.vtkInteractionStyle import vtkInteractorStyleTrackballCamera # allows the user to rotate/zoom/pan the view with mouse interactions (trackball style)
from vtkmodules.vtkInteractionStyle import vtkInteractorStyleImage  # 2D pan/zoom for the projection viewer
import vtkmodules.vtkInteractionStyle  # noqa – required
import vtkmodules.vtkRenderingOpenGL2  # noqa – required
# the above two imports are needed to ensure the appropriate VTK rendering and interaction styles are registered, even if we don't directly reference them in the code

from voxel.features.base import FeatureContext
from voxel.metadata import META
from voxel.features.tomo import ui as tomo_ui
from voxel.features.tomo.feature import TomographyFeature
from voxel.features.tomo import pipeline as tomo_pipeline
from voxel.ui.assets import install_favicon
from voxel.app.assistant import ChatAssistant, build_chat_panel
from voxel.features.tomo.assistant import TOMO_PROFILE, make_tomo_handlers


def create_tomo_server():
    ################
    # VTK pipeline #
    ################
    renderer = vtkRenderer()
    # Vertical gradient: Background is the bottom color, Background2 the top.
    renderer.GradientBackgroundOn()
    renderer.SetBackground(0.02, 0.05, 0.20)  # deep dark blue
    renderer.SetBackground2(0.85, 0.86, 0.88)  # bright gray

    render_window = vtkRenderWindow()
    render_window.AddRenderer(renderer)
    render_window.SetSize(1024, 768) # initial window size (can be resized by user)
    render_window.SetOffScreenRendering(1) # enable off-screen rendering for web-based applications (no native window needed)

    interactor = vtkRenderWindowInteractor()
    interactor.SetRenderWindow(render_window)
    style_3d = vtkInteractorStyleTrackballCamera()
    style_2d = vtkInteractorStyleImage()
    interactor.SetInteractorStyle(style_3d)
    interactor.EnableRenderOff()

    volume_mapper = vtkSmartVolumeMapper()
    volume_mapper.SetBlendModeToComposite() # default blend mode (user can change to max/min/avg intensity)

    color_tf = vtkColorTransferFunction()
    opacity_tf = vtkPiecewiseFunction()

    vol_property = vtkVolumeProperty()
    vol_property.SetIndependentComponents(True)
    vol_property.SetInterpolationTypeToLinear() # smooth interpolation between voxels for better quality (can be set to nearest for sharper but blockier look)
    vol_property.SetColor(color_tf)
    vol_property.SetScalarOpacity(opacity_tf)
    vol_property.ShadeOn() # enable lighting by default for better depth perception, user can toggle off if desired
    vol_property.SetAmbient(0.2)
    vol_property.SetDiffuse(0.7)
    vol_property.SetSpecular(0.3)
    vol_property.SetSpecularPower(10.0) # shininess of the specular highlight (higher = smaller, sharper highlight)

    volume_actor = vtkVolume()
    volume_actor.SetMapper(volume_mapper)
    volume_actor.SetProperty(vol_property)
    volume_actor.VisibilityOff() # start with volume hidden until a file is loaded
    renderer.AddVolume(volume_actor)

    slice_actors = {}
    slice_mappers = {}
    for axis in ("x", "y", "z"):
        mapper = vtkImageResliceMapper()
        mapper.SliceFacesCameraOff()
        mapper.SliceAtFocalPointOff()
        actor = vtkImageSlice()
        actor.SetMapper(mapper)
        actor.VisibilityOff()
        renderer.AddViewProp(actor)
        slice_mappers[axis] = mapper
        slice_actors[axis] = actor

    tilt_slice_plane = vtkPlane()
    tilt_slice_plane.SetNormal(0, 0, 1) # z
    tilt_slice_plane.SetOrigin(0, 0, 0)
    slice_mappers["z"].SetSlicePlane(tilt_slice_plane)

    # Clipping planes for axis-aligned slicing (6 planes: +X, -X, +Y, -Y, +Z, -Z)
    clip_planes = {}
    for axis_name, normal in [("x_min", (1,0,0)), ("x_max", (-1,0,0)),
                            ("y_min", (0,1,0)), ("y_max", (0,-1,0)),
                            ("z_min", (0,0,1)), ("z_max", (0,0,-1))]:
        plane = vtkPlane()
        plane.SetNormal(*normal)
        plane.SetOrigin(0, 0, 0)
        clip_planes[axis_name] = plane
        volume_mapper.AddClippingPlane(plane)

    # Outline (bounding box)
    outline_filter = vtkOutlineFilter()
    outline_mapper = vtkPolyDataMapper()
    outline_mapper.SetInputConnection(outline_filter.GetOutputPort())
    outline_actor = vtkActor()
    outline_actor.SetMapper(outline_mapper)
    outline_actor.GetProperty().SetColor(1.0, 1.0, 1.0) # white outline
    outline_actor.GetProperty().SetLineWidth(1)
    outline_actor.VisibilityOff() # start with outline hidden until a file is loaded
    renderer.AddActor(outline_actor)

    renderer.ResetCamera() # reset camera to fit the scene

    # Colormap presets sampled from matplotlib
    _MPL_CMAP_NAMES = [
        # Perceptually uniform
        "viridis", "plasma", "inferno", "magma", "cividis",
        # Sequential
        "gray", "hot", "bone", "copper", "cool", "spring", "summer",
        "autumn", "winter", "YlOrRd", "YlGnBu", "RdPu",
        # Diverging (ParaView favourites)
        "coolwarm", "bwr", "seismic", "RdBu", "RdYlBu", "RdYlGn",
        # Qualitative / misc
        "jet", "rainbow", "turbo", "gnuplot", "gnuplot2", "nipy_spectral",
    ]

    # Keep only the ones actually available in this matplotlib version
    def _cmap_available(name: str) -> bool:
        try:
            matplotlib.colormaps[name]
            return True
        except (ValueError, KeyError):
            return False

    MPL_CMAP_NAMES = [n for n in _MPL_CMAP_NAMES if _cmap_available(n)]
    if not MPL_CMAP_NAMES:
        MPL_CMAP_NAMES = ["viridis"] # fallback to viridis if none of the preferred colormaps are available

    _N_CMAP_SAMPLES = 64  # number of RGB samples per colormap
    # an RGB sample is a tuple of (fraction, r, g, b) where fraction is in [0,1] and r,g,b are in [0,1]
    # fraction is the position along the colormap gradient (0 = start, 1 = end), and r,g,b are the corresponding color values at that position

    def _sample_mpl_colormap(name: str, n: int = _N_CMAP_SAMPLES) -> list[tuple[float, float, float, float]]:
        """Return [(frac, r, g, b), ...] sampled from a matplotlib colormap."""
        cmap = matplotlib.colormaps[name]
        return [(i / (n - 1), *cmap(i / (n - 1))[:3]) for i in range(n)]


    # Pre-sample all colormaps
    COLORMAPS: dict[str, list[tuple[float, float, float, float]]] = {
        name: _sample_mpl_colormap(name) for name in MPL_CMAP_NAMES
    }

    COLORMAP_ITEMS = [{"title": name, "value": name} for name in MPL_CMAP_NAMES]


    def _generate_colormap_preview(name: str, width: int = 300, height: int = 20) -> str:
        """Render a colormap bar as a base64 PNG data-URI."""
        cmap = matplotlib.colormaps[name]
        gradient = np.linspace(0, 1, width).reshape(1, -1)
        gradient = np.vstack([gradient] * height)

        fig, ax = plt.subplots(figsize=(width / 100, height / 100), dpi=100)
        ax.imshow(gradient, aspect="auto", cmap=cmap)
        ax.set_axis_off()
        fig.subplots_adjust(left=0, right=1, top=1, bottom=0)

        buf = io.BytesIO()
        fig.savefig(buf, format="png", bbox_inches="tight", pad_inches=0, dpi=100)
        plt.close(fig)
        buf.seek(0)
        b64 = base64.b64encode(buf.read()).decode("ascii")
        return f"data:image/png;base64,{b64}"


    # Pre-render preview images
    COLORMAP_PREVIEWS: dict[str, str] = {
        name: _generate_colormap_preview(name) for name in MPL_CMAP_NAMES
    }


    ##########################
    # Trame server and state #
    ##########################
    tomo_meta = META["apps"]["tomo"]
    server = get_server(name=tomo_meta["server_name"])
    state, ctrl = server.state, server.controller
    install_favicon(server, tomo_meta["tab_title"])
    # Chat panel / assistant button styles (static, browser-cached).
    server.enable_module({
        "serve": {"voxel_ui": str(Path(__file__).resolve().parents[2] / "ui" / "web")},
        "styles": ["voxel_ui/chat.css"],
    })

    state.drawer_split = 0.5  # fraction of drawer height given to the Pipeline section

    state.setdefault("tiff_path", "")
    state.setdefault("opacity_scale", 1.0)
    state.setdefault("shade", True)
    state.setdefault("scalar_range", "—")
    state.setdefault("dimensions", "—")
    state.setdefault("loaded", False)

    # Colormap / contrast / blend / lighting
    state.setdefault("colormap", "gray")
    state.setdefault("colormap_preview", COLORMAP_PREVIEWS.get("gray", ""))
    state.setdefault("contrast_low", 0.0)   # fraction of data range [0..1]
    state.setdefault("contrast_high", 1.0)
    state.setdefault("blend_mode", 0)        # 0=Composite, 1=MaxIP, 2=MinIP, 3=Average
    state.setdefault("ambient", 0.2)
    state.setdefault("diffuse", 0.7)
    state.setdefault("specular", 0.3)
    state.setdefault("show_outline", True)
    # Opacity control points: list of {x: frac, y: opacity} in [0,1]×[0,1]
    state.setdefault("opacity_points", [
        {"x": 0.0,  "y": 0.0},
        {"x": 0.10, "y": 0.02},
        {"x": 0.40, "y": 0.10},
        {"x": 0.70, "y": 0.30},
        {"x": 1.0,  "y": 0.75},
    ])

    # Slicing (clip fractions 0..1 along each axis)
    state.setdefault("slice_x_min", 0.0)
    state.setdefault("slice_x_max", 1.0)
    state.setdefault("slice_y_min", 0.0)
    state.setdefault("slice_y_max", 1.0)
    state.setdefault("slice_z_min", 0.0)
    state.setdefault("slice_z_max", 1.0)

    # File-browser dialog state
    state.setdefault("browser_open", False)
    state.setdefault("browser_path", str(Path.home()))
    state.setdefault("browser_items", [])  # list[dict] shown in the dialog list
    state.setdefault("browser_selected", [])  # currently highlighted item(s)

    # "Select data type" dialog shown after a file is chosen in the browser
    state.setdefault("data_type_open", False)
    state.setdefault("data_type_loading", "")

    # Manual Image Alignment dialog
    state.setdefault("align_man_dialog", False)
    state.setdefault("cur_img", 0)
    state.setdefault("ref_img", 0)

    # Tilt series projection slider bar
    state.setdefault("tomo_projection_index", 0)
    state.setdefault("tomo_projection_max", 0)
    state.setdefault("tomo_projection_view", False)
    state.setdefault("tomo_projection_angle", "")
    state.setdefault("tomo_playing", False)
    # Volumes can be shown in 3D or as z slices in the 2D frame viewer.
    state.setdefault("tomo_volume_mode", "3d")
    state.setdefault("tomo_has_volume", False)
    state.setdefault("tomo_stack_kind", "projection")  # what the 2D viewer is scrubbing
    state.setdefault("tomo_angle_source", "")
    state.setdefault("tomo_is_open_data", False)
    state.setdefault("tomo_is_tilt_series", False)
    state.setdefault("tomo_is_recon", False)
    state.setdefault("tomo_recon_running", False)
    state.setdefault("tomo_recon_error", "")

    # Volume rendering panel (shown while a 3-D volume is displayed)
    state.setdefault("tomo_volume_visible", False)
    state.setdefault("tomo_volume_panel", True)
    state.setdefault("tomo_data_min", 0.0)
    state.setdefault("tomo_data_max", 1.0)
    state.colormap_items = COLORMAP_ITEMS

    _baseline_opacity: list[tuple[float, float, float, float]] = []
    _active_reader = None  # prevent reader from being garbage-collected
    _tilt_image = None  # keep the current projection's vtkImageData alive
    _tilt_stack = None  # (theta, y, x) projection stack shown frame by frame
    _play_task = None
    _data_range = (0.0, 1.0)  # raw scalar range of the loaded data
    _volume_bounds = (0.0, 1.0, 0.0, 1.0, 0.0, 1.0)  # xmin,xmax,ymin,ymax,zmin,zmax
    # Bridge between the workflow and the scene: "base" holds the loaded dataset
    # (a pipeline.TomoData) that tomo_run_pipeline feeds through run_pipeline;
    # "result" caches the last pipeline output; "browse_target" routes a
    # file-browser pick into a specific pipeline block param (see _fb_open).
    _pipeline_io: dict = {}

    _DATA_TYPE_KIND = {"Volume": "volume", "Projections": "tilt_series"}


    def _update_clip_planes():
        """Position clipping planes based on current slice fractions and data bounds."""
        xmin, xmax, ymin, ymax, zmin, zmax = _volume_bounds

        fx0, fx1 = float(state.slice_x_min), float(state.slice_x_max)
        fy0, fy1 = float(state.slice_y_min), float(state.slice_y_max)
        fz0, fz1 = float(state.slice_z_min), float(state.slice_z_max)

        # x_min plane: normal (+1,0,0), clips everything below origin.x
        clip_planes["x_min"].SetOrigin(xmin + fx0 * (xmax - xmin), 0, 0)
        # x_max plane: normal (-1,0,0), clips everything above origin.x
        clip_planes["x_max"].SetOrigin(xmin + fx1 * (xmax - xmin), 0, 0)
        # y_min
        clip_planes["y_min"].SetOrigin(0, ymin + fy0 * (ymax - ymin), 0)
        # y_max
        clip_planes["y_max"].SetOrigin(0, ymin + fy1 * (ymax - ymin), 0)
        # z_min
        clip_planes["z_min"].SetOrigin(0, 0, zmin + fz0 * (zmax - zmin))
        # z_max
        clip_planes["z_max"].SetOrigin(0, 0, zmin + fz1 * (zmax - zmin))

    BLEND_MODE_ITEMS = [
        {"title": "Composite", "value": 0},
        {"title": "Max Intensity", "value": 1},
        {"title": "Min Intensity", "value": 2},
        {"title": "Average Intensity", "value": 3},
    ]
    state.blend_mode_items = BLEND_MODE_ITEMS


    ###########
    # helpers #
    ###########
    def _view_update():
        fn = getattr(ctrl, "view_update", None)
        if callable(fn):
            fn()

    def _snapshot_opacity():
        _baseline_opacity.clear()
        buf = [0.0, 0.0, 0.0, 0.0]
        for i in range(opacity_tf.GetSize()):
            opacity_tf.GetNodeValue(i, buf)
            _baseline_opacity.append(tuple(buf))

    def _apply_opacity_scale(scale: float):
        if not _baseline_opacity:
            return
        new_tf = vtkPiecewiseFunction()
        for x, y, m, s in _baseline_opacity:
            new_tf.AddPoint(x, max(0.0, min(y * scale, 1.0)), m, s)
        vol_property.SetScalarOpacity(new_tf)

    def _apply_colormap():
        """Rebuild the colour transfer function from current state."""
        lo_frac = float(state.contrast_low)
        hi_frac = float(state.contrast_high)
        if hi_frac <= lo_frac:
            hi_frac = lo_frac + 0.001

        raw_lo, raw_hi = _data_range
        raw_span = raw_hi - raw_lo if raw_hi > raw_lo else 1.0
        # Map contrast fractions to actual scalar values
        c_lo = raw_lo + lo_frac * raw_span
        c_hi = raw_lo + hi_frac * raw_span
        c_span = c_hi - c_lo

        cmap_name = state.colormap or "gray"
        nodes = COLORMAPS.get(cmap_name, COLORMAPS[MPL_CMAP_NAMES[0]])

        color_tf.RemoveAllPoints()
        for frac, r, g, b in nodes:
            color_tf.AddRGBPoint(c_lo + frac * c_span, r, g, b)

    def _apply_opacity_from_points():
        """Rebuild opacity TF from the control points stored in state."""
        lo, hi = _data_range
        span = hi - lo if hi > lo else 1.0

        opacity_tf.RemoveAllPoints()
        points = state.opacity_points or [{"x": 0, "y": 0}, {"x": 1, "y": 0.75}]
        for pt in sorted(points, key=lambda p: p["x"]):
            opacity_tf.AddPoint(lo + pt["x"] * span, pt["y"], 0.5, 0.0)

        _snapshot_opacity()
        _apply_opacity_scale(float(state.opacity_scale))

    def _setup_transfer_functions(data_range):
        nonlocal _data_range
        lo, hi = data_range
        if hi <= lo:
            hi = lo + 1.0
        _data_range = (lo, hi)
        state.tomo_data_min = float(lo)
        state.tomo_data_max = float(hi)

        # Reset contrast to full range
        state.contrast_low = 0.0
        state.contrast_high = 1.0

        # Reset opacity control points to default ramp
        state.opacity_points = [
            {"x": 0.0,  "y": 0.0},
            {"x": 0.10, "y": 0.02},
            {"x": 0.40, "y": 0.10},
            {"x": 0.70, "y": 0.30},
            {"x": 1.0,  "y": 0.75},
        ]

        _apply_colormap()
        _apply_opacity_from_points()

    def load_tiff(path_str: str):
        """Read a 3-D TIFF and feed it into the volume pipeline."""
        resolved = Path(path_str).expanduser().resolve() if path_str else None

        if not resolved or not resolved.is_file():
            volume_actor.VisibilityOff()
            state.loaded = False
            state.scalar_range = "—"
            state.dimensions = "—"
            _view_update()
            return

        nonlocal _active_reader
        try:
            reader = vtkTIFFReader()
            reader.SetFileName(str(resolved))
            reader.Update()
            _active_reader = reader  # prevent garbage collection

            image = reader.GetOutput()
            dims = image.GetDimensions()
            srange = image.GetScalarRange()

            volume_mapper.SetInputConnection(reader.GetOutputPort())
            outline_filter.SetInputConnection(reader.GetOutputPort())
            _setup_transfer_functions(srange)

            spacing = image.GetSpacing()
            unit_dist = max(float(max(spacing)), 1e-3) if spacing else 1.0
            vol_property.SetScalarOpacityUnitDistance(unit_dist)
            vol_property.SetShade(bool(state.shade))

            volume_actor.VisibilityOn()
            outline_actor.SetVisibility(bool(state.show_outline))

            # Store bounds and reset slice fractions
            nonlocal _volume_bounds
            _volume_bounds = image.GetBounds()  # (xmin,xmax,ymin,ymax,zmin,zmax)
            state.slice_x_min = 0.0
            state.slice_x_max = 1.0
            state.slice_y_min = 0.0
            state.slice_y_max = 1.0
            state.slice_z_min = 0.0
            state.slice_z_max = 1.0
            _update_clip_planes()

            renderer.ResetCamera()

            state.scalar_range = f"{srange[0]:.3f} – {srange[1]:.3f}"
            state.dimensions = f"{dims[0]} × {dims[1]} × {dims[2]}"
            state.loaded = True
            state.tomo_volume_visible = True
            state.tomo_projection_view = False
            interactor.SetInteractorStyle(style_3d)
            renderer.GetActiveCamera().ParallelProjectionOff()
            state.tiff_path = str(resolved)
        except Exception as exc:  # noqa: BLE001
            volume_actor.VisibilityOff()
            state.loaded = False

        _view_update()

    # connect the tomography pipeline (works in in NumPy via pipeline.TomoData) 
    # to the VTK scene. load_data() reads a file into a TomoData; 
    # _show_numpy_volume() renders any NumPy volume (a freshly loaded
    # dataset OR a pipeline result) through the same volume_mapper/outline that
    # load_tiff uses.
    def _show_numpy_volume(vol):
        """Wrap a 3-D NumPy array as vtkImageData and display it as the volume."""
        nonlocal _active_reader, _volume_bounds
        arr = np.ascontiguousarray(np.asarray(vol, dtype=np.float32))
        if arr.ndim == 2:  # a single image -> a 1-slice volume
            arr = arr[np.newaxis, ...]
        nz, ny, nx = arr.shape
        img = vtkImageData()
        img.SetDimensions(nx, ny, nz)  # VTK is x-fastest; C-order (z,y,x) matches
        vtk_arr = numpy_support.numpy_to_vtk(arr.ravel(order="C"), deep=True)
        img.GetPointData().SetScalars(vtk_arr)
        _active_reader = img  # keep the image alive; the mapper only holds a ref

        volume_mapper.SetInputData(img)
        outline_filter.SetInputData(img)
        srange = img.GetScalarRange()
        _setup_transfer_functions(srange)
        vol_property.SetScalarOpacityUnitDistance(1.0)
        vol_property.SetShade(bool(state.shade))

        volume_actor.VisibilityOn()
        slice_actors["z"].VisibilityOff()  # hide any tilt-series projection view
        outline_actor.SetVisibility(bool(state.show_outline))
        state.tomo_volume_visible = True
        state.tomo_projection_view = False
        state.tomo_playing = False
        interactor.SetInteractorStyle(style_3d)
        renderer.GetActiveCamera().ParallelProjectionOff()

        _volume_bounds = img.GetBounds()
        state.slice_x_min = 0.0
        state.slice_x_max = 1.0
        state.slice_y_min = 0.0
        state.slice_y_max = 1.0
        state.slice_z_min = 0.0
        state.slice_z_max = 1.0
        _update_clip_planes()
        renderer.ResetCamera()

        state.scalar_range = f"{srange[0]:.3f} – {srange[1]:.3f}"
        state.dimensions = f"{nx} × {ny} × {nz}"
        state.loaded = True
        _view_update()

    def _projection_angle_label(idx):
        """Rotation angle of projection ``idx`` in degrees, or '' if angles are unknown."""
        data = _pipeline_io.get("shown") or _pipeline_io.get("result") or _pipeline_io.get("base")
        ang = getattr(data, "ang", None)
        if (state.tomo_stack_kind != "projection" or ang is None or _tilt_stack is None
                or len(ang) != _tilt_stack.shape[0]):
            return ""
        return f"{np.rad2deg(float(ang[idx])):.2f}\u00b0"

    def _show_projection_frame(index):
        """Render projection ``index`` of the stack as a flat 2D image."""
        nonlocal _tilt_image
        if _tilt_stack is None:
            return
        idx = max(0, min(int(index), _tilt_stack.shape[0] - 1))
        # Flip rows so row 0 is at the top (VTK's +y points up), matching the RSM frame viewer.
        frame = np.ascontiguousarray(_tilt_stack[idx][::-1, :])
        ny, nx = frame.shape
        img = vtkImageData()
        img.SetDimensions(nx, ny, 1)
        img.GetPointData().SetScalars(numpy_support.numpy_to_vtk(frame.ravel(order="C"), deep=True))
        _tilt_image = img  # keep alive; the mapper only holds a ref
        slice_mappers["z"].SetInputData(img)
        tilt_slice_plane.SetOrigin(0.0, 0.0, 0.0)
        slice_mappers["z"].Modified()
        state.tomo_projection_angle = _projection_angle_label(idx)

    def _fit_2d_camera(nx, ny):
        """Straight-on parallel camera framing an ``nx`` x ``ny`` image."""
        cam = renderer.GetActiveCamera()
        cam.ParallelProjectionOn()
        cx, cy = (nx - 1) / 2.0, (ny - 1) / 2.0
        cam.SetFocalPoint(cx, cy, 0.0)
        cam.SetPosition(cx, cy, float(max(nx, ny) + 10))
        cam.SetViewUp(0.0, 1.0, 0.0)
        win_w, win_h = render_window.GetSize()
        aspect = (win_w / win_h) if win_h else 1.0
        cam.SetParallelScale(max(ny / 2.0, (nx / 2.0) / aspect) * 1.05)
        renderer.ResetCameraClippingRange()

    def _show_tilt_series(prj, reset_index=False, kind="projection"):
        """Display a stack as a 2D image viewer, one frame at a time.

        Like the scattering-frame viewer: a straight-on parallel camera, no 3D
        outline, and a frame bar below the view to scrub / play through frames.
        ``kind`` is "projection" for a projection stack or "slice" for the z
        slices of a volume.
        """
        nonlocal _tilt_stack, _volume_bounds
        arr = np.asarray(prj, dtype=np.float32)
        if arr.ndim == 2:  # a single projection
            arr = arr[np.newaxis, ...]
        new_shape = _tilt_stack is None or _tilt_stack.shape[1:] != arr.shape[1:]
        if kind != state.tomo_stack_kind:
            reset_index = True
        state.tomo_stack_kind = kind
        _tilt_stack = arr
        ntheta, ny, nx = arr.shape

        # Contrast spans the whole stack so it stays fixed while scrubbing.
        _setup_transfer_functions((float(arr.min()), float(arr.max())))
        img_prop = slice_actors["z"].GetProperty()
        img_prop.SetLookupTable(color_tf)
        img_prop.UseLookupTableScalarRangeOn()

        state.tomo_projection_max = int(ntheta - 1)
        cur = int(state.tomo_projection_index or 0)
        if reset_index or cur > ntheta - 1:
            cur = ntheta // 2 if kind == "slice" else 0
            state.tomo_projection_index = cur
        _show_projection_frame(cur)

        volume_actor.VisibilityOff()
        outline_actor.VisibilityOff()
        slice_actors["z"].VisibilityOn()
        state.tomo_volume_visible = False
        state.tomo_projection_view = True
        interactor.SetInteractorStyle(style_2d)

        _volume_bounds = (0.0, nx - 1.0, 0.0, ny - 1.0, 0.0, 0.0)
        if reset_index or new_shape or not renderer.GetActiveCamera().GetParallelProjection():
            _fit_2d_camera(nx, ny)

        lo, hi = _data_range
        state.scalar_range = f"{lo:.3f} – {hi:.3f}"
        state.dimensions = f"{nx} × {ny} × {ntheta}"
        state.loaded = True
        _view_update()

    def _read_zarr_stack(root):
        """Stack a Zarr group of per-projection 2-D arrays into (theta, y, x).

        Targets ``sim_data/scan_64`` (subgroups 0000..0019, each a 2-D
        projection). Falls back to reading a single Zarr array store.
        """
        import zarr  # optional dep; only needed for Zarr datasets

        group = zarr.open_group(str(root), mode="r")
        keys = sorted(k for k in group.array_keys() if group[k].ndim >= 2)
        if not keys:
            return np.asarray(zarr.open_array(str(root), mode="r"))
        return np.stack([np.asarray(group[k]) for k in keys], axis=0)

    def _read_hdf5(path):
        """Read an HDF5/NeXus file into a NumPy array.

        Prefers the standard NeXus path ``/entry/data/data``; otherwise picks
        the largest multi-dimensional dataset found in the file.
        """
        import h5py  # optional dep; only needed for HDF5 datasets

        with h5py.File(str(path), "r") as f:
            if "/entry/data/data" in f:
                return np.squeeze(np.asarray(f["/entry/data/data"]))

            best = {"dset": None, "size": -1}

            def _visit(name, obj):
                if isinstance(obj, h5py.Dataset) and obj.ndim >= 2:
                    if obj.size > best["size"]:
                        best["size"] = obj.size
                        best["dset"] = name

            f.visititems(_visit)
            if best["dset"] is None:
                raise ValueError(f"No 2-D+ dataset found in HDF5 file: {path.name}")
            return np.squeeze(np.asarray(f[best["dset"]]))

    def _read_array(path):
        """Read a dataset path into a NumPy array (TIFF stack, .npy, HDF5, or Zarr)."""
        p = Path(path)
        if p.is_dir() or (p / "zarr.json").exists():
            return _read_zarr_stack(p)
        suffix = p.suffix.lower()
        if suffix in (".tif", ".tiff"):
            import tifffile
            return np.asarray(tifffile.imread(str(p)))
        if suffix == ".npy":
            return np.load(str(p))
        if suffix in (".h5", ".hdf5", ".nxs"):
            return _read_hdf5(p)
        if suffix == ".zarr":
            return _read_zarr_stack(p)
        raise ValueError(f"Unsupported dataset type: {p.name}")

    _ANGLE_DSETS = ("/exchange/theta", "/entry/data/rotation_angle", "/entry/sample/rotation_angle")
    _ANGLE_NAMES = ("theta", "rotation_angle", "rotation_angles", "angles", "angle", "omega")

    def _to_degrees(values, units):
        """Angles as a float array in degrees; ``units`` mentioning 'rad' means radians."""
        ang = np.asarray(values, dtype=float).ravel()
        if isinstance(units, bytes):
            units = units.decode(errors="ignore")
        return np.rad2deg(ang) if "rad" in str(units or "").lower() else ang

    def _read_embedded_angles(path, nproj):
        """Per-projection angles (degrees) stored inside the data file, or None.

        HDF5/NeXus: a known angle dataset, else any 1-D dataset named like an
        angle with one value per projection. Zarr: an angle-named array or group
        attribute, else an angle attribute on each projection array.
        """
        p = Path(path)
        suffix = p.suffix.lower()
        if suffix in (".h5", ".hdf5", ".nxs"):
            import h5py

            with h5py.File(str(p), "r") as f:
                found = [d for d in _ANGLE_DSETS if d in f]

                def _visit(name, obj):
                    if (isinstance(obj, h5py.Dataset) and obj.ndim == 1
                            and name.rsplit("/", 1)[-1].lower() in _ANGLE_NAMES):
                        found.append(name)

                f.visititems(_visit)
                for name in found:
                    if f[name].size == nproj:
                        return _to_degrees(f[name][()], f[name].attrs.get("units"))
            return None
        if p.is_dir() or suffix == ".zarr":
            import zarr

            try:
                group = zarr.open_group(str(p), mode="r")
            except Exception:  # noqa: BLE001 - a bare array store has no angle metadata
                return None
            units = group.attrs.get("angle_units", group.attrs.get("units"))
            for name in _ANGLE_NAMES:
                if name in group.array_keys() and group[name].ndim == 1 and group[name].size == nproj:
                    return _to_degrees(group[name][...], group[name].attrs.get("units", units))
                if name in group.attrs and np.size(group.attrs[name]) == nproj:
                    return _to_degrees(group.attrs[name], units)
            keys = sorted(k for k in group.array_keys() if group[k].ndim >= 2)
            if len(keys) == nproj:
                for name in _ANGLE_NAMES:
                    vals = [group[k].attrs.get(name) for k in keys]
                    if all(v is not None for v in vals):
                        return _to_degrees(vals, group[keys[0]].attrs.get("units", units))
        return None

    def _read_angles(path):
        """Read a 1-D list of rotation angles in degrees (text/CSV, .npy, or HDF5)."""
        p = Path(path).expanduser()
        suffix = p.suffix.lower()
        if suffix == ".npy":
            ang = np.load(str(p))
        elif suffix in (".h5", ".hdf5", ".nxs"):
            import h5py

            with h5py.File(str(p), "r") as f:
                name = next((d for d in _ANGLE_DSETS if d in f), None)
                if name is None:
                    found = []

                    def _visit(n, obj):
                        if isinstance(obj, h5py.Dataset) and obj.ndim == 1:
                            found.append(n)

                    f.visititems(_visit)
                    if not found:
                        raise ValueError(f"No 1-D angle dataset found in {p.name}")
                    name = found[0]
                ang = np.asarray(f[name])
        else:
            ang = np.loadtxt(str(p), delimiter="," if suffix == ".csv" else None)
        return np.asarray(ang, dtype=float).ravel()

    def _resolve_angles(params, nproj):
        """Rotation angles (degrees) and their source, in priority order.

        1. angles stored in the data file itself, 2. the Rotation Angles file,
        3. evenly spaced Start/End angles. Returns ``(None, reason)`` if unset.
        """
        file_ang = _pipeline_io.get("file_angles")
        if file_ang is not None and file_ang.size == nproj:
            return file_ang, "data file"
        angles_path = params.get("angles_path")
        if angles_path:
            try:
                ang_deg = _read_angles(angles_path)
            except Exception as exc:  # noqa: BLE001
                return None, f"could not read angle file ({exc})"
            if ang_deg.size != nproj:
                return None, f"angle file has {ang_deg.size} angles for {nproj} projections"
            return ang_deg, "angle file"
        try:
            start = float(params.get("ang_start"))
            end = float(params.get("ang_end"))
        except (TypeError, ValueError):
            return None, "not set"
        if start == end:
            return None, "not set"
        # Endpoint-inclusive, matching tomopy.angles.
        return np.linspace(start, end, nproj), "start/end angles"

    def load_data(path_str, kind="tilt_series"):
        """Load a dataset into the *base* TomoData and display it.

        File -> Open Data routes here. The loaded array becomes
        ``_pipeline_io['base']`` -- the TomoData that ``tomo_run_pipeline`` feeds
        through ``pipeline.run_pipeline``. It is also shown immediately so the
        user sees the input before running the pipeline.
        """
        resolved = Path(path_str).expanduser()
        if not resolved.exists():
            return
        try:
            arr = _read_array(resolved)
        except Exception as exc:  # noqa: BLE001
            return
        _pipeline_io["file_angles"] = None
        if kind == "tilt_series" and np.ndim(arr) == 3:
            try:
                _pipeline_io["file_angles"] = _read_embedded_angles(resolved, np.shape(arr)[0])
            except Exception:  # noqa: BLE001 - fall back to the other angle sources
                pass
        data = tomo_pipeline.TomoData(kind=kind)
        data = data.with_(recon=arr) if kind == "volume" else data.with_(prj=arr)
        _pipeline_io["base"] = data
        # Record the base extents (x=cols, y=rows, z=depth/theta) so the Crop
        # editor can bound its x/y/z max inputs. Kept off the displayed-result
        # path (which the auto-run mutates) so crop bounds stay at full size.
        base_arr = np.asarray(arr)
        if base_arr.ndim >= 3:
            bnz, bny, bnx = base_arr.shape[-3], base_arr.shape[-2], base_arr.shape[-1]
        elif base_arr.ndim == 2:
            bnz, bny, bnx = 1, base_arr.shape[0], base_arr.shape[1]
        else:
            bnz = bny = bnx = 0
        state.tomo_dim_x = int(bnx)
        state.tomo_dim_y = int(bny)
        state.tomo_dim_z = int(bnz)
        try:
            if kind == "tilt_series":
                _show_tilt_series(arr, reset_index=True)
            else:
                _show_numpy_volume(arr)
        except Exception as exc:  # noqa: BLE001
            return
        state.tiff_path = str(resolved)

    # file browser helpers
    def _list_directory(directory: str) -> list[dict]:
        """Return a sorted list of entries for *directory*."""
        p = Path(directory).expanduser().resolve()
        if not p.is_dir():
            return []

        items: list[dict] = []

        # Directories first (sorted)
        dirs = sorted(
            (d for d in p.iterdir() if d.is_dir() and not d.name.startswith(".")),
            key=lambda d: d.name.lower(),
        )
        for d in dirs:
            items.append(
                {
                    "title": d.name,
                    "value": str(d),
                    "props": {"prependIcon": "mdi-folder"},
                    "is_dir": True,
                }
            )

        # Dataset files: TIFF stacks + .npy arrays + HDF5 files (sorted)
        tiff_files = sorted(
            (
                f
                for f in p.iterdir()
                if f.is_file()
                and f.suffix.lower()
                in (".tif", ".tiff", ".npy", ".h5", ".hdf5", ".nxs")
            ),
            key=lambda f: f.name.lower(),
        )
        for f in tiff_files:
            size_mb = f.stat().st_size / (1024 * 1024)
            items.append(
                {
                    "title": f.name,
                    "value": str(f),
                    "props": {"prependIcon": "mdi-file-image", "subtitle": f"{size_mb:.1f} MB"},
                    "is_dir": False,
                }
            )

        return items

    def open_browser():
        """Open the file-browser dialog starting at the current browser_path."""
        path = state.browser_path or str(Path.home())
        state.browser_path = path
        state.browser_items = _list_directory(path)
        state.browser_selected = []
        state.browser_open = True

    def browser_navigate(entry_value):
        """Called when the user clicks a row in the file list."""
        if not entry_value:
            return

        target = Path(entry_value)
        if target.is_dir():
            # Navigate into the directory
            state.browser_path = str(target)
            state.browser_items = _list_directory(str(target))
            state.browser_selected = []
        else:
            # It's a file – select it
            state.browser_selected = [entry_value]

    def browser_go_up():
        """Navigate to the parent directory."""
        current = Path(state.browser_path).expanduser().resolve()
        parent = current.parent
        if parent != current:
            state.browser_path = str(parent)
            state.browser_items = _list_directory(str(parent))
            state.browser_selected = []

    def browser_confirm():
        """Load the highlighted file, or route it into a pipeline param.

        Normally the pick becomes the base dataset (load_data). When the browser
        was opened for a specific block parameter (via _fb_open, which sets
        ``browse_target``), the pick is written into that param instead.
        """
        selected = state.browser_selected
        target = _pipeline_io.pop("browse_target", None)
        state.browser_open = False
        if not selected or len(selected) == 0:
            return
        chosen = selected[0]
        if target:
            try:
                _, op_id, name = target.split("::")
                ctrl.tomo_set_param(op_id, name, chosen)
            except ValueError:
                pass
        else:
            # Don't load until user selects data type, Open Data block is added afterward.
            _pipeline_io["pending_open_path"] = chosen
            state.data_type_loading = ""
            state.data_type_open = True

    @server.trigger("tomo_choose_data_type")
    async def choose_data_type(data_type):
        """Load the pending file once a data-type button is clicked.

        Clicking the data type button activates a loading circle until the file is loaded.
        An Open Data pipeline block is added with the chosen ``data_type``, 
        shown in the Properties panel.
        """
        path = _pipeline_io.pop("pending_open_path", None)
        if not path:
            state.data_type_loading = ""
            state.data_type_open = False
            return
        # Yield once so the spinner paints before the blocking load begins.
        await asyncio.sleep(0)
        try:
            ctrl.tomo_add_op(
                "open_data",
                label="Data",
                params={"path": path, "data_type": data_type},
            )
        finally:
            state.data_type_loading = ""
            state.data_type_open = False

    def browser_cancel():
        _pipeline_io.pop("browse_target", None)
        state.browser_open = False

    ctrl.open_browser = open_browser
    ctrl.browser_navigate = browser_navigate
    ctrl.browser_go_up = browser_go_up
    ctrl.browser_confirm = browser_confirm
    ctrl.browser_cancel = browser_cancel

    def open_align_man():
        """Open the (blank) Manual Image Alignment dialog."""
        state.align_man_dialog = True

    ctrl.open_align_man = open_align_man

    # Menu ops that open a dialog instead of appending a pipeline block.
    _DIALOG_OP_HANDLERS = {"align_man": open_align_man}

    def _menu_click(op):
        """Resolve a menu op to its click handler.

        Dialog ops open their dialog, File ops route to app handlers, and every
        other op appends a pipeline block via tomo_add_op.
        """
        handler = _DIALOG_OP_HANDLERS.get(op["id"])
        if handler is not None:
            return handler
        if op["id"] == "open_data":
            return ctrl.open_browser
        if op["id"] == "save_data":
            return ctrl.tomo_save_data
        return (ctrl.tomo_add_op, f"['{op['id']}']")

    # Opacity preset curves
    _OPACITY_PRESETS = {
        "linear": [
            {"x": 0.0, "y": 0.0},
            {"x": 1.0, "y": 1.0},
        ],
        "ramp_up": [
            {"x": 0.0, "y": 0.0},
            {"x": 0.10, "y": 0.0},
            {"x": 0.40, "y": 0.05},
            {"x": 0.70, "y": 0.25},
            {"x": 1.0,  "y": 0.80},
        ],
        "ramp_down": [
            {"x": 0.0, "y": 0.80},
            {"x": 0.30, "y": 0.25},
            {"x": 0.60, "y": 0.05},
            {"x": 0.90, "y": 0.0},
            {"x": 1.0,  "y": 0.0},
        ],
        "tent": [
            {"x": 0.0, "y": 0.0},
            {"x": 0.50, "y": 1.0},
            {"x": 1.0,  "y": 0.0},
        ],
        "s_curve": [
            {"x": 0.0,  "y": 0.0},
            {"x": 0.15, "y": 0.01},
            {"x": 0.30, "y": 0.05},
            {"x": 0.50, "y": 0.50},
            {"x": 0.70, "y": 0.95},
            {"x": 0.85, "y": 0.99},
            {"x": 1.0,  "y": 1.0},
        ],
        "flat": [
            {"x": 0.0, "y": 0.5},
            {"x": 1.0, "y": 0.5},
        ],
    }

    def set_opacity_preset(preset_name: str):
        """Apply an opacity-curve preset by name."""
        pts = _OPACITY_PRESETS.get(preset_name)
        if pts is not None:
            state.opacity_points = [dict(p) for p in pts]

    ctrl.set_opacity_preset = set_opacity_preset
    state.opacity_preset_items = list(_OPACITY_PRESETS)


    ##########################
    # @state.change handlers #
    ##########################
    @state.change("opacity_scale")
    def _on_opacity(opacity_scale, **_kw):
        try:
            _apply_opacity_scale(float(opacity_scale))
        except (TypeError, ValueError):
            pass
        _view_update()

    @state.change("shade")
    def _on_shade(shade, **_kw):
        vol_property.SetShade(bool(shade))
        _view_update()

    @state.change("show_outline")
    def _on_outline(show_outline, **_kw):
        # Only show the outline once data is loaded; otherwise outline_filter has
        # no input and VTK's demand-driven pipeline errors on every render.
        outline_actor.SetVisibility(bool(show_outline) and bool(state.loaded) and not state.tomo_projection_view)
        _view_update()

    @state.change("slice_x_min", "slice_x_max",
                "slice_y_min", "slice_y_max",
                "slice_z_min", "slice_z_max")
    def _on_slice(**_kw):
        _update_clip_planes()
        _view_update()

    @state.change("colormap")
    def _on_colormap(colormap, **_kw):
        state.colormap_preview = COLORMAP_PREVIEWS.get(colormap, "")
        _apply_colormap()
        _view_update()

    @state.change("contrast_low", "contrast_high")
    def _on_contrast(contrast_low, contrast_high, **_kw):
        _apply_colormap()
        _view_update()

    @state.change("opacity_points")
    def _on_opacity_points(opacity_points, **_kw):
        _apply_opacity_from_points()
        _view_update()

    @state.change("blend_mode")
    def _on_blend_mode(blend_mode, **_kw):
        mode = int(blend_mode)
        if mode == 0:
            volume_mapper.SetBlendModeToComposite()
        elif mode == 1:
            volume_mapper.SetBlendModeToMaximumIntensity()
        elif mode == 2:
            volume_mapper.SetBlendModeToMinimumIntensity()
        elif mode == 3:
            volume_mapper.SetBlendModeToAverageIntensity()
        _view_update()

    @state.change("ambient")
    def _on_ambient(ambient, **_kw):
        vol_property.SetAmbient(float(ambient))
        _view_update()

    @state.change("diffuse")
    def _on_diffuse(diffuse, **_kw):
        vol_property.SetDiffuse(float(diffuse))
        _view_update()

    @state.change("specular")
    def _on_specular(specular, **_kw):
        vol_property.SetSpecular(float(specular))
        _view_update()

    @state.change("tomo_projection_index")
    def _on_projection_index(tomo_projection_index, **_kw):
        if not state.tomo_projection_view:
            return
        _show_projection_frame(tomo_projection_index)
        _view_update()

    async def _play_loop():
        """Advance the projection slider at 10 fps, looping back to 0 at the end."""
        nonlocal _play_task
        try:
            while state.tomo_playing and state.tomo_projection_view:
                nmax = int(state.tomo_projection_max or 0)
                if nmax <= 0:
                    break
                cur = int(state.tomo_projection_index or 0)
                with state:
                    state.tomo_projection_index = cur + 1 if cur < nmax else 0
                await asyncio.sleep(0.1)
        except asyncio.CancelledError:
            pass
        finally:
            _play_task = None
            with state:
                state.tomo_playing = False

    def _stop_play():
        nonlocal _play_task
        state.tomo_playing = False
        if _play_task is not None:
            _play_task.cancel()
            _play_task = None

    @ctrl.set("tomo_toggle_play")
    def tomo_toggle_play():
        nonlocal _play_task
        if state.tomo_playing:
            _stop_play()
            return
        state.tomo_playing = True
        _play_task = asyncio.get_event_loop().create_task(_play_loop())

    @ctrl.set("tomo_step_projection")
    def tomo_step_projection(delta):
        _stop_play()
        nmax = int(state.tomo_projection_max or 0)
        if nmax <= 0:
            return
        state.tomo_projection_index = (int(state.tomo_projection_index or 0) + int(delta)) % (nmax + 1)


    def _fb_open(target, mode="file"):
        # Remember which block param this browse is for, then open the browser;
        # browser_confirm writes the pick back into that param.
        _pipeline_io["browse_target"] = target
        open_browser()

    ctx = FeatureContext(server=server, state=state, ctrl=ctrl, fb_open=_fb_open)
    TomographyFeature().register_controllers(ctx)

    # The shared feature controllers report progress through ctrl.set_status;
    # provide a sink so those calls never raise (this app has no status widget).
    ctrl.set_status = lambda msg="": setattr(state, "status", msg)

    @ctrl.set("tomo_save_data")
    def tomo_save_data():
        return

    @ctrl.set("tomo_run_pipeline")
    def tomo_run_pipeline(include_recon=False):
        """Run the pipeline on the loaded data and display the result.

        Auto-runs stop before Reconstruct; the Run Reconstruction button sets
        ``include_recon`` to run it. Returns an error message, or None on success.
        """
        base = _pipeline_io.get("base")
        if base is None:
            return "No data loaded."
        steps: dict = {}
        _pipeline_io["steps"] = steps
        try:
            result = tomo_pipeline.run_pipeline(
                base,
                list(state.pipeline),
                stop_at_recon=not include_recon,
                on_step=lambda block, data: steps.__setitem__(block["id"], data),
            )
        except Exception as exc:  # noqa: BLE001
            return str(exc)
        _pipeline_io["result"] = result
        try:
            _display_data(steps.get(state.selected_op_id, result))
        except Exception as exc:  # noqa: BLE001
            return f"Could not display result: {exc}"

    def _display_data(data, force=True):
        """Show a TomoData: a reconstructed volume in 3D, projections in the 2D viewer."""
        if not force and data is _pipeline_io.get("shown"):
            return
        _pipeline_io["shown"] = data
        is_tilt = _pipeline_io.get("loaded_kind") == "tilt_series"
        state.tomo_has_volume = data.recon is not None
        if data.recon is not None and state.tomo_volume_mode == "slices":
            _show_tilt_series(np.asarray(data.recon), kind="slice")
        elif data.recon is not None:
            _show_numpy_volume(np.asarray(data.recon))
        elif data.prj is not None and is_tilt:
            _show_tilt_series(np.asarray(data.prj))
        elif data.prj is not None:
            _show_numpy_volume(np.asarray(data.prj))

    @state.change("tomo_volume_mode")
    def _on_volume_mode(**_kw):
        data = _pipeline_io.get("shown")
        if data is None or data.recon is None:
            return
        _stop_play()
        try:
            _display_data(data)
        except Exception:  # noqa: BLE001
            return

    @state.change("selected_op_id")
    def _show_selected_step(selected_op_id, **_kw):
        """Show the data as it stands after the clicked pipeline block."""
        steps = _pipeline_io.get("steps") or {}
        data = steps.get(selected_op_id, _pipeline_io.get("result"))
        if data is None:
            return
        try:
            _display_data(data, force=False)
        except Exception:  # noqa: BLE001
            return

    def _clear_scene():
        """Drop the loaded data and hide everything (e.g. the Data block was removed)."""
        for key in ("base", "result", "steps", "shown", "loaded_path", "loaded_kind", "loaded_angles", "file_angles"):
            _pipeline_io.pop(key, None)
        state.tomo_angle_source = ""
        _stop_play()
        volume_actor.VisibilityOff()
        outline_actor.VisibilityOff()
        slice_actors["z"].VisibilityOff()
        state.tomo_volume_visible = False
        state.tomo_projection_view = False
        state.tomo_has_volume = False
        state.loaded = False
        _view_update()

    def _maybe_reload_base():
        """Reload the base dataset when the Open Data block's path/type changes.

        Driving the load off pipeline state means changing the Data Type in the
        Properties dropdown (or the initial "Select data type" dialog) re-reads
        the file with the matching kind.
        """
        block = next((b for b in state.pipeline if b.get("op") == "open_data"), None)
        path = block["params"].get("path") if block else None
        if not path:
            if _pipeline_io.get("base") is not None:
                _clear_scene()
            return
        kind = _DATA_TYPE_KIND.get(block["params"].get("data_type"), "tilt_series")
        if (_pipeline_io.get("loaded_path") != path
                or _pipeline_io.get("loaded_kind") != kind):
            _pipeline_io["loaded_path"] = path
            _pipeline_io["loaded_kind"] = kind
            _pipeline_io.pop("loaded_angles", None)
            load_data(path, kind=kind)

        # Angles are applied separately so editing them doesn't re-read the dataset.
        base = _pipeline_io.get("base")
        if base is None or kind != "tilt_series" or base.prj is None:
            state.tomo_angle_source = ""
            return
        p = block["params"]
        angle_key = (p.get("angles_path", ""), p.get("ang_start", ""), p.get("ang_end", ""))
        if _pipeline_io.get("loaded_angles") == angle_key:
            return
        _pipeline_io["loaded_angles"] = angle_key
        ang_deg, source = _resolve_angles(p, np.asarray(base.prj).shape[0])
        if ang_deg is None:
            state.tomo_angle_source = f"Rotation angles: {source}"
        else:
            state.tomo_angle_source = (
                f"Rotation angles from {source}: {ang_deg.size} values, "
                f"{ang_deg.min():.2f}\u00b0 to {ang_deg.max():.2f}\u00b0"
            )
        _pipeline_io["base"] = base.with_(
            ang=None if ang_deg is None else np.deg2rad(ang_deg)
        )

    @state.change("pipeline")
    def _auto_run_pipeline(**_kw):
        state.tomo_recon_error = ""
        _maybe_reload_base()
        if _pipeline_io.get("base") is not None:
            tomo_run_pipeline()

    @server.trigger("tomo_reconstruct")
    async def tomo_reconstruct():
        """Run the whole pipeline including Reconstruct, using the loaded data and angles."""
        if not any(b.get("op") == "recon" and b.get("enabled", True) for b in state.pipeline):
            state.tomo_recon_error = "The Reconstruct block is disabled."
            return
        state.tomo_recon_error = ""
        state.tomo_recon_running = True
        state.flush()
        # Yield once so the button spinner paints before the blocking reconstruction.
        await asyncio.sleep(0)
        try:
            state.tomo_recon_error = tomo_run_pipeline(include_recon=True) or ""
        finally:
            state.tomo_recon_running = False

    # ---- LLM chat assistant ----------------------------------------------
    def _chat_summary():
        shown = _pipeline_io.get("shown")
        return {
            "data_loaded": bool(state.loaded),
            "data_path": state.tiff_path or None,
            "data_kind": _pipeline_io.get("loaded_kind"),
            "dims_xyz": [state.tomo_dim_x, state.tomo_dim_y, state.tomo_dim_z],
            "angles": state.tomo_angle_source or None,
            "n_pipeline_blocks": len(state.pipeline or []),
            "selected_block": state.selected_op_id,
            "has_reconstruction": bool(shown is not None and shown.recon is not None),
            "view": "3D volume" if state.tomo_volume_visible else (
                f"2D {state.tomo_stack_kind} viewer" if state.tomo_projection_view else "empty"),
            "frame": [state.tomo_projection_index, state.tomo_projection_max] if state.tomo_projection_view else None,
            "last_error": state.tomo_recon_error or None,
            "volume_shown": bool(state.tomo_volume_visible),
        }

    def _chat_capture_view():
        render_window.Render()
        w2i = vtkWindowToImageFilter()
        w2i.SetInput(render_window)
        w2i.SetInputBufferTypeToRGB()
        w2i.ReadFrontBufferOff()
        w2i.Update()
        img = w2i.GetOutput()
        w, h, _ = img.GetDimensions()
        arr = numpy_support.vtk_to_numpy(img.GetPointData().GetScalars()).reshape(h, w, -1)
        return np.ascontiguousarray(arr[::-1, :, :3])

    def _chat_data():
        shown = _pipeline_io.get("shown")
        vol = None
        if shown is not None:
            vol = shown.recon if shown.recon is not None else (
                shown.prj if _pipeline_io.get("loaded_kind") == "volume" else None)
        axes = None
        if vol is not None:
            vol = np.asarray(vol)
            axes = [np.arange(n, dtype=float) for n in vol.shape]
        return {
            "frames": _tilt_stack,
            "frame_kind": "z-slice" if state.tomo_stack_kind == "slice" else "projection",
            "volume": vol,
            "axes": axes,
            "space": "index",
            "frame_index": int(state.tomo_projection_index or 0),
            "beam_center": None,
            "log_view": False,
            "colormap": state.colormap or "gray",
            "view_mode": "3D volume" if state.tomo_volume_visible else (
                f"{state.tomo_stack_kind} viewer" if state.tomo_projection_view else "empty"),
        }

    async def _chat_reconstruct():
        await tomo_reconstruct()
        return state.tomo_recon_error or "Reconstruction finished."

    def _chat_run_pipeline():
        state.tomo_recon_error = tomo_run_pipeline() or ""
        return state.tomo_recon_error or "Pipeline ran (up to Reconstruct)."

    def _chat_reset_camera():
        renderer.ResetCamera()
        _view_update()

    def _chat_status():
        return {"error": state.tomo_recon_error} if state.tomo_recon_error else {"pipeline": _chat_summary()}

    assistant = ChatAssistant(
        state,
        actions={
            "run_pipeline": _chat_run_pipeline,
            "reconstruct": _chat_reconstruct,
            "clear_pipeline": lambda: ctrl.tomo_clear_pipeline(),
            "reset_camera": _chat_reset_camera,
            "capture_view": _chat_capture_view,
        },
        summary=_chat_summary,
        data=_chat_data,
        profile=TOMO_PROFILE,
        handlers=make_tomo_handlers(state, ctrl, _chat_status),
    )


    ######
    # UI #
    ######
    # File menu items call app-level handlers (open/save), every other op appends a
    # pipeline block via ctrl.tomo_add_op 
    with SinglePageWithDrawerLayout(server) as layout:
        layout.title.set_text(tomo_meta["header_title"])

        with layout.toolbar:
            v3.VSpacer()
            for menu_title, ops in tomo_ui.TOMO_MENUS:
                subgroups = tomo_ui.MENU_SUBGROUPS.get(menu_title)
                with v3.VMenu(open_on_hover=True, location="bottom end", viewport_margin=0):
                    with v3.Template(v_slot_activator="{ props }"):
                        v3.VBtn(
                            menu_title,
                            v_bind="props",
                            variant="text",
                            append_icon="mdi-chevron-down",
                            rounded="lg",
                        )
                    with v3.VList(density="compact"):
                        if subgroups:
                            for cat_label, cat_ops in subgroups:
                                with v3.VMenu(open_on_hover=True, open_on_click=False, location="start top", viewport_margin=0):
                                    with v3.Template(v_slot_activator="{ props }"):
                                        v3.VListItem(
                                            v_bind="props",
                                            title=cat_label,
                                            append_icon="mdi-chevron-left",
                                        )
                                    with v3.VList(density="compact"):
                                        for op in cat_ops:
                                            v3.VListItem(
                                                title=op["label"],
                                                click=_menu_click(op),
                                            )
                            continue
                        for op in ops:
                            v3.VListItem(
                                title=op["label"],
                                click=_menu_click(op),
                                **tomo_ui.viz_item_props(op),
                            )
            html.Button(
                "\U0001F4AC Ask Assistant",
                click="chat_open = !chat_open",
                title="Chat with the AI assistant",
                classes=("chat_open ? 'vx-assistant-btn vx-assistant-btn--open' : 'vx-assistant-btn'",),
                style="margin:0 12px 0 8px;",
            )

        with layout.drawer as drawer:
            drawer.width = 360
            # Float over the view (no scrim, no click-outside close) instead of pushing it aside.
            drawer.permanent = False
            drawer.temporary = True
            drawer.persistent = True
            drawer.scrim = False
            with html.Div(classes="d-flex flex-column fill-height", style="height:100%;"):
                # Pipeline
                with v3.VCard(
                    flat=True,
                    classes="d-flex flex-column",
                    style=("`flex: ${drawer_split} 1 0px; overflow:hidden;`",),
                ):
                    v3.VCardTitle("Pipeline", classes="text-subtitle-1 font-weight-medium py-2 mt-2")
                    with html.Div(style="overflow:auto; padding:0 12px 12px;"):
                        tomo_ui.build_pipeline_panel(ctx)
                # draggable divider for resizing sections
                html.Div(
                    v3.VIcon(icon="mdi-drag-horizontal", size=18, classes="mx-auto"),
                    classes="flex-shrink-0",
                    style="height:6px; cursor:row-resize; touch-action:none; "
                    "background-color:rgba(0,0,0,0.12);",
                    __events=["pointerdown", "pointermove", "pointerup"],
                    pointerdown="$event.target.setPointerCapture($event.pointerId)",
                    pointermove=(
                        "$event.buttons===1 && (drawer_split = Math.min(0.9, Math.max(0.1, "
                        "($event.clientY - $event.currentTarget.parentNode.getBoundingClientRect().top) "
                        "/ $event.currentTarget.parentNode.getBoundingClientRect().height)))"
                    ),
                )
                # Properties
                with v3.VCard(
                    flat=True,
                    classes="d-flex flex-column",
                    style=("`flex: ${1 - drawer_split} 1 0px; overflow:hidden;`",),
                ):
                    v3.VCardTitle("Properties", classes="text-subtitle-1 font-weight-medium py-2")
                    with html.Div(style="overflow:auto; padding:0 12px 12px;"):
                        tomo_ui.build_properties_panel(ctx)

        # main 3D view area; side panels and the frame bar float over it so
        # opening/closing/resizing them never resizes the view.
        with layout.content:
            with v3.VContainer(fluid=True, classes="pa-0 fill-height", style="position:relative;"):
                view = vtk_widgets.VtkRemoteView(
                    render_window,
                    ref="view",
                    interactive_ratio=0.5,
                    still_ratio=1,
                )
                ctrl.view_update = view.update
                ctrl.view_reset_camera = view.reset_camera
                build_chat_panel(assistant)
                with v3.VBtnToggle(
                    v_show="tomo_has_volume",
                    v_model=("tomo_volume_mode",),
                    mandatory=True,
                    density="compact",
                    variant="outlined",
                    divided=True,
                    color="primary",
                    rounded="lg",
                    classes="bg-surface",
                    style="position:absolute; top:12px; left:50%; transform:translateX(-50%); z-index:5;",
                ):
                    v3.VBtn("3D", value="3d", prepend_icon="mdi-cube-outline")
                    v3.VBtn("Z Slices", value="slices", prepend_icon="mdi-layers-outline")
                v3.VBtn(
                    v_show="(tomo_volume_visible || tomo_projection_view) && !tomo_volume_panel",
                    icon="mdi-tune-vertical",
                    color="primary",
                    title="Display settings",
                    click="tomo_volume_panel = true",
                    style="position:absolute; top:12px; right:12px; z-index:5;",
                )

                # Projection frame bar (like the scattering-frame viewer)
                with v3.VSheet(
                    # v_if, not v_show: the d-flex class's display:flex !important defeats v-show.
                    v_if="tomo_projection_view && tomo_projection_max > 0",
                    rounded="lg",
                    elevation=4,
                    classes="d-flex align-center ga-2 px-3 py-2",
                    style=(
                        "`position:absolute; bottom:12px; z-index:5; min-width:420px;"
                        " left:${main_drawer ? 372 : 12}px;"
                        " right:${tomo_volume_panel ? 340 : 12}px;`",
                    ),
                ):
                    v3.VBtn(
                        icon="mdi-skip-previous", size="small", variant="tonal",
                        title="Previous frame",
                        click=(ctrl.tomo_step_projection, "[-1]"),
                    )
                    v3.VBtn(
                        icon=("tomo_playing ? 'mdi-stop' : 'mdi-play'",), size="small", variant="tonal",
                        title="Play / Stop (10 fps, loops)",
                        click=ctrl.tomo_toggle_play,
                    )
                    v3.VBtn(
                        icon="mdi-skip-next", size="small", variant="tonal",
                        title="Next frame",
                        click=(ctrl.tomo_step_projection, "[1]"),
                    )
                    v3.VSlider(
                        v_model=("tomo_projection_index",),
                        min=0,
                        max=("tomo_projection_max",),
                        step=1,
                        density="compact",
                        hide_details=True,
                        color="primary",
                        classes="mx-2",
                    )
                    html.Span(
                        "{{ tomo_stack_kind === 'slice' ? 'z = ' : '' }}"
                        "{{ tomo_projection_index }} / {{ tomo_projection_max }}"
                        "{{ tomo_projection_angle ? '  (' + tomo_projection_angle + ')' : '' }}",
                        classes="text-body-2",
                        style="min-width:150px; text-align:right; font-variant-numeric:tabular-nums; white-space:pre;",
                    )

                # Display controls floating on the right of the view
                with v3.VCard(
                    v_if="(tomo_volume_visible || tomo_projection_view) && tomo_volume_panel",
                    rounded="lg",
                    elevation=6,
                    classes="d-flex flex-column",
                    style="position:absolute; top:8px; right:8px; bottom:8px; width:320px; z-index:6;",
                ):
                    with html.Div(classes="d-flex align-center px-3 pt-2"):
                        v3.VCardTitle(
                            "{{ tomo_volume_visible ? 'Volume Rendering' : "
                            "(tomo_stack_kind === 'slice' ? 'Slice Display' : 'Projection Display') }}",
                            classes="text-subtitle-1 font-weight-medium pa-0",
                        )
                        v3.VSpacer()
                        v3.VBtn(
                            icon="mdi-close",
                            size="small",
                            variant="text",
                            click="tomo_volume_panel = false",
                        )
                    with html.Div(style="overflow-y:auto; padding:4px 12px 12px;"):
                        tomo_ui.build_volume_controls(ctx)

        # file browser dialog
        with v3.VDialog(
            v_model=("browser_open",),
            max_width=700,
            scrollable=True,
        ):
            with v3.VCard(rounded="lg"):
                with html.Div(classes="d-flex align-center mt-2"):
                    v3.VIcon("mdi-folder-multiple", classes="ms-10 me-2", size=36)
                    with html.Div():
                        v3.VCardTitle("Upload a dataset", classes="mt-2")
                        v3.VCardSubtitle("Supported formats: TIFF, HDF5, and NPY", classes="mb-4")

                v3.VDivider()
    
                # Back button + current path 
                with v3.VCardText(classes="py-1 mx-1"):
                    with html.Div(classes="d-flex align-center"):
                        v3.VBtn(
                            "Back",
                            variant="text",
                            prepend_icon="mdi-arrow-left",
                            click=ctrl.browser_go_up,
                            rounded="lg",
                            classes="flex-shrink-0 mt-2",
                        )
                        # truncate the middle of the path if too long
                        with html.Div(
                            classes="d-flex justify-end text-grey ms-auto",
                            style="flex:0 1 50%; max-width:50%; min-width:0; overflow:hidden;",
                        ):
                            html.Span(
                                "{{ browser_path.slice(0, -12) }}",
                                style="overflow:hidden; text-overflow:ellipsis; "
                                "white-space:nowrap; min-width:0;",
                            )
                            html.Span(
                                "{{ browser_path.slice(-12) }}",
                                style="white-space:nowrap; flex-shrink:0;",
                            )

                # Scrollable file / directory list
                with v3.VCardText(classes="pt-0 mx-1", style="height: 400px; overflow-y: auto;"):
                    with v3.VList(
                        density="compact",
                        nav=True,
                    ):
                        with v3.VListItem(
                            v_for="(item, idx) in browser_items",
                            key="idx",
                            title=("item.title",),
                            value=("item.value",),
                            v_bind=("item.props",),
                            click=(ctrl.browser_navigate, "[item.value]"),
                            active=("browser_selected.includes(item.value)",),
                            color="primary",
                            rounded="lg",
                        ):
                            pass
    
                    # Empty state
                    html.Div(
                        "No folders or TIFF files here.",
                        v_show="browser_items.length === 0",
                        classes="text-caption text-center mt-4 text-grey",
                    )
    
                v3.VDivider()
    
                with v3.VCardActions():
                    v3.VSpacer() # push the buttons to the right
                    v3.VBtn(
                        "Cancel",
                        variant="text",
                        click=ctrl.browser_cancel,
                        rounded="lg",
                    )
                    v3.VBtn(
                        "Open",
                        color="primary",
                        variant="flat",
                        disabled=("browser_selected.length === 0",),
                        click=ctrl.browser_confirm,
                        rounded="lg",
                    )

        with v3.VDialog(
            v_model=("data_type_open",),
            max_width=320,
            persistent=True,
        ):
            with v3.VCard(rounded="lg"):
                v3.VCardTitle("Select data type", classes="text-center")
                with v3.VCardActions(classes="justify-center pb-4 ga-2"):
                    with v3.VBtn(
                        color="primary",
                        variant="tonal",
                        disabled=("data_type_loading !== ''",),
                        click="data_type_loading = 'Volume'; trigger('tomo_choose_data_type', ['Volume'])",
                        rounded="lg",
                    ):
                        v3.VProgressCircular(
                            v_if="data_type_loading === 'Volume'",
                            indeterminate=True,
                            size=20,
                            width=2,
                        )
                        html.Span("Volume", v_else=True)
                    with v3.VBtn(
                        color="primary",
                        variant="tonal",
                        disabled=("data_type_loading !== ''",),
                        click="data_type_loading = 'Projections'; trigger('tomo_choose_data_type', ['Projections'])",
                        rounded="lg",
                    ):
                        v3.VProgressCircular(
                            v_if="data_type_loading === 'Projections'",
                            indeterminate=True,
                            size=20,
                            width=2,
                        )
                        html.Span("Projections", v_else=True)

        # Manual Image Alignment dialog 
        with v3.VDialog(v_model=("align_man_dialog",), max_width=1000):
            with v3.VCard(rounded="lg"):
                v3.VCardTitle("Manual Image Alignment", classes="text-center")
                with html.Span():
                    with html.Div():
                        html.Div("Current Image", classes="ma-2")
                        v3.VTextField(
                            v_model=("cur_img",),
                            min=0,
                            type="number",
                            variant="outlined",
                            density="compact",
                            style="max-width: 100px; width: 100%;",
                            classes="ma-2",
                        )
                        html.Div("Reference Image", classes="ma-2")
                        with html.Span(classes="d-flex"):
                            v3.VTextField(
                                v_model=("ref_img",),
                                min=0,
                                type="number",
                                variant="outlined",
                                density="compact",
                                style="max-width: 100px; width: 100%;",
                                classes="mx-2",
                            )   
                            with v3.VBtnToggle(
                                variant="outlined",
                                density="compact",
                                divided=True,
                                color="info",
                                mandatory=True,
                            ):
                                v3.VBtn("Previous")
                                v3.VBtn("Next")
                                v3.VBtn("Static")
                with v3.VCardActions(classes="justify-end"):
                    v3.VBtn(
                        "Cancel", 
                        variant="text", 
                        click="align_man_dialog = false", 
                    )
                    v3.VBtn(
                        "Apply", 
                        variant="flat", 
                        click="align_man_dialog = false",
                        color="primary",
                    )

    return server

def run_server(port=META["server"]["port"], host=META["server"]["host"], open_browser=True):
    from voxel.app.launch import start_server

    start_server(create_tomo_server(), port=port, host=host, open_browser=open_browser)

def main(argv=None):
    # CLI
    srv = META["server"]
    parser = argparse.ArgumentParser(description=META["apps"]["tomo"]["cli_description"])
    parser.add_argument("--version", action="version", version=f"%(prog)s {META['app']['version']}")
    parser.add_argument("--port", type=int, default=srv["port"], help="Port to bind the Trame server (0 = auto)")
    parser.add_argument("--host", type=str, default=srv["host"], help=f"Host to run the server on (default: {srv['host']})")
    parser.add_argument("--no-browser", action="store_true")
    args = parser.parse_args(argv)
    run_server(port=args.port, host=args.host, open_browser=not args.no_browser)