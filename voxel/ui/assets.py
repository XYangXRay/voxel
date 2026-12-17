"""Static UI assets and constants for the browser control panel.

These are presentation-layer values with no behavior: the colormap names shown
in the dropdowns, the inline SVG glyphs for the layer visibility toggles, and
the default frame count used to seed the scan-range inputs. Keeping them here
lets the UI be restyled or extended without touching the pipeline or render
code.
"""

import base64
import functools
import io

from voxel.metadata import META

# Voxel logo: an isometric cube split into a 2x2x2 voxel grid, front voxel lit.
VOXEL_LOGO_SVG = (
    "<svg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 64 64'>"
    "<g stroke='#0f2a4d' stroke-width='2.5' stroke-linejoin='round'>"
    "<polygon points='32,5 57,19 32,33 7,19' fill='#8ec2ff'/>"
    "<polygon points='7,19 32,33 32,60 7,46' fill='#3a7bff'/>"
    "<polygon points='57,19 57,46 32,60 32,33' fill='#1e4f9e'/>"
    "</g>"
    "<g stroke='#ffffff' stroke-opacity='0.75' stroke-width='1.6' fill='none'>"
    "<path d='M19.5,12 L44.5,26 M44.5,12 L19.5,26'/>"
    "<path d='M19.5,26 L19.5,53 M7,32.5 L32,46.5'/>"
    "<path d='M44.5,26 L44.5,53 M32,46.5 L57,32.5'/>"
    "</g>"
    # lit voxel at the front-top corner
    "<g stroke='#7a4a00' stroke-width='1.2' stroke-linejoin='round'>"
    "<polygon points='32,19 44.5,26 32,33 19.5,26' fill='#ffd54a'/>"
    "<polygon points='19.5,26 32,33 32,46.5 19.5,39.5' fill='#f5a623'/>"
    "<polygon points='44.5,26 44.5,39.5 32,46.5 32,33' fill='#c77d0a'/>"
    "</g>"
    "</svg>"
)
VOXEL_FAVICON = "data:image/svg+xml;base64," + base64.b64encode(
    VOXEL_LOGO_SVG.encode()
).decode()

_LOGO_POLYS = [  # (points, fill, outline, width) in the 64x64 SVG frame
    ([(32, 5), (57, 19), (32, 33), (7, 19)], "#8ec2ff", "#0f2a4d", 2.5),
    ([(7, 19), (32, 33), (32, 60), (7, 46)], "#3a7bff", "#0f2a4d", 2.5),
    ([(57, 19), (57, 46), (32, 60), (32, 33)], "#1e4f9e", "#0f2a4d", 2.5),
]
_LOGO_GRID = [
    ((19.5, 12), (44.5, 26)), ((44.5, 12), (19.5, 26)),
    ((19.5, 26), (19.5, 53)), ((7, 32.5), (32, 46.5)),
    ((44.5, 26), (44.5, 53)), ((32, 46.5), (57, 32.5)),
]
_LOGO_LIT = [
    ([(32, 19), (44.5, 26), (32, 33), (19.5, 26)], "#ffd54a", "#7a4a00", 1.2),
    ([(19.5, 26), (32, 33), (32, 46.5), (19.5, 39.5)], "#f5a623", "#7a4a00", 1.2),
    ([(44.5, 26), (44.5, 39.5), (32, 46.5), (32, 33)], "#c77d0a", "#7a4a00", 1.2),
]


@functools.lru_cache(maxsize=None)
def voxel_logo_png(size: int = 64) -> bytes:
    """Rasterize the Voxel logo to PNG (browsers like Safari ignore SVG favicons)."""
    from PIL import Image, ImageDraw

    ss = 4  # supersample, then downscale for anti-aliasing
    k = size * ss / 64.0
    img = Image.new("RGBA", (size * ss, size * ss), (0, 0, 0, 0))
    draw = ImageDraw.Draw(img)

    def pts(points):
        return [(x * k, y * k) for x, y in points]

    for group in (_LOGO_POLYS, None, _LOGO_LIT):
        if group is None:
            for a, b in _LOGO_GRID:
                draw.line(pts([a, b]), fill=(255, 255, 255, 190), width=max(1, round(1.6 * k)))
            continue
        for points, fill, outline, width in group:
            draw.polygon(pts(points), fill=fill)
            p = pts(points)
            draw.line(p + [p[0]], fill=outline, width=max(1, round(width * k)), joint="curve")

    buf = io.BytesIO()
    img.resize((size, size), Image.LANCZOS).save(buf, format="PNG")
    return buf.getvalue()


def install_favicon(server, title: str = META["app"]["name"]) -> None:
    """Set the browser tab title and serve the Voxel logo in place of trame's."""
    server.state.trame__title = title
    # New URL so browsers don't reuse a cached trame logo.
    server.state.trame__favicon = "logo.png?v=voxel"

    @server.controller.add("on_server_bind")
    def _serve_logo(wslink_server):
        from aiohttp import web

        async def _logo(_request):
            return web.Response(
                body=voxel_logo_png(64),
                content_type="image/png",
                headers={"Cache-Control": "no-cache"},
            )

        # Routes added here take precedence over trame's static files.
        wslink_server.app.router.add_get("/logo.png", _logo)
        wslink_server.app.router.add_get("/favicon.ico", _logo)

# Colormap choices offered in the View-tab / layer-panel colormap dropdowns.
COLORMAP_NAMES = [
    "viridis",
    "plasma",
    "inferno",
    "magma",
    "cividis",
    "coolwarm",
    "gray",
]

# Default number of frames to pre-select when a TIFF directory is chosen. The
# scan-range inputs are seeded so the first DEFAULT_FRAME_COUNT frames load.
DEFAULT_FRAME_COUNT = 362
# CDI loads one summed ~18 MB Eiger image per master file; seed a smaller block.
CDI_DEFAULT_POINTS = 40

# Layer-panel eye toggle glyphs, rendered as inline SVG via Vue's v-html (see
# the layer panel). Using inline SVG instead of a CSS url() data URI avoids the
# percent-encoding pitfalls that left the icon invisible, and needs no icon font
# or Vuetify component. These are the Material Design Icons "eye" / "eye-off"
# paths on a 24x24 viewBox.
_EYE_ON_SVG = (
    "<svg viewBox='0 0 24 24' width='20' height='20' style='display:block;'>"
    "<path fill='#dcdce0' d='M12,9A3,3 0 0,0 9,12A3,3 0 0,0 12,15A3,3 0 0,0 "
    "15,12A3,3 0 0,0 12,9M12,17A5,5 0 0,1 7,12A5,5 0 0,1 12,7A5,5 0 0,1 17,12A5,5 "
    "0 0,1 12,17M12,4.5C7,4.5 2.73,7.61 1,12C2.73,16.39 7,19.5 12,19.5C17,19.5 "
    "21.27,16.39 23,12C21.27,7.61 17,4.5 12,4.5Z'/></svg>"
)
_EYE_OFF_SVG = (
    "<svg viewBox='0 0 24 24' width='20' height='20' style='display:block;'>"
    "<path fill='#808088' d='M11.83,9L15,12.16C15,12.11 15,12.05 15,12A3,3 0 0,0 "
    "12,9C11.94,9 11.89,9 11.83,9M7.53,9.8L9.08,11.35C9.03,11.56 9,11.77 9,12A3,3 "
    "0 0,0 12,15C12.22,15 12.44,14.97 12.65,14.92L14.2,16.47C13.53,16.8 12.79,17 "
    "12,17A5,5 0 0,1 7,12C7,11.21 7.2,10.47 7.53,9.8M2,4.27L4.28,6.55L4.73,7C3.08,"
    "8.3 1.78,10 1,12C2.73,16.39 7,19.5 12,19.5C13.55,19.5 15.03,19.2 "
    "16.38,18.66L16.81,19.09L19.73,22L21,20.73L3.27,3M12,7A5,5 0 0,1 17,12C17,12.64 "
    "16.87,13.26 16.64,13.82L19.57,16.75C21.07,15.5 22.27,13.86 23,12C21.27,7.61 "
    "17,4.5 12,4.5C10.6,4.5 9.26,4.75 8,5.2L10.17,7.35C10.74,7.13 11.35,7 12,7Z'/>"
    "</svg>"
)
