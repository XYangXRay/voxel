"""Shared control-panel style helpers for the left accordion.

These are UI conventions shared by every feature that plugs tabs into the
left control panel (RSM today, tomography later). Keeping them here lets each
feature's ``ui`` module import the exact same accordion look without depending
on ``voxel/app/server.py``.
"""


def bar_style(key):
    """Reactive accordion-bar style binding for the tab named ``key``.

    Returns a trame style *binding* tuple (a Vue template literal) so the bar
    highlights live as ``open_tab`` changes.
    """
    return (
        "`display:flex; align-items:center; justify-content:space-between; "
        "cursor:pointer; padding:11px 14px; margin-bottom:6px; "
        f"background:${{open_tab === '{key}' ? '#eaf1ff' : '#f6f7f9'}}; "
        f"border:1px solid ${{open_tab === '{key}' ? '#b9cff5' : '#e3e6ec'}}; "
        f"color:${{open_tab === '{key}' ? '#1e4f9e' : '#2b3340'}}; "
        "border-radius:8px; font-weight:600; font-size:0.92rem; letter-spacing:0.01em; "
        "user-select:none; transition:background-color 0.15s, border-color 0.15s;`",
    )


# The panel only renders while its tab is open, so its outline is always the
# light-blue selected colour.
PANEL = (
    "border:1px solid #dbe6fa; border-top:none; border-radius:0 0 8px 8px; "
    "padding:12px 14px 16px; margin:-8px 0 10px 0; background:#fbfcfe;"
)
LBL = "display:block; margin-top:10px; font-size:0.8rem; font-weight:500; color:#5b6475;"
INP = "width:100%; margin-top:4px;"
BTN = "flex:1; padding:9px 8px; cursor:pointer;"
