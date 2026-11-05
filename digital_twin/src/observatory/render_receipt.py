"""What the renderer actually ran with in a session: the render mode, the anti-aliasing operator and its DLSS state, frame generation, scaling and vsync, read from the live settings after the first frame so a claim about DLSS rests on this receipt and nothing else.

The operator and mode names are the ones omni.rtx.settings.core 0.7.1 offers in Isaac Sim 6.1.0 (widgets/rt_widgets.py): aa/op 3 is DLSS Super Resolution and 4 is DLAA; dlss/execMode 0 Performance, 1 Balanced, 2 Quality, 3 Auto. Any other value is recorded as its raw number.
"""

SETTINGS = (
    "/rtx/rendermode",
    "/rtx/post/aa/op",
    "/rtx/post/dlss/execMode",
    "/rtx-transient/post/dlss/supported",
    "/rtx-transient/dlssg/enabled",
    "/rtx-transient/internal/dlssg/rt/interpolatedFrameCount",
    "/rtx-transient/internal/dlssg/rtpt/interpolatedFrameCount",
    "/rtx/post/scaling/enabled",
    "/rtx/post/scaling/factor",
    "/app/vsync",
    "/app/asyncRendering",
    "/rtx/post/motionblur/enabled",
)
OPERATORS = {3: "DLSS Super Resolution", 4: "DLAA"}
EXEC_MODES = {0: "Performance", 1: "Balanced", 2: "Quality", 3: "Auto"}


def render_state(settings):
    """The live renderer settings and the names they carry."""
    raw = {key: settings.get(key) for key in SETTINGS}
    op = raw["/rtx/post/aa/op"]
    dlss = op == 3
    return {
        "settings": raw,
        "rendermode": raw["/rtx/rendermode"],
        "antialiasing": OPERATORS.get(op, op),
        "dlss_super_resolution": dlss,
        "dlss_mode": EXEC_MODES.get(raw["/rtx/post/dlss/execMode"], raw["/rtx/post/dlss/execMode"]) if dlss else None,
        "dlss_frame_generation": bool(raw["/rtx-transient/dlssg/enabled"]),
    }


def heartbeat_columns(settings):
    """The renderer fields one heartbeat row carries, so a mode change mid-session shows in the row where it happened."""
    state = render_state(settings)
    return {"rendermode": state["rendermode"], "aa_op": state["settings"]["/rtx/post/aa/op"], "dlss_mode": state["dlss_mode"], "dlss_frame_generation": state["dlss_frame_generation"]}
