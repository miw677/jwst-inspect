"""Apply the size-ordered build-up and turntable to the JWST stage open in Isaac Sim, then play it; run from Window > Script Editor."""

import os  # knobs from the environment
import sys  # import path for the shared authoring module
import time  # elapsed reporting
from pathlib import Path  # module location

import omni.timeline  # playback range and play
import omni.usd  # the open stage
from pxr import Sdf, Usd  # layers and edit context


def script_dir() -> str:
    """The tools directory holding the shared authoring module: DEMO_SCRIPT_DIR, this file's own directory, or DT_PACKAGE_ROOT/tools."""
    if os.environ.get("DEMO_SCRIPT_DIR"):
        return os.environ["DEMO_SCRIPT_DIR"]
    if "__file__" in globals():
        return str(Path(__file__).resolve().parent)
    if os.environ.get("DT_PACKAGE_ROOT"):
        return str(Path(os.environ["DT_PACKAGE_ROOT"]) / "tools")
    raise RuntimeError("pasted into the Script Editor without DEMO_SCRIPT_DIR or DT_PACKAGE_ROOT: set one to your clone's digital_twin package, or open and run this file")


SCRIPT_DIR = script_dir()
LAYER_TAG = os.environ.get("DEMO_LAYER_TAG", "jwst_build_up_rotation")
if SCRIPT_DIR not in sys.path:
    sys.path.insert(0, SCRIPT_DIR)
import jwst_build_up_rotation as demo  # noqa: E402  shared authoring, the same code the standalone script runs

started = time.perf_counter()
stage = omni.usd.get_context().get_stage()
if stage is None or not stage.GetPrimAtPath(demo.CRAFT_ROOT).IsValid():
    raise RuntimeError(f"open the JWST stage first: no {demo.CRAFT_ROOT} on the current stage")
end_frame, build_frames = demo.frames()

# the animation lives in an anonymous layer under the session layer, so nothing is saved into the scene files and a rerun replaces it
session = stage.GetSessionLayer()
for path in [p for p in session.subLayerPaths if LAYER_TAG in p]:
    session.subLayerPaths.remove(path)
    print(f"[DEMO kit] removed previous layer {path}", flush=True)
layer = Sdf.Layer.CreateAnonymous(LAYER_TAG)
session.subLayerPaths.insert(0, layer.identifier)
with Usd.EditContext(stage, layer):
    demo.author(stage, end_frame=end_frame, build_frames=build_frames, started=started)

timeline = omni.timeline.get_timeline_interface()
timeline.set_time_codes_per_second(demo.FPS)
timeline.set_start_time(0.0)
timeline.set_end_time(end_frame / demo.FPS)
timeline.set_current_time(0.0)
timeline.play()
print(f"[DEMO kit done] layer={layer.identifier} frames=0..{end_frame} fps={demo.FPS} camera=/DemoCamera playing=True elapsed_s={time.perf_counter() - started:.1f}", flush=True)
