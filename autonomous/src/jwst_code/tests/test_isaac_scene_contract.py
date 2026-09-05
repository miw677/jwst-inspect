import importlib.util
from collections import deque
import math
from pathlib import Path

from autonomous.mission.definitions import FreeFlyerConfig
from autonomous.run_autonomous import (
    DEFAULT_SCENE_USD,
    OBSERVATION_SOURCES,
    build_parser,
)
from autonomous.simulator.isaac_scene_loader import LoadedScene
from autonomous.simulator.isaac_visualization import IsaacFlightVisualization
from autonomous.simulator.isaac_visualization import CAMERA_ALIGNED_COLOR
from autonomous.simulator.isaac_visualization import (
    OVERVIEW_CAMERA_DISTANCE_SCALE,
    overview_camera_view,
)
from interface_group1.group1_adapter import DEFAULT_GROUP1_SCENE_USD


ROOT = Path(__file__).resolve().parents[1]


class _FakeUsdAttribute:
    def __init__(self):
        self.value = None

    def Set(self, value):
        self.value = value


def test_only_truth_observation_is_runnable_today():
    assert OBSERVATION_SOURCES == ("truth",)


def test_one_static_scene_contains_physx_inspector_contract():
    scene_files = sorted((ROOT / "scenes").glob("*.usd*"))
    assert scene_files == [DEFAULT_SCENE_USD]

    assert DEFAULT_SCENE_USD.suffix == ".usd"
    assert DEFAULT_SCENE_USD.read_bytes()[:8] == b"PXR-USDC"

    if importlib.util.find_spec("pxr") is None:
        return

    from pxr import Usd, UsdPhysics

    stage = Usd.Stage.Open(str(DEFAULT_SCENE_USD))
    assert stage is not None
    assert str(stage.GetDefaultPrim().GetPath()) == "/Scene"
    inspector = stage.GetPrimAtPath("/Scene/Inspector")
    assert inspector.HasAPI(UsdPhysics.RigidBodyAPI)
    assert inspector.HasAPI(UsdPhysics.MassAPI)
    target_core = stage.GetPrimAtPath("/Scene/Target/Core")
    assert target_core.HasAPI(UsdPhysics.CollisionAPI)
    assert not stage.GetPrimAtPath(
        "/Scene/FlightGuides/KeepOutRing"
    ).IsValid()
    assert not stage.GetPrimAtPath(
        "/Scene/FlightGuides/StandoffRing"
    ).IsValid()
    for name in ("KeepOutSphere", "StandoffSphere"):
        guide = stage.GetPrimAtPath(f"/Scene/FlightGuides/{name}")
        assert guide.IsValid()
        assert guide.GetTypeName() == "BasisCurves"
        assert list(guide.GetAttribute("curveVertexCounts").Get()) == [64, 64, 64]
    assert all(
        attribute.GetNumTimeSamples() == 0
        for prim in stage.TraverseAll()
        for attribute in prim.GetAttributes()
    )


def test_runtime_trail_keeps_a_valid_two_vertex_curve_after_reset():
    visualization = object.__new__(IsaacFlightVisualization)
    visualization._trail_points = deque([(1.0, 2.0, 3.0)])
    visualization._trail_counts = _FakeUsdAttribute()
    visualization._trail_positions = _FakeUsdAttribute()

    visualization._write_trail()

    assert visualization._trail_counts.value == [2]
    assert visualization._trail_positions.value == [
        (1.0, 2.0, 3.0),
        (1.0, 2.0, 3.0),
    ]


def test_runtime_camera_ray_uses_world_geometry_from_either_scene():
    visualization = object.__new__(IsaacFlightVisualization)
    visualization._trail_points = deque(maxlen=10)
    visualization._trail_min_spacing_m = 0.05
    visualization._trail_counts = _FakeUsdAttribute()
    visualization._trail_positions = _FakeUsdAttribute()
    visualization._ray_positions = _FakeUsdAttribute()
    visualization._ray_color = _FakeUsdAttribute()

    visualization.update(
        position_world_m=(10.0, 0.0, 0.0),
        camera_boresight_world=(-1.0, 0.0, 0.0),
        visual_target_world_m=(0.0, 0.0, 0.0),
        camera_aligned=True,
    )

    assert visualization._ray_positions.value == [
        (10.0, 0.0, 0.0),
        (0.0, 0.0, 0.0),
    ]
    assert visualization._ray_color.value == [CAMERA_ALIGNED_COLOR]


def test_primary_runner_exposes_simple_target_selection():
    args = build_parser().parse_args(
        [
            "--scene-usd",
            str(DEFAULT_SCENE_USD),
            "--target-usd",
            "group1.usd",
        ]
    )
    assert Path(args.scene_usd) == DEFAULT_SCENE_USD
    assert args.target_usd == "group1.usd"
    assert args.controller == "scripted"
    assert args.observation_source == "truth"
    assert args.display_speed == 1

    environment_source = (
        ROOT / "autonomous" / "simulator" / "isaac_environment.py"
    ).read_text(encoding="utf-8")
    assert "RigidObjectCfg" in environment_source
    assert "spawn=None" in environment_source
    assert "set_forces_and_torques_index" in environment_source
    assert "IsaacFlightVisualization" in environment_source
    assert "_update_visualization" in environment_source
    assert "UsdGeom.BasisCurves" not in environment_source
    assert "camera_pointing_error_deg" in environment_source
    assert "angular_velocity_violation" in environment_source
    assert "def get_navigation_goal" in environment_source
    assert "def get_inspection_enabled" in environment_source
    assert "def get_camera_pointing_direction" in environment_source
    assert "select_next_view(" in environment_source
    assert "quaternion_xyzw = self._inspector.data.root_quat_w.torch" in (
        environment_source
    )
    assert "quaternion_wxyz" not in environment_source
    assert "(0.0, 0.0, 0.0, 1.0), device=self.device" in environment_source

    runner_source = (
        ROOT / "autonomous" / "run_autonomous.py"
    ).read_text(encoding="utf-8")
    assert "environment.get_navigation_goal()" in runner_source
    assert "environment.get_inspection_enabled()" in runner_source
    assert "environment.get_camera_pointing_direction()" in runner_source
    assert "VIEWPORT READY camera=" in runner_source
    assert "capture_viewport_to_file" in runner_source

    loader_source = (
        ROOT / "autonomous" / "simulator" / "isaac_scene_loader.py"
    ).read_text(encoding="utf-8")
    assert 'Sdf.Path("/Scene")' in loader_source
    assert "scene_spawn.func(MOUNT_PRIM" not in loader_source
    assert 'MOUNT_PRIM = "/World/envs/env_0"' in loader_source
    assert "UsdGeom.Xform.Define(stage, MOUNT_PRIM).GetPrim()" in loader_source

    visualization_source = (
        ROOT / "autonomous" / "simulator" / "isaac_visualization.py"
    ).read_text(encoding="utf-8")
    assert (
        'VISUALIZATION_SCOPE = "/World/FlightVisuals"'
        in visualization_source
    )
    assert "InspectorTrail" in visualization_source
    assert "CameraRay" in visualization_source
    assert "class IsaacFlightVisualization" in visualization_source

    group1_source = (
        ROOT / "interface_group1" / "group1_adapter.py"
    ).read_text(encoding="utf-8")
    assert "_define_ring" not in group1_source
    assert "KeepOutRing" not in group1_source
    assert "StandoffRing" not in group1_source


def test_display_speed_changes_only_render_stride():
    args = build_parser().parse_args(["--display-speed", "4"])
    assert args.display_speed == 4

    runner_source = (
        ROOT / "autonomous" / "run_autonomous.py"
    ).read_text(encoding="utf-8")
    assert (
        "cfg.sim.render_interval = cfg.decimation * args.display_speed"
        in runner_source
    )
    assert "cfg.sim.dt =" not in runner_source


def test_primary_runner_exposes_group1_full_scene_selection():
    args = build_parser().parse_args(
        [
            "--scene-source",
            "group1",
            "--group1-scene-usd",
            str(DEFAULT_GROUP1_SCENE_USD),
        ]
    )

    assert args.scene_source == "group1"
    assert Path(args.group1_scene_usd) == DEFAULT_GROUP1_SCENE_USD

    loader_source = (
        ROOT / "autonomous" / "simulator" / "isaac_scene_loader.py"
    ).read_text(encoding="utf-8")
    environment_source = (
        ROOT / "autonomous" / "simulator" / "isaac_environment.py"
    ).read_text(encoding="utf-8")
    assert "mount_group1_scene" in loader_source
    assert "mission_config_from_group1" in loader_source
    assert "load_scene(" in environment_source
    assert "mount_group1_scene" not in environment_source


def test_loaded_scene_exposes_one_common_provenance_contract():
    loaded = LoadedScene(
        scene_source="simple",
        source_usd=str(DEFAULT_SCENE_USD),
        mission=FreeFlyerConfig(),
        mission_origin_m=(0.0, 0.0, 0.0),
        visual_target_center_m=(0.0, 0.0, 0.0),
    )

    metadata = loaded.as_metadata()
    assert metadata["scene_source"] == "simple"
    assert metadata["inspection_camera_prim"].endswith(
        "/Inspector/InspectionCamera"
    )
    assert metadata["mission_origin_m"] == [0.0, 0.0, 0.0]
    assert metadata["visual_target_center_m"] == [0.0, 0.0, 0.0]


def test_overview_camera_frames_the_complete_outer_sphere():
    center = (8.0, -3.0, 2.0)
    outer_range_m = 50.0

    eye, target = overview_camera_view(center, outer_range_m)

    assert target == center
    assert math.isclose(
        math.dist(eye, target),
        OVERVIEW_CAMERA_DISTANCE_SCALE * outer_range_m,
    )
    assert eye[0] > target[0]
    assert eye[1] > target[1]
    assert eye[2] > target[2]


def test_launchers_keep_scene_observation_and_controller_independent():
    launcher_paths = (
        ROOT / "sbatch" / "run_batch.sbatch",
        ROOT / "sbatch" / "run_webrtc.sh",
    )

    for launcher_path in launcher_paths:
        launcher = launcher_path.read_text(encoding="utf-8")
        assert 'SCENE_SOURCE="${SCENE_SOURCE:-simple}"' in launcher
        assert (
            'OBSERVATION_SOURCE="${OBSERVATION_SOURCE:-truth}"'
            in launcher
        )
        assert 'CONTROLLER="${CONTROLLER:-scripted}"' in launcher
        assert '--scene-source "${SCENE_SOURCE}"' in launcher
        assert '--observation-source "${OBSERVATION_SOURCE}"' in launcher
        assert '--controller "${CONTROLLER}"' in launcher
        assert "group2_rt|group2_pt" in launcher
        assert "not runnable" in launcher
        assert 'if [[ ! -r "${SCENE_USD}" ]]' in launcher
        assert 'if [[ "${SCENE_SOURCE}" == "group1" && ! -r ' in launcher

    batch_launcher = launcher_paths[0].read_text(encoding="utf-8")
    webrtc_launcher = launcher_paths[1].read_text(encoding="utf-8")
    assert "#SBATCH --partition=batch" in batch_launcher
    assert "--headless" not in batch_launcher
    assert 'STREAM_PARTITION="${STREAM_PARTITION:-interactive}"' in (
        webrtc_launcher
    )
    assert 'GPU_SHARDS="${GPU_SHARDS:-}"' in webrtc_launcher
    assert 'if [[ "${SCENE_SOURCE}" == "group1" ]]' in webrtc_launcher
    assert "GPU_SHARDS=8" in webrtc_launcher
    assert "GPU_SHARDS=2" in webrtc_launcher
    assert 'DISPLAY_SPEED="${DISPLAY_SPEED:-4}"' in webrtc_launcher
    assert '--display-speed "${DISPLAY_SPEED}"' in webrtc_launcher
    assert (
        "\n            --livestream 2"
        "\n            --viz kit"
        '\n            --kit_args "${kit_args}"'
    ) in webrtc_launcher
    assert "\n            --enable_cameras" not in webrtc_launcher
    assert "primaryStream/allowDynamicResize=true" in webrtc_launcher
    assert 'KIT_PORTABLE_ROOT="${KIT_PORTABLE_ROOT:-' in webrtc_launcher
    assert 'mkdir -p "${KIT_PORTABLE_ROOT}"' in webrtc_launcher
    assert "--portable-root ${KIT_PORTABLE_ROOT}" in webrtc_launcher
    assert 'Do not click Connect until "VIEWPORT READY"' in webrtc_launcher
    assert 'VALIDATION_FRAME="${VALIDATION_FRAME:-}"' in webrtc_launcher
    assert '--capture-frame "${VALIDATION_FRAME}"' in webrtc_launcher
    assert '[[ -n "${VALIDATION_FRAME}" && ! -s ' in webrtc_launcher
