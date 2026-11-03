"""Tests corresponding to interface/group1/test_group1_adapter.py."""

from autonomous.environment.definitions import FreeFlyerConfig
from autonomous.environment.definitions import build_observation
from interface.group1.group1_adapter import Group1SceneSpec
from interface.group1.group1_adapter import mission_config_from_group1
import numpy as np
import pytest

from collections import Counter
from types import SimpleNamespace
from interface.group1 import group1_adapter as adapter


def _published_scene() -> Group1SceneSpec:
    """Supply the recorded v1.1 zone contract without reading workstation assets."""
    return Group1SceneSpec(
        source_usd="/data/shared/assets/jwst_inspect_scene_v1.usd",
        mounted_world_prim="/World/envs/env_0",
        mission_origin_m=(0.0, 0.0, 0.0),
        keepout_m=19.690356658139162,
        standoff_m=27.39527882871536,
        outer_range_m=41.092918243073036,
        mirror_survey_m=23.114766511728583,
        sunshield_survey_m=23.114766511728583,
    )

def test_group1_distances_update_mission_without_stealing_policy_rules():
    """Apply published scene distances while preserving valid core-owned policy settings."""
    base = FreeFlyerConfig()
    scene = _published_scene()
    configured = mission_config_from_group1(base, scene)

    assert configured.keepout_m == pytest.approx(19.690356658139162)
    assert configured.standoff_m == pytest.approx(27.39527882871536)
    assert configured.max_range_m == pytest.approx(41.092918243073036)
    assert configured.corridor_half_angle_deg == base.corridor_half_angle_deg
    assert configured.velocity_limit_mps == base.velocity_limit_mps
    assert configured.thruster_model is None
    assert configured.abort_clearance_m == base.abort_clearance_m
    assert configured.approach_start_min_m == base.approach_start_min_m
    assert configured.approach_start_max_m == base.approach_start_max_m
    assert scene.visual_target_center_m != scene.mission_origin_m

def test_scripted_controller_uses_group1_standoff_and_normalization():
    """Use actual Scripted math to approach the scene-derived standoff with bounded actions."""
    torch = pytest.importorskip("torch")
    from autonomous.controllers.scripted_controller import ScriptedFlightController

    cfg = mission_config_from_group1(FreeFlyerConfig(), _published_scene())
    position = np.asarray(((cfg.standoff_m + 5.0, 0.0, 0.0),))
    observation = build_observation(
        position_m=position,
        quaternion_xyzw=np.asarray(((0.0, 0.0, 0.0, 1.0),)),
        linear_velocity_mps=np.zeros((1, 3)),
        angular_velocity_radps=np.zeros((1, 3)),
        coverage_fraction=np.zeros(1),
        abort_requested=np.zeros(1, dtype=bool),
        cfg=cfg,
    )

    action = ScriptedFlightController(cfg).act(torch.as_tensor(observation))

    assert action.shape == (1, 6)
    assert action[0, 0] < 0.0
    assert torch.max(torch.abs(action)) <= 1.0

def test_group1_scene_rejects_invalid_zone_order():
    """Reject a scene whose keep-out sphere extends past its standoff sphere."""
    with pytest.raises(ValueError, match="keepout < standoff < outer range"):
        Group1SceneSpec(
            source_usd="bad.usd",
            mounted_world_prim="/World",
            mission_origin_m=(0.0, 0.0, 0.0),
            keepout_m=30.0,
            standoff_m=20.0,
            outer_range_m=40.0,
            mirror_survey_m=35.0,
            sunshield_survey_m=35.0,
        )


@pytest.fixture
def usd_scene(monkeypatch):
    """Model the used USD calls with a rotated/translated mount; this does not load native USD or assets."""
    counts = Counter()
    # This fixture isolates authored-zone transforms; native USD tests cover target render bounds separately.
    monkeypatch.setattr(adapter, "_target_visual_center", lambda stage, mount: (-4.460, 0., 5.229))
    events = []
    mount_path = "/Test/MountedWorld"
    origin = np.array([2.0, -3.0, 4.0])
    mount_matrix = np.array([[0., -1., 0., 50.], [1., 0., 0., -20.],
                             [0., 0., 1., 10.], [0., 0., 0., 1.]])

    class Matrix:
        """Implement affine point transforms independently with NumPy."""
        def __init__(self, values):
            """Keep a numeric homogeneous transform."""
            self.values = values

        def GetInverse(self):
            """Count shared inversion work and return the mathematical inverse."""
            counts["inverse"] += 1
            return Matrix(np.linalg.inv(self.values))

        def Transform(self, point):
            """Apply the affine transform to a three-component point."""
            return (self.values @ np.append(point, 1.0))[:3]

        def ExtractTranslation(self):
            """Return the world-space location of this transform's origin."""
            return self.values[:3, 3]

    class Prim:
        """Hold authored sphere data, transforms and recorded scene mutations."""
        def __init__(self, path, kind, matrix, radius=None):
            """Create a valid test prim and its radius provenance."""
            self.path, self.kind, self.matrix = path, kind, matrix
            self.radius, self.derived, self.active = radius, radius, True

        def IsValid(self):
            """Represent a prim that is present in the test stage."""
            return True

        def IsA(self, schema):
            """Recognize the sphere and camera schemas used by the adapter."""
            return (schema is Sphere and self.kind == "Sphere") or (schema == "Camera" and self.kind == "Camera")

        def HasAPI(self, schema):
            """Expose the Inspector rigid-body contract."""
            return schema == "RigidBodyAPI" and self.path.endswith("/Inspector")

        def GetTypeName(self):
            """Expose the authored type for diagnostic errors."""
            return self.kind

        def GetAttribute(self, name):
            """Expose the derived-radius provenance attribute."""
            assert name == "zone:derivedRadiusMeters"
            return SimpleNamespace(Get=lambda: self.derived)

        def ComputeLocalToWorldTransform(self, time_code):
            """Count per-prim transform reads at the shared default USD time."""
            assert time_code == "default"
            counts[self.path] += 1
            return Matrix(self.matrix)

        def GetReferences(self):
            """Expose reference authoring on this prim."""
            return self

        def AddReference(self, reference):
            """Record an asset reference without loading the file."""
            events.append(("reference", self.path, reference))

        def SetCustomDataByKey(self, key, value):
            """Record source provenance metadata."""
            events.append(("metadata", self.path, key, value))

        def SetActive(self, active):
            """Record activation changes so unrelated geometry/lights can be checked."""
            self.active = active
            events.append(("active", self.path, active))

    class Sphere:
        """Read the authored radius from a test sphere."""
        def __init__(self, prim):
            """Wrap the prim without modifying it."""
            self.prim = prim

        def GetRadiusAttr(self):
            """Return the authored radius attribute."""
            return SimpleNamespace(Get=lambda: self.prim.radius)

    prims = {mount_path: Prim(mount_path, "Xform", mount_matrix)}
    zone_radii = {"ApproachCorridor": 45., "KeepOutShell": 20., "StandoffShell": 30.,
                  "MirrorSurvey": 25., "SunshieldSurvey": 26.}
    zone_local = np.eye(4)
    zone_local[:3, 3] = origin
    for name, radius in zone_radii.items():
        path = f"{mount_path}/Zones/{name}"
        prims[path] = Prim(path, "Sphere", mount_matrix @ zone_local, radius)
    for name, kind in [("PhysicsScene", "PhysicsScene"), ("TargetMesh", "Mesh"), ("Light", "DomeLight")]:
        path = f"{mount_path}/{name}"
        prims[path] = Prim(path, kind, np.eye(4))
    for name, kind in [("Inspector", "Xform"), ("Inspector/InspectionCamera", "Camera"), ("OverviewCamera", "Camera")]:
        path = f"{mount_path}/{name}"
        prims[path] = Prim(path, kind, np.eye(4))

    def define_prim(path, kind):
        """Record prim definitions and reuse an existing mount when appropriate."""
        events.append(("define", path, kind))
        if path not in prims:
            prims[path] = Prim(path, kind, np.eye(4))
        return prims[path]

    stage = SimpleNamespace(GetPrimAtPath=prims.get, DefinePrim=define_prim)
    monkeypatch.setitem(__import__("sys").modules, "pxr", SimpleNamespace(
        Usd=SimpleNamespace(TimeCode=SimpleNamespace(Default=lambda: "default")),
        UsdGeom=SimpleNamespace(Sphere=Sphere, Camera="Camera", Xformable=lambda prim: prim,
                               GetStageMetersPerUnit=lambda stage: 1.0, GetStageUpAxis=lambda stage: "Z"),
        UsdPhysics=SimpleNamespace(RigidBodyAPI="RigidBodyAPI"),
        Sdf=SimpleNamespace(Layer=SimpleNamespace(FindOrOpen=lambda path: SimpleNamespace(
            pseudoRoot=SimpleNamespace(GetInfo=lambda name: {"metersPerUnit": 1.0, "upAxis": "Z"}[name])))),
    ))
    return SimpleNamespace(stage=stage, prims=prims, counts=counts, events=events,
                           mount_path=mount_path, origin=origin, zone_radii=zone_radii)


def test_zone_reader_preserves_local_geometry_with_one_shared_transform(usd_scene):
    """A translated/rotated mount must not change authored radii or the task's local safety origin."""
    scene = adapter.read_group1_scene_spec(usd_scene.stage, source_usd="published.usd", mount_prim=usd_scene.mount_path)
    np.testing.assert_allclose(scene.mission_origin_m, usd_scene.origin, rtol=0, atol=1e-12)
    assert (scene.keepout_m, scene.standoff_m, scene.outer_range_m) == (20., 30., 45.)
    assert (scene.mirror_survey_m, scene.sunshield_survey_m) == (25., 26.)
    assert scene.visual_target_center_m == (-4.460, 0.000, 5.229)
    assert scene.visual_target_center_m != scene.mission_origin_m
    assert usd_scene.counts[usd_scene.mount_path] == usd_scene.counts["inverse"] == 1
    assert all(usd_scene.counts[f"{usd_scene.mount_path}/Zones/{name}"] == 1 for name in usd_scene.zone_radii)
    assert usd_scene.events == []
    assert scene.as_metadata()["source_usd"] == "published.usd"


@pytest.mark.parametrize("problem, message", [
    ("missing", "found nothing"), ("type", "found Cube"), ("provenance", "lacks derived radius provenance"),
    ("radius", "disagrees with"), ("center", "do not share one mission origin"),
    ("order", "keepout < standoff < outer range"), ("survey", "mirror survey radius"),
])
def test_zone_reader_retains_authored_contract_errors(usd_scene, problem, message):
    """Keep missing/type/provenance, common-center and radius-order failures explicit."""
    path = f"{usd_scene.mount_path}/Zones/MirrorSurvey"
    prim = usd_scene.prims[path]
    if problem == "missing":
        del usd_scene.prims[path]
    elif problem == "type":
        prim.kind = "Cube"
    elif problem == "provenance":
        prim.derived = None
    elif problem == "radius":
        prim.derived += 1.0
    elif problem == "center":
        prim.matrix[0, 3] += 1.0
    elif problem == "order":
        keepout = usd_scene.prims[f"{usd_scene.mount_path}/Zones/KeepOutShell"]
        keepout.radius = keepout.derived = 40.0
    else:
        prim.radius = prim.derived = 10.0
    with pytest.raises(ValueError, match=message):
        adapter.read_group1_scene_spec(usd_scene.stage, source_usd="published.usd", mount_prim=usd_scene.mount_path)


@pytest.mark.parametrize("has_physics_scene", [False, True])
def test_mount_references_complete_asset_and_only_deactivates_nested_solver(tmp_path, usd_scene, has_physics_scene):
    """Keep reference targets, metadata and mutation order without replacing materials, lights or collision meshes."""
    source = tmp_path / "solar_scene.usda"
    source.touch()
    root = usd_scene.mount_path
    if not has_physics_scene:
        del usd_scene.prims[f"{root}/PhysicsScene"]
    scene = adapter.mount_group1_scene(usd_scene.stage, source_usd_path=source, mount_prim=root)
    assert usd_scene.events == [
        ("define", root, "Xform"), ("reference", root, str(source.resolve())),
        ("metadata", root, "group1_source_usd", str(source.resolve())),
    ] + ([("active", f"{root}/PhysicsScene", False)] if has_physics_scene else [])
    assert usd_scene.prims[f"{root}/TargetMesh"].active and usd_scene.prims[f"{root}/Light"].active
    assert scene.source_usd == str(source.resolve())
    assert scene.mounted_world_prim == root


def test_missing_input_file_does_not_mutate_stage(tmp_path, usd_scene):
    """Validate the independent scene file before authoring any prim, reference or activation."""
    with pytest.raises(FileNotFoundError, match="not found"):
        adapter.mount_group1_scene(usd_scene.stage, source_usd_path=tmp_path / "missing.usda",
                                   mount_prim=usd_scene.mount_path)
    assert usd_scene.events == []


@pytest.mark.parametrize("missing", ["Inspector", "Inspector/InspectionCamera", "OverviewCamera"])
def test_composition_requires_its_own_inspector_and_cameras(tmp_path, usd_scene, missing):
    """Reject a raw Group 1 world instead of silently pulling objects out of Simple."""
    source = tmp_path / "solar_scene.usda"
    source.touch()
    del usd_scene.prims[f"{usd_scene.mount_path}/{missing}"]
    with pytest.raises(ValueError, match="composition"):
        adapter.mount_group1_scene(usd_scene.stage, source_usd_path=source, mount_prim=usd_scene.mount_path)


@pytest.mark.parametrize("mode", ["jwst", "jwst_eval", "solar"])
def test_scene_modes_mount_independent_assets(monkeypatch, tmp_path, mode):
    """Every asset provides one physical Inspector; only Solar includes the solar-system composition."""
    pytest.importorskip("pxr.Usd")
    from pxr import Usd, UsdGeom, UsdPhysics
    from interface.group1 import asset_baseline
    fixture = tmp_path / "asset.usda"
    fixture.write_text('#usda 1.0\n(defaultPrim = "World")\ndef Xform "World" {}\n')
    verified = []
    monkeypatch.setattr(asset_baseline, "verify_assets", lambda: None)
    monkeypatch.setattr(asset_baseline, "asset_path", lambda name: fixture)
    # the evaluation mode binds its published version in place after verifying it
    monkeypatch.setattr(asset_baseline, "verify_published_asset", verified.append)
    monkeypatch.setattr(asset_baseline, "published_asset_path", lambda name: fixture)
    stage = Usd.Stage.CreateInMemory()
    UsdGeom.SetStageMetersPerUnit(stage, 1.0)
    UsdGeom.SetStageUpAxis(stage, "Z")
    monkeypatch.setattr(adapter, "read_group1_scene_spec", lambda *args, **kwargs: _published_scene())
    adapter.mount_group1_scene(stage, source_usd_path="", scene_mode=mode)
    mount = adapter.GROUP1_MOUNT_PRIM
    inspector = stage.GetPrimAtPath(mount + "/Inspector")
    assert inspector.HasAPI(UsdPhysics.RigidBodyAPI)
    assert UsdPhysics.MassAPI(inspector).GetMassAttr().Get() == 0.0  # Authored later by configure_inspector.
    assert bool(stage.GetPrimAtPath(mount + "/SpaceBackground/Bodies/Earth")) == (mode == "solar")
    assert stage.GetPrimAtPath(mount + "/Inspector/Visual")
    assert not stage.GetPrimAtPath(mount + "/Inspector/Body")
    assert not stage.GetPrimAtPath(mount + "/Inspector/LeftPanel")
    assert stage.GetPrimAtPath(mount).GetCustomDataByKey("group1_source_usd").endswith(
        adapter.GROUP1_SCENE_FILES[mode].name)
    assert verified == (["jwst_v3"] if mode == "jwst_eval" else [])
    if mode == "jwst_eval":
        environment = stage.GetPrimAtPath(mount + "/Environment")
        # the fixture world defines no variant set, so the composed selection metadata is what the wrapper authored
        assert environment.GetMetadata("variantSelection") == {"lighting": "sunshield_backlit"}
        assert not [prim for prim in Usd.PrimRange(environment) if prim.GetName().startswith("InspectionFill")]
