"""Tests for the Group 2 sample exporter and validator on a synthetic capture set: trajectory, camera convention, round trip, and validator failures."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
import readable  # missing and untraversable paths both read as not mounted
from pxr import Gf

from dtlib import benchmark_sample

SCHEMA_PATH = Path("/data/groups/benchmark/jwst_inspect/benchmark/interface/synthetic_schema_v0.json")
HEIGHT, WIDTH = 6, 8
FRAMES = 4
FRAME_DT_S = 2.0
ZONES = {"keepout_m": 8.0, "standoff_m": 15.0, "corridor_m": 40.0, "target_centre": [1.0, 2.0, 3.0]}
PRESET = {"variant": "mirror_specular", "sun_intensity": 7975403.0, "sun_azimuth_deg": 25.0, "sun_elevation_deg": 55.0, "dome_intensity": 1.0}
MATERIAL = {"gold_roughness": 0.05, "specular_scale": 1.0}
EPISODE = {"episode_id": "ep_0001", "seed": 50, "scene_usd": "/data/shared/assets/jwst_inspect_scene_v1.usd", "scene_sha256": "0" * 64}
CLASS_IDS = {"primary_mirror_segment": 1, "spacecraft_bus": 5}
INTRINSICS = {"fx": 4581.0, "fy": 4581.0, "cx": WIDTH / 2, "cy": HEIGHT / 2, "width": WIDTH, "height": HEIGHT, "source": "cameraProjection"}


@pytest.fixture(scope="module")
def schema() -> dict:
    if not SCHEMA_PATH.is_file():
        pytest.skip(f"Group 2 schema not readable at {SCHEMA_PATH}")
    return json.loads(SCHEMA_PATH.read_text(encoding="utf-8"))


def look_at_matrix(eye: np.ndarray, target: np.ndarray, up: np.ndarray = np.array([0.0, 0.0, 1.0])) -> np.ndarray:
    """USD row-vector camera_to_world: rows are the camera X, Y, Z axes in world and the eye; the camera looks down -Z."""
    forward = target - eye
    forward = forward / np.linalg.norm(forward)
    right = np.cross(forward, up)
    right = right / np.linalg.norm(right)
    true_up = np.cross(right, forward)
    matrix = np.eye(4)
    matrix[0, :3] = right
    matrix[1, :3] = true_up
    matrix[2, :3] = -forward
    matrix[3, :3] = eye
    return matrix


def write_capture(render_dir: Path, *, frames: int = FRAMES, instance_high_id: bool = False, flat_labels: bool = False, render_category: str = "mission_physics", gallery_fill_intensity: float = 0.0, variant: dict | None = None, view_exposure_override: str | None = None, exposure_scope: str = "set") -> dict:
    """A synthetic capture set in the capture_suite v2 layout: sidecar, labels json (nested `annotators`, or flat when asked) and four .npy buffers per view."""
    render_dir.mkdir(parents=True, exist_ok=True)
    captures = []
    centre = np.asarray(ZONES["target_centre"])
    for index in range(frames):
        view = f"frame_{index:06d}"
        eye = centre + np.array([20.0 - 2.0 * index, 0.0, 5.0])
        rgb = np.zeros((HEIGHT, WIDTH, 4), np.uint8)
        rgb[..., 0] = 200
        rgb[..., 1] = 150
        rgb[..., 3] = 255
        rgb[0, :, 3] = 0
        depth = np.full((HEIGHT, WIDTH), np.inf, np.float32)
        depth[1:, :] = np.float32(np.linalg.norm(eye - centre) - 2.0 + index * 0.1)
        semantic = np.ones((HEIGHT, WIDTH), np.uint32) * 2
        semantic[0, :] = 0
        semantic[1:3, :4] = 3
        instance = np.ones((HEIGHT, WIDTH), np.uint32) * (70000 if instance_high_id else 7)
        instance[0, :] = 0
        for name, array in (("rgb", rgb), ("distance_to_camera", depth), ("semantic_segmentation", semantic), ("instance_segmentation", instance)):
            np.save(render_dir / f"{view}__{name}.npy", array)
        matrix = look_at_matrix(eye, centre)
        sidecar = {
            "schema": "capture_sidecar_v2",
            "render_category": render_category,
            "gallery_fill_intensity": gallery_fill_intensity,
            "variant": variant,
            "view_exposure_override": view_exposure_override,
            "view": view,
            "position": eye.tolist(),
            "look_at": centre.tolist(),
            "buffers": {name: {"path": f"{view}__{name}.npy", "shape": list(np.load(render_dir / f"{view}__{name}.npy").shape), "dtype": str(np.load(render_dir / f"{view}__{name}.npy").dtype)} for name in ("rgb", "distance_to_camera", "semantic_segmentation", "instance_segmentation")},
            "camera_to_world": matrix.tolist(),
            "camera_intrinsics": dict(INTRINSICS),
            "exposure": {"mode": "fixed", "scope": exposure_scope, "tonemap_op": 1, "tonemap_op_name": "Linear", "film_iso": 100.0, "exposure_time_s": 0.002, "f_number": 5.0, "responsivity": 1.0, "srgb_to_gamma": True},
            "total_spp": 128,
            "renderer": "PathTracing",
            "stage": "/data/shared/assets/jwst_inspect_scene_v1_1/jwst_inspect_scene_v1_1.usda",
            "width": WIDTH,
            "height": HEIGHT,
        }
        (render_dir / f"{view}.sidecar.json").write_text(json.dumps(sidecar), encoding="utf-8")
        instance_id = "70000" if instance_high_id else "7"
        annotators = {
            "semantic_segmentation": {"idToLabels": {"0": {"class": "BACKGROUND"}, "2": {"class": "primary_mirror_segment"}, "3": {"class": "spacecraft_bus"}}, "ids_present": [0, 2, 3], "png_encoding": "gray16"},
            "instance_segmentation": {"idToLabels": {"0": "BACKGROUND", instance_id: "/World/PrimaryMirror/Segment_A1"}, "ids_present": [0, int(instance_id)], "png_encoding": "gray16"},
        }
        labels = {"schema": "capture_labels_v1", "view": view, "semantic_types": ["class"]} | (annotators if flat_labels else {"annotators": annotators})
        (render_dir / f"{view}.labels.json").write_text(json.dumps(labels), encoding="utf-8")
        captures.append({"view": view, "position": eye.tolist(), "look_at": centre.tolist(), "buffers": sidecar["buffers"]})
    return {"captures": captures, "views": frames}


def export(render_dir: Path, out_dir: Path, schema: dict, *, render_category: str = "mission_physics", capture_overrides: dict | None = None, **overrides) -> dict:
    report = write_capture(render_dir, render_category=render_category, **(capture_overrides or {}))
    kwargs = {
        "schema": schema, "episode": EPISODE, "preset": PRESET, "material": MATERIAL, "task_label": "approach_hold", "frame_dt_s": FRAME_DT_S,
        "zones": ZONES, "image_tag": "isaac-sim:6.0.1", "code_sha": "files:abcdef123456", "class_ids": CLASS_IDS,
    } | overrides
    return benchmark_sample.export_sample(render_dir, report, out_dir, **kwargs)


class TestTrajectory:
    def test_approach_then_orbit_stays_outside_keepout(self) -> None:
        views = benchmark_sample.trajectory_views(10, standoff_m=15.0, keepout_m=8.0, corridor_m=40.0, target_centre=(1.0, 2.0, 3.0), start_radius_m=30.0, elevation_deg=20.0, azimuth_start_deg=0.0, azimuth_sweep_deg=90.0, frame_dt_s=2.0)
        assert [v["name"] for v in views] == [f"frame_{i:06d}" for i in range(10)]
        radii = [np.linalg.norm(np.asarray(v["position"]) - np.asarray([1.0, 2.0, 3.0])) for v in views]
        assert radii[0] == pytest.approx(30.0) and radii[-1] == pytest.approx(15.0)
        assert min(radii) >= 15.0 - 1e-9
        assert all(v["look_at"] == [1.0, 2.0, 3.0] for v in views)
        assert set(views[0]) == {"name", "position", "look_at"}

    def test_zone_order_is_enforced(self) -> None:
        with pytest.raises(ValueError, match="zone order"):
            benchmark_sample.trajectory_views(5, standoff_m=15.0, keepout_m=8.0, corridor_m=40.0, target_centre=(0, 0, 0), start_radius_m=50.0, elevation_deg=0.0, azimuth_start_deg=0.0, azimuth_sweep_deg=10.0, frame_dt_s=1.0)


class TestCameraConvention:
    def test_row_vector_matrix_matches_usd_lookat(self) -> None:
        eye = np.array([35.38, 0.0, 12.91])
        target = np.array([0.0, 0.0, 0.0])
        usd = np.asarray(Gf.Matrix4d().SetLookAt(Gf.Vec3d(*eye), Gf.Vec3d(*target), Gf.Vec3d(0, 0, 1)).GetInverse())
        assert np.allclose(usd, look_at_matrix(eye, target), atol=1e-9)

    def test_quaternion_forward_vector(self) -> None:
        eye = np.array([10.0, -4.0, 3.0])
        target = np.array([1.0, 2.0, 0.5])
        matrix = look_at_matrix(eye, target)
        quaternion = benchmark_sample.camera_quaternion_wxyz(matrix, eye, target)
        from scipy.spatial.transform import Rotation

        forward = Rotation.from_quat(quaternion, scalar_first=True).apply([0.0, 0.0, -1.0])
        assert np.allclose(forward, (target - eye) / np.linalg.norm(target - eye), atol=1e-9)
        assert np.linalg.norm(quaternion) == pytest.approx(1.0)

    def test_wrong_look_at_is_refused(self) -> None:
        eye = np.array([10.0, -4.0, 3.0])
        matrix = look_at_matrix(eye, np.array([1.0, 2.0, 0.5]))
        with pytest.raises(ValueError, match="does not point at look_at"):
            benchmark_sample.camera_quaternion_wxyz(matrix, eye, np.array([-5.0, 9.0, 0.5]))
        with pytest.raises(ValueError, match="disagrees with position"):
            benchmark_sample.camera_quaternion_wxyz(matrix, eye + 1.0, np.array([1.0, 2.0, 0.5]))


class TestExportAndValidate:
    @readable.needs(SCHEMA_PATH)
    def test_round_trip_passes_every_row(self, tmp_path: Path, schema: dict) -> None:
        metadata = export(tmp_path / "renders", tmp_path / "sample", schema)
        table = benchmark_sample.validate_sample(tmp_path / "sample", schema)
        failing = table[~table["pass"]]
        assert failing.empty, failing.to_string()
        assert set(table["field"]) >= set(schema["frame"]) | {"episode_metadata", "frames.json"}
        assert metadata["num_frames"] == FRAMES and metadata["resolution"] == [WIDTH, HEIGHT] and metadata["renderer"] == "PathTracing" and metadata["spp"] == 128
        assert all(key in metadata for key in schema["episode_metadata"]["keys"])

    @readable.needs(SCHEMA_PATH)
    def test_frames_carry_passthrough_intrinsics_and_finite_difference_state(self, tmp_path: Path, schema: dict) -> None:
        export(tmp_path / "renders", tmp_path / "sample", schema)
        frames = json.loads((tmp_path / "sample" / "frames.json").read_text(encoding="utf-8"))["frames"]
        first = frames[0]
        assert {key: first["camera_intrinsics"][key] for key in ("fx", "fy", "cx", "cy", "width", "height")} == {key: INTRINSICS[key] for key in ("fx", "fy", "cx", "cy", "width", "height")}
        # the synthetic trajectory moves -2 m in x per frame at 2 s per frame
        assert first["inspector_state"]["lin_vel_mps"] == pytest.approx([-1.0, 0.0, 0.0])
        assert frames[1]["inspector_state"]["lin_vel_mps"] == pytest.approx([-1.0, 0.0, 0.0])
        # the camera pitches as it nears the centre at a fixed 5 m height: the rate is the forward difference of the elevation angle, about the y axis
        expected_rate = (np.arctan2(5.0, 18.0) - np.arctan2(5.0, 20.0)) / FRAME_DT_S
        rate = np.asarray(first["inspector_state"]["ang_vel_radps"])
        assert np.linalg.norm(rate) == pytest.approx(expected_rate, rel=1e-6)
        assert abs(rate[1]) == pytest.approx(expected_rate, rel=1e-6) and rate[0] == pytest.approx(0.0, abs=1e-12) and rate[2] == pytest.approx(0.0, abs=1e-12)
        assert first["inspector_state"]["standoff_m"] == pytest.approx(float(np.linalg.norm([20.0, 0.0, 5.0]) - 2.0), rel=1e-6)
        assert first["inspector_state"]["in_corridor"] is True and first["inspector_state"]["in_keep_out"] is False
        assert first["lighting_params"]["exposure"]["tonemap_op_name"] == "Linear" and first["lighting_params"]["variant"] == "mirror_specular"
        assert first["material_params"] == MATERIAL
        assert first["anomaly"]["has_anomaly"] is False and first["task_label"] == "approach_hold"
        labels = json.loads((tmp_path / "sample" / "semantic_segmentation_labels_000000.json").read_text(encoding="utf-8"))
        assert labels["idToLabels"]["2"] == {"class": "primary_mirror_segment", "class_id": 1}
        assert labels["idToLabels"]["0"] == {"class": "BACKGROUND", "class_id": None}
        assert labels["ids_present"] == [0, 2, 3]

    @readable.needs(SCHEMA_PATH)
    def test_high_instance_ids_round_trip_through_rgba_png(self, tmp_path: Path, schema: dict) -> None:
        render_dir = tmp_path / "renders"
        report = write_capture(render_dir, instance_high_id=True)
        benchmark_sample.export_sample(render_dir, report, tmp_path / "sample", schema=schema, episode=EPISODE, preset=PRESET, material=MATERIAL, task_label="mirror_inspection", frame_dt_s=FRAME_DT_S, zones=ZONES, image_tag="t", code_sha="s", class_ids=CLASS_IDS)
        mapping = json.loads((tmp_path / "sample" / "instance_segmentation_mapping_000000.json").read_text(encoding="utf-8"))
        assert mapping["png_encoding"] != "gray16" and "70000" in mapping["idToLabels"]
        table = benchmark_sample.validate_sample(tmp_path / "sample", schema)
        assert table[~table["pass"]].empty

    @readable.needs(SCHEMA_PATH)
    def test_flat_labels_layout_is_also_read(self, tmp_path: Path, schema: dict) -> None:
        render_dir = tmp_path / "renders"
        report = write_capture(render_dir, flat_labels=True)
        benchmark_sample.export_sample(render_dir, report, tmp_path / "sample", schema=schema, episode=EPISODE, preset=PRESET, material=MATERIAL, task_label="approach_hold", frame_dt_s=FRAME_DT_S, zones=ZONES, image_tag="t", code_sha="s", class_ids=CLASS_IDS)
        table = benchmark_sample.validate_sample(tmp_path / "sample", schema)
        assert table[~table["pass"]].empty

    @pytest.mark.parametrize(
        ("render_category", "capture_overrides", "message"),
        [
            ("presentation", {}, "requires render_category='mission_physics'"),
            ("mission_physics", {"gallery_fill_intensity": 0.1}, "cannot contain gallery fill"),
            ("mission_physics", {"variant": {"set": "validationSun", "selection": "view_1"}}, "cannot contain a sun variant"),
            ("mission_physics", {"view_exposure_override": "ev"}, "cannot contain per-view exposure"),
            ("mission_physics", {"exposure_scope": "view"}, "requires exposure scope 'set'"),
        ],
    )
    @readable.needs(SCHEMA_PATH)
    def test_presentation_renders_cannot_be_exported_as_mission_samples(self, tmp_path: Path, schema: dict, render_category: str, capture_overrides: dict, message: str) -> None:
        with pytest.raises(ValueError, match=message):
            export(tmp_path / "renders", tmp_path / "sample", schema, render_category=render_category, capture_overrides=capture_overrides)

    @readable.needs(SCHEMA_PATH)
    def test_unknown_task_and_missing_preset_key_are_refused(self, tmp_path: Path, schema: dict) -> None:
        with pytest.raises(ValueError, match="not in the schema enum"):
            export(tmp_path / "renders", tmp_path / "sample", schema, task_label="bogus")
        with pytest.raises(KeyError, match="preset is missing"):
            export(tmp_path / "renders", tmp_path / "sample", schema, preset={"variant": "x"})


class TestValidatorFailures:
    @pytest.fixture
    def sample(self, tmp_path: Path, schema: dict) -> Path:
        export(tmp_path / "renders", tmp_path / "sample", schema)
        return tmp_path / "sample"

    @readable.needs(SCHEMA_PATH)
    def test_missing_file_fails_its_row(self, sample: Path, schema: dict) -> None:
        (sample / "rgb_000001.png").unlink()
        table = benchmark_sample.validate_sample(sample, schema).set_index(["frame", "field"])
        assert not table.loc[(1, "rgb"), "present"] and not table.loc[(1, "rgb"), "pass"]
        assert table.loc[(0, "rgb"), "pass"]

    @readable.needs(SCHEMA_PATH)
    def test_wrong_dtype_fails_its_row(self, sample: Path, schema: dict) -> None:
        np.save(sample / "distance_to_camera_000002.npy", np.zeros((HEIGHT, WIDTH), np.float64))
        table = benchmark_sample.validate_sample(sample, schema).set_index(["frame", "field"])
        assert not table.loc[(2, "depth"), "dtype_ok"] and not table.loc[(2, "depth"), "pass"]

    @readable.needs(SCHEMA_PATH)
    def test_unknown_task_fails_its_row(self, sample: Path, schema: dict) -> None:
        frames = json.loads((sample / "frames.json").read_text(encoding="utf-8"))
        frames["frames"][3]["task_label"] = "not_a_task"
        (sample / "frames.json").write_text(json.dumps(frames), encoding="utf-8")
        table = benchmark_sample.validate_sample(sample, schema).set_index(["frame", "field"])
        assert not table.loc[(3, "task_label"), "keys_ok"] and not table.loc[(3, "task_label"), "pass"]

    @readable.needs(SCHEMA_PATH)
    def test_missing_key_fails_its_row(self, sample: Path, schema: dict) -> None:
        frames = json.loads((sample / "frames.json").read_text(encoding="utf-8"))
        del frames["frames"][0]["camera_intrinsics"]["fx"]
        del frames["frames"][1]["inspector_state"]["in_corridor"]
        (sample / "frames.json").write_text(json.dumps(frames), encoding="utf-8")
        metadata = json.loads((sample / "episode_metadata.json").read_text(encoding="utf-8"))
        del metadata["scene_sha256"]
        (sample / "episode_metadata.json").write_text(json.dumps(metadata), encoding="utf-8")
        table = benchmark_sample.validate_sample(sample, schema).set_index(["frame", "field"])
        assert not table.loc[(0, "camera_intrinsics"), "keys_ok"]
        assert not table.loc[(1, "inspector_state"), "keys_ok"]
        assert not table.loc[(-1, "episode_metadata"), "keys_ok"]
        assert "scene_sha256" in table.loc[(-1, "episode_metadata"), "detail"]

    @readable.needs(SCHEMA_PATH)
    def test_tampered_ids_fail_the_recorded_counts(self, sample: Path, schema: dict) -> None:
        from PIL import Image

        path = sample / "semantic_segmentation_000000.png"
        with Image.open(path) as image:
            ids = np.asarray(image).copy()
        ids[2, 2] = 9
        Image.fromarray(ids).save(path)
        table = benchmark_sample.validate_sample(sample, schema).set_index(["frame", "field"])
        assert not table.loc[(0, "semantic_segmentation"), "keys_ok"]
