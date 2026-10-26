"""Viewpoint table build/read/verify on a small calibrated fixture; the real JWST table needs the pinned assets."""
from pathlib import Path
import json

import numpy as np
import pytest

from autonomous.environment.definitions import FreeFlyerConfig
from autonomous.environment.segment_nbv_planner import SEGMENT_REGIONS, SegmentNBVPlanner
from autonomous.environment.surface_survey import aim_camera_rotation
from interface.group1 import viewpoint_table as vt
from tests.autonomous.environment.test_segment_nbv_planner import witness_geometry


def applied_geometry(samples=8):
    """The planner tests' witness fixture, marked as an applied component surface scope."""
    geometry = witness_geometry(samples)
    geometry.provenance["inspection_scope_status"] = {"applied": True, "version": "fixture"}
    return geometry


def shell_view(monkeypatch):
    """Let the mirror family's first augmentation add one shell view, as the real search would on real assets."""
    original = SegmentNBVPlanner._search_shell_candidates

    def search(self, region, objective, pass_index, max_views, **options):
        if region == 0 and pass_index == 0:
            sample = int(np.flatnonzero(self.masks[0])[0])
            self.viewpoints = np.vstack((self.viewpoints, [0., 15., 20.]))
            self.aim_points = np.vstack((self.aim_points, self.geometry.points[sample]))
            self.candidate_regions = np.append(self.candidate_regions, 0)
            self.candidate_samples = np.append(self.candidate_samples, sample)
            return None
        return original(self, region, objective, pass_index, max_views, **options)

    monkeypatch.setattr(SegmentNBVPlanner, "_search_shell_candidates", search)


def test_table_rows_are_the_real_planner_views_on_the_inspection_shell(monkeypatch):
    shell_view(monkeypatch)
    geometry, mission = applied_geometry(), FreeFlyerConfig()
    table = vt.build_viewpoint_table(geometry, mission, scene_mode="jwst")
    rows = table["candidates"]
    count = len(rows["region_index"])
    planner = SegmentNBVPlanner(geometry, mission, 1)
    witnesses = len(planner.viewpoints)
    assert count == witnesses + 1 == len(geometry.points) + 1
    assert rows["source"] == ["witness"] * witnesses + ["shell"]
    position, direction = np.asarray(rows["position_m"]), np.asarray(rows["direction"])
    np.testing.assert_allclose(np.linalg.norm(position, axis=1), mission.standoff_m, atol=1e-9)
    np.testing.assert_allclose(direction * mission.standoff_m, position, atol=1e-9)
    rotations, aims = np.asarray(rows["body_rotation"]), np.asarray(rows["aim_point_m"])
    for k in range(count):
        # Witness rows keep the verified rotation; the shell row has the planner's default-up aim.
        np.testing.assert_allclose(rotations[k], aim_camera_rotation(geometry, position[k], aims[k]), atol=1e-9)
        np.testing.assert_allclose(rows["optical_up"][k], rotations[k] @ geometry.camera_rotation[:, 1], atol=1e-12)
        forward = (aims[k] - position[k]) / np.linalg.norm(aims[k] - position[k])
        up = np.asarray(rows["optical_up"][k])
        assert rows["pole_cap_at_view"][k] == bool(np.linalg.norm(up - (up @ forward) * forward) < .1)
    assert table["standoff_m"] == mission.standoff_m and table["regions"] == list(SEGMENT_REGIONS)
    for index, name in enumerate(SEGMENT_REGIONS):
        summary = table["region_summary"][name]
        assert summary["candidate_count"] == rows["region_index"].count(index)
        assert summary["witness_count"] + summary["shell_count"] == summary["candidate_count"]
    assert table["region_summary"]["mirror"]["shell_count"] == 1
    assert all(count >= 1 for count in rows["predicted_visible_count"][:witnesses])
    assert table["fingerprints"]["target_triangles_sha256"] == vt.triangles_sha256(geometry)
    assert table == vt.build_viewpoint_table(applied_geometry(), mission, scene_mode="jwst"), "deterministic"


def test_written_table_round_trips_exactly_and_rejects_edits(tmp_path):
    table = vt.build_viewpoint_table(applied_geometry(), FreeFlyerConfig(), scene_mode="jwst")
    path = tmp_path / "viewpoint_table_jwst.json"
    vt.write_viewpoint_table(table, path)
    assert json.loads(path.read_text(encoding="utf-8")) == table
    read = vt.read_viewpoint_table("jwst", path=path)
    assert read["table_sha256"] == table["table_sha256"]
    for name in vt.VECTOR_COLUMNS:
        np.testing.assert_array_equal(read["candidates"][name], np.asarray(table["candidates"][name]))
        assert read["candidates"][name].dtype == np.float64
    np.testing.assert_array_equal(read["camera"]["camera_rotation"], table["camera"]["camera_rotation"])
    with pytest.raises(ValueError, match="scene mode jwst"):
        vt.read_viewpoint_table("solar", path=path)
    edited = json.loads(path.read_text(encoding="utf-8"))
    edited["candidates"]["aim_point_m"][0][0] += 1e-12
    path.write_text(json.dumps(edited), encoding="utf-8")
    with pytest.raises(ValueError, match="table_sha256"):
        vt.read_viewpoint_table("jwst", path=path)


@pytest.mark.parametrize("fault", ["unapplied", "no_witnesses"])
def test_tables_are_built_only_from_an_applied_surface_scope(fault):
    geometry = applied_geometry()
    if fault == "unapplied":
        geometry.provenance["inspection_scope_status"] = {"applied": False}
    else:
        del geometry.provenance["inspection_witnesses"]
    with pytest.raises(ValueError, match="surface scope is not applied"):
        vt.build_viewpoint_table(geometry, FreeFlyerConfig(), scene_mode="jwst")


@pytest.mark.parametrize("change", [None, "camera", "offset", "standoff", "triangles"])
def test_batch_verification_compares_camera_shell_and_triangles(change):
    geometry = applied_geometry()
    table = vt.read_viewpoint_table(table=vt.build_viewpoint_table(geometry, FreeFlyerConfig(), scene_mode="jwst"))
    standoff = 25.
    if change == "camera":
        geometry.camera_rotation = geometry.camera_rotation[[1, 2, 0]]
    elif change == "offset":
        geometry.camera_offset_m = geometry.camera_offset_m + 1e-6
    elif change == "standoff":
        standoff = 25.5
    elif change == "triangles":
        geometry.visibility.triangles = geometry.visibility.triangles + 1e-6
    if change is None:
        vt.verify_viewpoint_table(table, survey_geometry=geometry, standoff_m=standoff)
        # Another USD build's rounding (far below the tolerance) still verifies.
        geometry.camera_offset_m = geometry.camera_offset_m + 1e-12
        geometry.visibility.triangles = geometry.visibility.triangles * (1 + 1e-15)
        vt.verify_viewpoint_table(table, survey_geometry=geometry, standoff_m=standoff)
        return
    with pytest.raises(ValueError, match="does not match the loaded scene"):
        vt.verify_viewpoint_table(table, survey_geometry=geometry, standoff_m=standoff)


def test_identity_is_absent_without_a_table_and_scenes_without_families_have_none(tmp_path, monkeypatch):
    monkeypatch.setattr(vt, "TABLE_DIRECTORY", tmp_path)
    assert vt.viewpoint_table_identity("jwst") is None and vt.viewpoint_table_identity("roman") is None
    with pytest.raises(ValueError, match="no viewpoint table"):
        vt.table_path("roman")
    with pytest.raises(ValueError, match="generate it"):
        vt.read_viewpoint_table("jwst")
    table = vt.build_viewpoint_table(applied_geometry(), FreeFlyerConfig(), scene_mode="jwst")
    vt.write_viewpoint_table(table, vt.table_path("jwst"))
    assert vt.viewpoint_table_identity("jwst") == {"scene_mode": "jwst", "sha256": table["table_sha256"]}


def test_command_writes_a_table_and_check_compares_without_writing(tmp_path, monkeypatch, capsys):
    table = vt.build_viewpoint_table(applied_geometry(), FreeFlyerConfig(), scene_mode="jwst")
    monkeypatch.setattr(vt, "export_viewpoint_table", lambda mode: json.loads(json.dumps(table)))
    output = tmp_path / "reports" / "table.json"
    assert vt.main(["--check", "--output", str(output)]) == 1 and not output.exists()
    assert vt.main(["--output", str(output)]) == 0
    assert vt.read_viewpoint_table("jwst", path=output)["table_sha256"] == table["table_sha256"]
    assert vt.main(["--check", "--output", str(output)]) == 0
    assert "matches" in capsys.readouterr().out


def test_pinned_jwst_table_matches_the_pinned_scene():
    """Workstation only: compose the pinned JWST scene with pxr and compare it with the repository table."""
    pytest.importorskip("pxr")
    from interface.runtime_assets import runtime_assets_metadata

    if not Path(runtime_assets_metadata()["root"]).is_dir() or not vt.table_path("jwst").is_file():
        pytest.skip("Needs the pinned runtime asset snapshot and the generated JWST viewpoint table")
    rebuilt = vt.export_viewpoint_table("jwst")
    assert rebuilt["table_sha256"] == vt.read_viewpoint_table("jwst")["table_sha256"]
