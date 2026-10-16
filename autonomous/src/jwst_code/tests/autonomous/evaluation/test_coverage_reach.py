"""Camera-aware coverage: the whole-target combination of the regional fractions, and the reach analysis."""

from autonomous.environment.surface_survey import SurveyGeometry
from autonomous.evaluation.coverage_reach import camera_coverage_fraction, reach, shell_viewpoints, summarize
import math
import numpy as np
import pytest


def _plate(centre, u, v):
    centre, u, v = (np.asarray(x, dtype=float) for x in (centre, u, v))
    a, b, c, d = centre - u - v, centre + u - v, centre + u + v, centre - u + v
    return [[a, b, c], [a, c, d]]


def _geometry():
    # Mirror: a 1 m plate facing +X. Sunshield: two stacked 2 m plates facing +Z, 1 mm apart; the lower one is
    # covered from above and faces away from every viewpoint below, so it can never be seen (a wider gap would let a
    # viewpoint 15 degrees above the edge see a strip of it between the plates: 0.1 m shows about 60 % of it).
    mirror = _plate((1.0, 0.0, 0.0), (0, 0.5, 0), (0, 0, 0.5))
    upper = _plate((0.0, 0.0, 0.001), (1, 0, 0), (0, 1, 0))
    lower = _plate((0.0, 0.0, 0.0), (1, 0, 0), (0, 1, 0))
    triangles = np.asarray(mirror + upper + lower)
    return SurveyGeometry.from_triangles(
        triangles, [0, 0, 1, 1, 1, 1], [False] * 6, camera_rotation=np.eye(3), camera_offset_m=np.zeros(3),
        tan_half_fov=np.array([0.27, 0.22]), focal_pixels=np.array([4638.0, 4638.0]), provenance={}, samples_per_region=256)


def test_whole_target_camera_coverage_is_the_area_weighted_regional_coverage():
    episode = {"mirror_coverage_fraction": "0.98", "sunshield_coverage_fraction": "0.25"}
    assert camera_coverage_fraction(episode, {"mirror": 28.0, "sunshield": 1142.0}) == pytest.approx(
        (0.98 * 28 + 0.25 * 1142) / 1170)
    assert math.isnan(camera_coverage_fraction({"mirror_coverage_fraction": ""}, {"mirror": 1.0}))
    assert math.isnan(camera_coverage_fraction(episode, {}))                 # no surface survey on this scene


def test_reach_finds_what_any_viewpoint_on_the_shell_can_see_and_what_centre_pointing_needs():
    geometry = _geometry()
    summary = summarize(geometry, reach(geometry, shell_viewpoints(400, 6.0)), half_angles_deg=(5.0, 90.0))
    assert summary["mirror"]["reachable_fraction"] == pytest.approx(1.0)
    assert summary["sunshield"]["reachable_fraction"] == pytest.approx(0.5, abs=0.02)   # the hidden lower plate
    whole = summary["whole"]
    assert whole["area_m2"] == pytest.approx(summary["mirror"]["area_m2"] + summary["sunshield"]["area_m2"])
    # With viewpoints all around, every reachable sample lies near the centre line of some view, so even a narrow
    # camera pointed at the centre reaches it eventually.
    assert whole["centre_pointing_fraction"]["90"] == pytest.approx(whole["reachable_fraction"])
    assert whole["centre_pointing_fraction"]["5"] == pytest.approx(whole["reachable_fraction"])
    # From one viewpoint on +X, 5 m in front of the 1 m mirror, its corners sit about 8 degrees off the centre line:
    # a 5 degree camera pointed at the centre sees only its middle, a wide one all of it.
    one = summarize(geometry, reach(geometry, np.array([[6.0, 0.0, 0.0]])), half_angles_deg=(5.0, 90.0))["mirror"]
    assert one["reachable_fraction"] == pytest.approx(1.0)
    assert 0.2 < one["centre_pointing_fraction"]["5"] < 0.9 and one["centre_pointing_fraction"]["90"] == pytest.approx(1.0)
    assert 5.0 < one["half_angle_for_all_reachable_deg"] < 10.0


def test_pixel_size_limit_hides_a_surface_seen_from_too_far():
    geometry = _geometry()
    near = summarize(geometry, reach(geometry, shell_viewpoints(200, 6.0)))
    far = summarize(geometry, reach(geometry, shell_viewpoints(200, 200.0)))   # 200 m: about 4 cm per pixel
    assert near["mirror"]["reachable_fraction"] == pytest.approx(1.0) and far["mirror"]["reachable_fraction"] == 0.0


def test_camera_fractions_of_all_area_of_the_reachable_area_and_the_ceiling():
    from autonomous.evaluation.coverage_reach import camera_fractions

    geometry = _geometry()
    weights = geometry.weights_m2
    total = weights.sum()
    reach_mask = reach(geometry, shell_viewpoints(400, 6.0))["seen"]
    covered = np.zeros((2, len(weights)), dtype=bool)
    covered[1, np.flatnonzero(reach_mask)[::2]] = True            # half of the reachable samples seen
    out = camera_fractions(geometry, covered, reach_mask)
    ceiling = weights[reach_mask].sum() / total
    assert out[0].tolist() == pytest.approx([0.0, 0.0, ceiling])
    seen = weights[covered[1]].sum()
    assert out[1].tolist() == pytest.approx([seen / total, seen / weights[reach_mask].sum(), ceiling])
    assert out[1, 1] <= 1.0 and 0.0 < ceiling < 1.0                 # the hidden plate keeps the ceiling below 1
    # A sample seen from outside the shells joins the reachable area (numerator and denominator), so the reachable
    # fraction can never exceed 1.
    extra = np.flatnonzero(~reach_mask)[0]
    outside = np.zeros_like(covered[:1]); outside[0, extra] = True
    assert camera_fractions(geometry, outside, reach_mask)[0, 1] == pytest.approx(
        weights[extra] / (weights[reach_mask].sum() + weights[extra]))
    everything = np.ones_like(covered[:1])
    assert camera_fractions(geometry, everything, reach_mask)[0, 1] == pytest.approx(1.0)
    # Without a reach mask the reachable fraction and the ceiling are unknown, never guessed.
    unknown = camera_fractions(geometry, covered, None)
    assert unknown[1, 0] == pytest.approx(seen / total) and np.isnan(unknown[1, 1:]).all()


def test_reach_cache_round_trip_is_matched_by_the_geometry_fingerprint(tmp_path):
    import csv
    import hashlib
    from autonomous.evaluation.coverage_reach import load_reach_mask, write_reach_cache

    geometry = _geometry()
    mask = reach(geometry, shell_viewpoints(200, 6.0))["seen"]
    path = write_reach_cache(geometry, mask, scene="plates", shells={"standoff": 6.0}, viewpoints=200, directory=tmp_path)
    np.testing.assert_array_equal(load_reach_mask(geometry, tmp_path), mask)
    other = _geometry(); other.points = other.points + 0.01             # a different scene or sampling: no match
    assert load_reach_mask(other, tmp_path) is None
    with (tmp_path / "MANIFEST.csv").open(newline="") as stream:
        (row,) = list(csv.DictReader(stream))
    assert row["file"] == path.name and int(row["bytes"]) == len(path.read_bytes())
    assert row["sha256"] == hashlib.sha256(path.read_bytes()).hexdigest() and row["created_at"]


def _flown_survey(tmp_path, monkeypatch, *, with_reach=True, steps=400):
    """Fly the real environment above the plates with the real recorder; return the run directory and the geometry."""
    import torch
    from types import SimpleNamespace
    from autonomous.environment.definitions import FreeFlyerConfig, TargetRelativeState
    from autonomous.environment.inspection_environment import InspectionEnvironment
    from autonomous.evaluation import coverage_reach
    from autonomous.evaluation.recorder import FlightRunRecorder, build_telemetry_row

    geometry = _geometry()
    cache = tmp_path / "reach"
    cache.mkdir()
    monkeypatch.setattr(coverage_reach, "REACH_CACHE_DIR", cache)
    if with_reach:
        mask = reach(geometry, shell_viewpoints(400, 25.0))["seen"]
        coverage_reach.write_reach_cache(geometry, mask, scene="plates", shells={"standoff": 25.0}, viewpoints=400)
    env = InspectionEnvironment(FreeFlyerConfig(), survey_geometry=geometry)
    env.reset(seed=7)
    run = tmp_path / "run"
    recorder = FlightRunRecorder(SimpleNamespace(out_dir=str(run), run_id="cam", backend="test", gate_min_episodes=1,
                                                 abort_every=0), env.mission_cfg)
    recorder.begin_episode()
    # Hold above the plates at the standoff, camera (body -Z here) looking down at them; the task reaches INSPECT
    # on its own once the hold settles, and the survey measures once per second from then on.
    state = TargetRelativeState(torch.tensor([[0.0, 0.0, 25.0]]), torch.tensor([[0.0, 0.0, 0.0, 1.0]]),
                                torch.zeros(1, 3), torch.zeros(1, 3))
    for k in range(1, steps + 1):
        env.step(state, torch.tensor([k]), step_id=k)
        recorder.append(build_telemetry_row(env.get_last_telemetry(), backend="test"))
    recorder.end_episode()
    recorder.finish(state="stopped")
    return run, geometry


def test_flights_record_camera_coverage_its_reachable_share_and_ceiling_without_touching_the_csv_contracts(
        tmp_path, monkeypatch):
    import csv
    import json
    from autonomous.evaluation.coverage_reach import CAMERA_COVERAGE_COLUMNS, read_camera_coverage
    from autonomous.evaluation.recorder import EPISODE_CSV_COLUMNS, TELEMETRY_CSV_COLUMNS

    run, geometry = _flown_survey(tmp_path, monkeypatch)
    lines = [json.loads(line) for line in (run / "telemetry.jsonl").read_text(encoding="utf-8").splitlines()]
    assert lines[-1]["phase"] == "inspect"
    (row,) = read_camera_coverage(run)
    assert tuple(row) == CAMERA_COVERAGE_COLUMNS and row["episode_id"] == "1"
    weights = geometry.weights_m2
    upper = weights[geometry.region == 1].sum() / 2                     # the visible upper sunshield plate
    expected_ceiling = (weights[geometry.region == 0].sum() + upper) / weights.sum()
    assert float(row["camera_coverage_ceiling_fraction"]) == pytest.approx(expected_ceiling, abs=0.02)
    # Seen from straight above: the upper plate is seen; the hidden plate never; the mirror faces sideways (+X), edge-on
    # from here (90 degrees), so it is reachable from the shell but not seen in this flight.
    assert float(row["camera_coverage_fraction"]) == pytest.approx(upper / weights.sum(), abs=0.02)
    assert float(row["camera_reachable_coverage_fraction"]) == pytest.approx(
        upper / (weights[geometry.region == 0].sum() + upper), abs=0.02)
    assert lines[-1]["camera_coverage_fraction"] == pytest.approx(float(row["camera_coverage_fraction"]))
    # The fixed CSV contracts are unchanged; the manifest says where the sidecar is.
    for name, columns in (("telemetry.csv", TELEMETRY_CSV_COLUMNS), ("episodes.csv", EPISODE_CSV_COLUMNS)):
        with (run / name).open(newline="", encoding="utf-8") as stream:
            assert tuple(next(csv.reader(stream))) == columns
    manifest = json.loads((run / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["camera_coverage"]["path"].endswith("camera_coverage.csv")


def test_without_a_matching_reach_file_the_ceiling_is_unknown_not_guessed(tmp_path, monkeypatch):
    run, _ = _flown_survey(tmp_path, monkeypatch, with_reach=False)
    (row,) = read_camera_coverage_rows(run)
    assert float(row["camera_coverage_fraction"]) > 0
    assert row["camera_reachable_coverage_fraction"] in ("", "nan") and row["camera_coverage_ceiling_fraction"] in ("", "nan")


def read_camera_coverage_rows(run):
    from autonomous.evaluation.coverage_reach import read_camera_coverage
    return read_camera_coverage(run)
