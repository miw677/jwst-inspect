"""The tolerance derivation admits a run only when every noise-arm launch behind it started normally, whichever launch was degraded."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

SPEC = importlib.util.spec_from_file_location("derive_glare_tolerance", Path(__file__).resolve().parents[1] / "tools" / "derive_glare_tolerance.py")
derive = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(derive)


PRESETS = ("grazing_relief", "mirror_specular", "sunshield_backlit")
NOISE = json.dumps({"repeat": {"strata": [{"stratum": s} for s in PRESETS]}, "anchor": {"strata": [{"stratum": s} for s in PRESETS]}})


def _run(tmp: Path, warmups: dict[str, float | None]) -> Path:
    """A notebook run layout: reports/glare_noise_floor.json beside renders/launches/<arm>__<preset>/capture_report.json."""
    reports = tmp / "outputs" / "runs" / "r" / "reports"
    reports.mkdir(parents=True)
    noise = reports / "glare_noise_floor.json"
    noise.write_text(NOISE, encoding="utf-8")
    for launch, seconds in warmups.items():
        d = tmp / "outputs" / "runs" / "r" / "renders" / "launches" / launch
        d.mkdir(parents=True)
        nvtx = [] if seconds is None else [{"range": "shader_warmup", "count": 1, "total_s": seconds}]
        (d / "capture_report.json").write_text(json.dumps({"nvtx": nvtx + [{"range": "kit_startup", "total_s": 29.0}]}), encoding="utf-8")
    return noise


def _all(seconds: float) -> dict[str, float]:
    return {f"{arm}__{preset}": seconds for arm in derive.NOISE_ARMS for preset in PRESETS}


def test_a_run_whose_launches_all_started_normally_is_admitted(tmp_path: Path) -> None:
    v = derive.validity(_run(tmp_path, _all(9.9) | {"v2_detail__grazing_relief": 200.0}), 60.0)
    assert v["valid"] and v["launches"] == 9 and v["max_shader_warmup_s"] == 9.9


def test_a_degraded_reference_is_refused_even_when_repeat_and_anchor_agree(tmp_path: Path) -> None:
    # Roman in f1d4c8: its reference started normally while repeat and anchor did not; the mirror case, a degraded reference, must be refused too
    v = derive.validity(_run(tmp_path, _all(9.9) | {"v1_reference__grazing_relief": 120.0}), 60.0)
    assert not v["valid"] and v["over"] == {"v1_reference__grazing_relief": 120.0}
    assert "1 of 9 noise-arm launches spent longer than 60 s" in v["reason"]


def test_a_run_whose_launches_cannot_be_shown_normal_is_refused(tmp_path: Path) -> None:
    assert not derive.validity(_run(tmp_path, _all(5.0) | {"v1_anchor__grazing_relief": None}), 60.0)["valid"]
    bare = tmp_path / "bare"
    bare.mkdir()
    (bare / "glare_noise_floor.json").write_text("{}", encoding="utf-8")
    assert derive.validity(bare / "glare_noise_floor.json", 60.0)["reason"].startswith("no noise-arm capture reports")


def test_a_ladder_point_is_checked_through_the_launches_it_scored(tmp_path: Path) -> None:
    launches = tmp_path / "outputs" / "ladder" / "gathered" / "launches"
    for launch, seconds in _all(7.8).items():
        (launches / launch).mkdir(parents=True)
        (launches / launch / "capture_report.json").write_text(json.dumps({"nvtx": [{"range": "shader_warmup", "total_s": seconds}]}), encoding="utf-8")
    point = tmp_path / "outputs" / "ladder" / "point"
    point.mkdir(parents=True)
    (point / "glare_noise_floor.json").write_text(NOISE, encoding="utf-8")
    # the point recorded its launches under the attempt's original root; a sealed copy resolves them under its own
    (point / "ladder_point.json").write_text(json.dumps({"replay": "/elsewhere/attempt/outputs/ladder/gathered/launches"}), encoding="utf-8")
    v = derive.validity(point / "glare_noise_floor.json", 60.0)
    assert v["valid"] and v["launches"] == 9


def test_a_run_missing_one_launch_report_is_refused_by_name(tmp_path: Path) -> None:
    warmups = _all(5.0)
    del warmups["v1_repeat__mirror_specular"]
    v = derive.validity(_run(tmp_path, warmups), 60.0)
    assert not v["valid"] and v["absent"] == ["v1_repeat__mirror_specular"] and v["expected_launches"] == 9
    assert v["reason"].startswith("1 of 9 noise-arm launches the noise record implies have no capture report")


def test_the_sealed_copy_wins_over_a_recorded_path_that_also_exists(tmp_path: Path) -> None:
    def write(root: Path, seconds: float) -> None:
        for launch in _all(seconds):
            (root / launch).mkdir(parents=True)
            (root / launch / "capture_report.json").write_text(json.dumps({"nvtx": [{"range": "shader_warmup", "total_s": seconds}]}), encoding="utf-8")

    recorded = tmp_path / "live" / "attempt" / "outputs" / "ladder" / "gathered" / "launches"
    write(recorded, 200.0)
    sealed = tmp_path / "sealed" / "attempt" / "outputs"
    write(sealed / "ladder" / "gathered" / "launches", 7.8)
    point = sealed / "ladder" / "point"
    point.mkdir(parents=True)
    (point / "glare_noise_floor.json").write_text(NOISE, encoding="utf-8")
    (point / "ladder_point.json").write_text(json.dumps({"replay": str(recorded)}), encoding="utf-8")
    v = derive.validity(point / "glare_noise_floor.json", 60.0)
    assert v["valid"] and v["max_shader_warmup_s"] == 7.8
