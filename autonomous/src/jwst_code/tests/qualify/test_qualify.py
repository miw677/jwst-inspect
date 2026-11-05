"""The qualification tool without Slurm or Isaac: recipe, baseline pointer, judgement, plans, status, launcher."""

from __future__ import annotations

import csv
import json
import math
import os
import shlex
import shutil
import subprocess
import sys
from dataclasses import replace
from datetime import datetime, timedelta, timezone
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from autonomous.environment.definitions import FreeFlyerConfig
from autonomous.evaluation.recorder import VECTOR_TELEMETRY_COLUMNS, FlightRunRecorder
from interface import run_config
from interface.group2 import perception_gate as gate_module
from interface.group2 import perception_gate_rule as rule
from interface.group2.perception_gated_controller import INPUT_PROVENANCE
from launchers import run_qualify
from qualify import capture, perception_gate_smoke, recipe, report, runs, slurm, u2_dataset
from qualify.baseline import BASELINE_PATH, HASHED_FILES, build_pointer, expected_hashes, load_baseline, sha256_of
from tests.helpers import perception_gate_spec, row

STEPS = 30  # flights in these tests are short; the recipe's step count is patched to match
SHORT_CADENCE = 10  # the gate smoke captures every 10 of those steps: three captures


# =============================================================================
# RECIPE AND BASELINE POINTER
# =============================================================================
def test_recipe_levels_and_abort_rule():
    assert recipe.level(1).tests and not recipe.level(1).cli and not recipe.level(1).flights
    assert recipe.level(2).cli and not recipe.level(2).flights
    three = recipe.level(3)
    assert [f.name for f in three.flights] == ["jwst-050", "simple-050", "jwst-062", "jwst-065", "jwst-075",
                                                "simple-075", "simple-096", "simple-107", "simple-136"]
    assert [f.name for f in three.smokes] == ["smoke-valves", "smoke-delays", "smoke-cw", "smoke-segment", "smoke-roman", "smoke-u2", "smoke-propellant-saver", "smoke-close-up", "smoke-jwst_eval", "smoke-stop-on-target", "smoke-perception-gate-ungated", "smoke-perception-gate"]
    evaluation = next(f for f in recipe.SMOKES if f.name == "smoke-jwst_eval")
    assert evaluation.scene == "jwst_eval" and recipe.SCENES["jwst_eval"]["group1_scene_mode"] == "jwst_eval"
    assert all(f.scene in recipe.GATE_SCENES for f in three.flights) and recipe.SMOKES[4].scene == "roman"
    assert recipe.SMOKES[3].survey_mode == "directional" and three.flights[0].survey_mode == "directional"
    full = recipe.level(3, full=True)
    assert len(full.flights) == 200 and len({f.name for f in full.flights}) == 200
    assert [s for s in range(50, 150) if recipe.abort_injected(s)] == list(range(54, 150, 5))
    assert sum(f.abort for f in full.flights) == 40
    with pytest.raises(ValueError):
        recipe.level(4)


def test_baseline_pointer_is_well_formed_and_covers_the_recipe():
    baseline = load_baseline()
    assert BASELINE_PATH.name == "baseline.json" and len(baseline["runs"]) == 200
    for flight in recipe.level(3).flights:
        expected = expected_hashes(baseline, flight.name)
        assert expected and set(expected) == set(HASHED_FILES), flight.name
    assert baseline["baseline"]["tag"] == "baseline-2026-10-20" and baseline["baseline"]["main"] == "8f0e083"


def test_load_baseline_rejects_a_malformed_pointer(tmp_path):
    bad = tmp_path / "baseline.json"
    bad.write_text(json.dumps({"schema": "wrong"}), encoding="utf-8")
    with pytest.raises(ValueError):
        load_baseline(bad)
    bad.write_text(json.dumps({"schema": "g3-qualification-baseline-v1", "baseline": {"tag": "t", "main": "m", "evidence": "e"},
                               "runs": {"jwst-050": {"telemetry_csv_sha256": "zz", "episodes_csv_sha256": "zz"}}}), encoding="utf-8")
    with pytest.raises(ValueError, match="SHA-256"):
        load_baseline(bad)


# =============================================================================
# RECORDED FLIGHTS
# =============================================================================
FAKE_U2_VALIDATOR = "import sys\nprint(\"PASS native.schema  ok\")\nprint(\"PASS=1 FAIL=0 SKIP=0\")\nsys.exit(0)\n"


def _patch_episode(path: Path, **fields) -> None:
    """Overwrite fields of the last episode row the way a real flight would have recorded them."""
    import csv
    with path.open(newline="") as handle:
        reader = csv.DictReader(handle); rows = list(reader); names = reader.fieldnames
    rows[-1].update(fields)
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=names); writer.writeheader(); writer.writerows(rows)


def _jwst_eval_pins() -> dict:
    """The pins a jwst_eval flight of this checkout records, as interface/isaac/isaac_scene_loader.py writes them."""
    from interface.group1.asset_baseline import published_scene_assets
    from interface.group1.group1_adapter import GROUP1_SCENE_FILES
    from interface.runtime_assets import published_assets_metadata

    return published_assets_metadata(published_scene_assets(GROUP1_SCENE_FILES["jwst_eval"]))


def fly(root: Path, *, seed: int, abort: bool = False, degraded: bool = False, stop_on_target: bool = False) -> Path:
    """Write a real recorder output: a short flight that reaches the coverage target (or not when degraded).

    ``stop_on_target`` ends it as the environment does under --stop-on-coverage-target: on the first row above the target.
    """
    # Bounded mode with an explicit budget, as the gate flights fly (CONTINUOUS=0, MAX_STEPS); the gate is not
    # applicable to continuous or incomplete runs.
    cfg = FreeFlyerConfig(standoff_m=15, keepout_m=10, continuous_inspection=False, episode_length_steps=STEPS)
    args = SimpleNamespace(out_dir=str(root), run_id=root.name, backend="test", gate_min_episodes=1,
                           abort_every=1 if abort else 0, controller="scripted", runtime_metadata={})
    recorder = FlightRunRecorder(args, cfg)
    recorder.begin_episode()
    for step in range(1, STEPS + 1):
        changes = {}
        if abort and 10 <= step <= 14:
            changes = {"phase": "abort", "abort_requested": True, "abort_id": 1, "abort_trigger_event": step == 10,
                       "abort_completed_event": step == 14, "abort_success": step == 14}
        coverage = min(0.99, step / STEPS * 1.1) if not degraded else min(0.5, step / STEPS)
        stop = stop_on_target and coverage > recipe.COVERAGE_TARGET
        if stop:
            changes.update(termination_reason="mission_success")
        elif step == STEPS:
            changes.update(time_out=True, termination_reason="timeout", episode_status="completed")
        recorder.append(row(step, episode_id=1, seed=seed, range_m=15.2, position_x_m=15.2, standoff_error_m=0.2,
                            coverage_fraction=coverage, unique_coverage_fraction=coverage, speed_mps=0.2, **changes))
        if stop:
            break
    recorder.end_episode()
    recorder.finish()
    return root


def _short_gate(cadence: int = SHORT_CADENCE, flight: recipe.Flight = recipe.GATE_SMOKE) -> recipe.Flight:
    """The gate smoke (or its ungated twin) at the tests' step budget and a cadence that fits it."""
    arguments = list(flight.extra_args)
    arguments[arguments.index("--group2-capture-every") + 1] = str(cadence)
    return replace(flight, extra_args=tuple(arguments), max_steps=STEPS)


@pytest.fixture
def short_recipe(monkeypatch):
    monkeypatch.setattr(recipe, "MAX_STEPS", STEPS)
    short = {flight.name: _short_gate(flight=flight) for flight in (recipe.GATE_SMOKE, recipe.GATE_TWIN)}
    monkeypatch.setattr(recipe, "SMOKES", tuple(short.get(f.name, f) for f in recipe.SMOKES))


def test_read_and_judge_a_nominal_flight_against_a_baseline(tmp_path, short_recipe):
    run_dir = fly(tmp_path / "jwst-050", seed=50)
    reading = runs.read_run(run_dir)
    assert reading.completed and reading.state == "completed" and reading.events == 0
    assert set(reading.hashes) == set(HASHED_FILES) and reading.source_table_entries > 0
    baseline = build_pointer(tmp_path, tag="t", main="m", evidence="e")
    flight = recipe.Flight("jwst-050", "jwst", 50)
    judgement = runs.judge_flight(reading, flight, baseline)
    assert judgement["green"] and judgement["byte_identical"] is True, judgement
    # A changed telemetry file is reported as a difference, even when the flight is green.
    (run_dir / "telemetry.csv").write_bytes((run_dir / "telemetry.csv").read_bytes() + b"\n")
    judgement = runs.judge_flight(runs.read_run(run_dir), flight, baseline)
    assert judgement["byte_identical"] is False and any("differs" in r for r in judgement["reasons"])
    # No baseline run for the name: not a failure of the flight, but recorded.
    judgement = runs.judge_flight(runs.read_run(run_dir), recipe.Flight("jwst-999", "jwst", 999), baseline)
    assert judgement["byte_identical"] is None


def test_degraded_abort_and_missing_runs_are_judged(tmp_path, short_recipe):
    degraded = runs.read_run(fly(tmp_path / "simple-075", seed=75, degraded=True))
    judgement = runs.judge_flight(degraded, recipe.Flight("simple-075", "simple", 75), None)
    assert not judgement["green"] and any("coverage" in r for r in judgement["reasons"])
    aborted = runs.read_run(fly(tmp_path / "jwst-054", seed=54, abort=True))
    assert runs.judge_flight(aborted, recipe.Flight("jwst-054", "jwst", 54, abort=True), None)["green"]
    assert not runs.judge_flight(aborted, recipe.Flight("jwst-054", "jwst", 54, abort=False), None)["green"]
    missing = runs.read_run(tmp_path / "nowhere")
    assert missing.state == "missing" and not runs.judge_flight(missing, recipe.Flight("x", "jwst", 1), None)["green"]


def test_smoke_judgement_reads_what_each_capability_claims(tmp_path, short_recipe, monkeypatch):
    reading = runs.read_run(fly(tmp_path / "smoke-cw", seed=50))
    cw = recipe.SMOKES[2]
    assert "drift.json missing" in " ".join(runs.judge_smoke(reading, cw)["reasons"])
    (tmp_path / "smoke-cw" / "drift.json").write_text(json.dumps({"target_class_met": True, "final_drift_m": 0.07}), encoding="utf-8")
    manifest = json.loads((tmp_path / "smoke-cw" / "manifest.json").read_text(encoding="utf-8"))
    manifest["mission"]["relative_motion_model"] = "cw"
    (tmp_path / "smoke-cw" / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    assert runs.judge_smoke(runs.read_run(tmp_path / "smoke-cw"), cw)["green"]
    valves = recipe.SMOKES[0]
    reading = runs.read_run(fly(tmp_path / "smoke-valves", seed=50))
    reasons = " ".join(runs.judge_smoke(reading, valves)["reasons"])
    assert "thruster_model" in reasons and "propellant" in reasons
    # A component smoke must record its actual mode and sample population, not directional proxy coverage.
    run_dir = fly(tmp_path / "smoke-segment", seed=50)
    reasons = " ".join(runs.judge_smoke(runs.read_run(run_dir), recipe.SMOKES[3])["reasons"])
    assert "inspection_mode" in reasons and "surface_samples.npz sample count" in reasons
    with_bar = recipe.Flight("smoke-bar", "jwst", 50, compare_with_baseline=False, survey_mode="regions")
    monkeypatch.setitem(recipe.SMOKE_EXPECTATIONS, "smoke-bar", {"coverage_at_least": 2.0})
    assert "coverage" in " ".join(runs.judge_smoke(runs.read_run(run_dir), with_bar)["reasons"])
    run_dir = fly(tmp_path / "smoke-roman", seed=50)
    assert "group1_scene_mode" in " ".join(runs.judge_smoke(runs.read_run(run_dir), recipe.SMOKES[4])["reasons"])
    run_dir = fly(tmp_path / "smoke-u2", seed=50)
    assert "u2_handoff.path missing" in " ".join(runs.judge_smoke(runs.read_run(run_dir), recipe.SMOKES[5])["reasons"])
    package = run_dir / "u2_handoff"; (package / "tools").mkdir(parents=True)
    manifest = json.loads((run_dir / "manifest.json").read_text()); manifest.setdefault("runtime", {})["u2_handoff"] = {"path": str(package), "status": "completed"}
    (run_dir / "manifest.json").write_text(json.dumps(manifest))
    assert "validator" in " ".join(runs.judge_smoke(runs.read_run(run_dir), recipe.SMOKES[5])["reasons"])   # no shipped tool
    tool = package / "tools" / "u2_native_validation.py"
    tool.write_text('import sys\nprint("FAIL native.finalized  a running file set is not a final handoff")\nprint("PASS=3 FAIL=1 SKIP=0")\nsys.exit(1)\n')
    reasons = " ".join(runs.judge_smoke(runs.read_run(run_dir), recipe.SMOKES[5])["reasons"])
    assert "native.finalized" in reasons and "FAIL=1" in reasons
    tool.write_text(FAKE_U2_VALIDATOR)
    reading = runs.read_run(run_dir)
    assert runs.judge_smoke(reading, recipe.SMOKES[5])["green"] and runs.summary_row(reading)["u2_validation"] == "PASS=1 FAIL=0 SKIP=0"
    close_up = next(f for f in recipe.SMOKES if f.name == "smoke-close-up")
    run_dir = fly(tmp_path / "smoke-close-up", seed=50)
    manifest = json.loads((run_dir / "manifest.json").read_text()); manifest["mission"]["close_up_trigger_step"] = 900
    (run_dir / "manifest.json").write_text(json.dumps(manifest))
    reasons = " ".join(runs.judge_smoke(runs.read_run(run_dir), close_up)["reasons"])
    assert "hover_completed_count" in reasons and "abort_completed_count" in reasons   # a flight that never closed up
    _patch_episode(run_dir / "episodes.csv", hover_completed_count="1", abort_completed_count="1", abort_success="True")
    assert runs.judge_smoke(runs.read_run(run_dir), close_up)["green"]
    # the evaluation scene must record this checkout's pin of the version its wrapper composes
    evaluation = next(f for f in recipe.SMOKES if f.name == "smoke-jwst_eval")
    run_dir = fly(tmp_path / "smoke-jwst_eval", seed=50)
    manifest = json.loads((run_dir / "manifest.json").read_text()); manifest.setdefault("scene", {})["group1_scene_mode"] = "jwst_eval"
    (run_dir / "manifest.json").write_text(json.dumps(manifest))
    assert "published_assets missing" in " ".join(runs.judge_smoke(runs.read_run(run_dir), evaluation)["reasons"])
    pins = _jwst_eval_pins()
    name = next(iter(pins["entries"]))
    other = {**pins, "entries": {name: {**pins["entries"][name], "manifest_sha256": "0" * 64}}}
    manifest["scene"]["source_contract"] = {"published_assets": other}
    (run_dir / "manifest.json").write_text(json.dumps(manifest))
    assert f"entries.{name}" in " ".join(runs.judge_smoke(runs.read_run(run_dir), evaluation)["reasons"])
    manifest["scene"]["source_contract"] = {"published_assets": pins}
    (run_dir / "manifest.json").write_text(json.dumps(manifest))
    assert runs.judge_smoke(runs.read_run(run_dir), evaluation)["green"]


def _stop_smoke(root: Path, **fly_options) -> Path:
    """The stop-on-target smoke as the launcher records it: the option in the manifest's mission."""
    run_dir = fly(root, seed=recipe.REACHABILITY_SEED, **fly_options)
    manifest = json.loads((run_dir / "manifest.json").read_text())
    manifest["mission"]["stop_on_coverage_target"] = True
    (run_dir / "manifest.json").write_text(json.dumps(manifest))
    return run_dir


def test_stop_on_target_smoke_ends_on_the_reference_flights_success_row(tmp_path, short_recipe):
    smoke = next(f for f in recipe.SMOKES if f.name == "smoke-stop-on-target")
    assert smoke.extra_args == ("--stop-on-coverage-target",) and smoke.seed == recipe.REACHABILITY_SEED
    assert recipe.SMOKE_EXPECTATIONS[smoke.name]["stop_on_target"]["reference"] == "jwst-050"
    runs_root = tmp_path / "runs"
    run_dir = _stop_smoke(runs_root / smoke.name, stop_on_target=True)
    reading = runs.read_run(run_dir)
    # without its reference the stop step is unjudged, which is red
    judgement = runs.judge_smoke(reading, smoke, runs_root=runs_root)
    assert not judgement["green"] and "reference flight jwst-050" in " ".join(judgement["reasons"])
    fly(runs_root / "jwst-050", seed=recipe.REACHABILITY_SEED)
    judgement = runs.judge_smoke(reading, smoke, runs_root=runs_root)
    assert judgement["green"], judgement["reasons"]
    record = judgement["stop_on_target"]
    assert reading.episode["termination_reason"] == "mission_success" and int(record["stop_step"]) < STEPS
    assert record["prefix"]["identical"] == int(record["stop_step"]) - 1 and record["stop_row_differing"] == []
    # a flight that flew the whole budget, or whose rows before the stop differ from the reference, is red
    full = runs.read_run(_stop_smoke(tmp_path / "full"))
    reasons = " ".join(runs.judge_smoke(full, smoke, runs_root=runs_root)["reasons"])
    assert "expected 'mission_success'" in reasons and "not below the" in reasons
    other = runs.read_run(_stop_smoke(tmp_path / "other", stop_on_target=True, abort=True))
    reasons = " ".join(runs.judge_smoke(other, smoke, runs_root=runs_root)["reasons"])
    assert "telemetry rows 1.." in reasons
    # the manifest must record the option
    manifest = json.loads((run_dir / "manifest.json").read_text())
    manifest["mission"]["stop_on_coverage_target"] = False
    (run_dir / "manifest.json").write_text(json.dumps(manifest))
    assert "stop_on_coverage_target" in " ".join(runs.judge_smoke(runs.read_run(run_dir), smoke, runs_root=runs_root)["reasons"])


# =============================================================================
# THE PERCEPTION-GATE SMOKE
# =============================================================================
J2_SPEC_SHA256 = "1f7b7aee846b28e4c91e90b1ac698dcc5399ffba7cdc12081e66a2cdede1a0b5"   # J2 r2p_20261027T182657Z_ca72d709 gate_spec.json
GATE_TREE_FILES = (*gate_module.MODULE_FILES, "autonomous/controllers/scripted_controller.py", recipe.GATE_SPEC)
PINNED_SPEC = json.loads((run_qualify.PROJECT_ROOT / recipe.GATE_SPEC).read_text(encoding="utf-8"))


def _sha(data: bytes) -> str:
    import hashlib
    return hashlib.sha256(data).hexdigest()


def _shadow_spec(root: Path, **changes) -> Path:
    """A test spec the preflight accepts as --gate-spec: shadow, with the pinned spec's calibration and theta."""
    fields = {"enforce": False, **{key: PINNED_SPEC[key] for key in perception_gate_smoke.CALIBRATION_FIELDS}, **changes}
    return perception_gate_spec(root, **fields)


def _gate_tree(tree: Path) -> Path:
    """A qualified tree holding what the gate judge hashes or parses: the gate modules, the Scripted law and G2_benchmark."""
    package = tree / "autonomous/src/jwst_code"
    sources = [*GATE_TREE_FILES, *(path.relative_to(run_qualify.PROJECT_ROOT).as_posix()
                                   for folder in gate_module.G2_CODE_FOLDERS
                                   for path in (run_qualify.PROJECT_ROOT / "G2_benchmark" / folder).glob("*.py"))]
    for relative in sources:
        target = package / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy(run_qualify.PROJECT_ROOT / relative, target)
    return tree


def _jsonl(path: Path, rows) -> None:
    path.write_text("".join(json.dumps(r, sort_keys=True) + "\n" for r in rows), encoding="utf-8")


def _edit_jsonl(path: Path, index: int, edit) -> None:
    """Change one row of a ledger in place, as a hand edit would."""
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
    edit(rows[index])
    _jsonl(path, rows)


def _assessment(run: Path, image: Path, stream: str, step: int, mask, spec: dict) -> dict:
    """One ledger assessment as PerceptionGate._assess records it, from a constructed mask and a real PNG."""
    from PIL import Image
    relative = Path(gate_module.MASKS_DIR) / "episode_1" / f"step_{step:08d}" / f"{stream}.png"
    (run / relative).parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(mask).save(run / relative, format="PNG", compress_level=spec["mask_png_compress"])
    counts = np.bincount(mask.reshape(-1), minlength=len(spec["model"]["classes"])).tolist()
    data = image.read_bytes()
    return {"stream": stream, "image_path": str(image), "image_sha256": _sha(data), "image_bytes": len(data),
            "width": int(mask.shape[1]), "height": int(mask.shape[0]), "class_px": counts, "pixels": int(mask.size),
            "mask_sha256": _sha(mask.tobytes()), "mask_file": relative.as_posix(),
            "mask_file_sha256": _sha((run / relative).read_bytes()),
            "target_fraction": rule.target_fraction(counts, spec["model"]["classes"], spec["target_families"]),
            "inference_s": 0.02}


def _write_capture(run: Path, *, steps: int, cadence: int, output_root: Path | None = None) -> Path:
    """Add to a fly() run what a visualized capturing flight writes: the archived episode and the manifest's capture blocks."""
    from PIL import Image
    storage = Path(output_root or run) / "group2/optionA/auto_capture" / run.name
    episode = storage / "episode_0001"
    at = datetime(2026, 10, 27, 19, 0, tzinfo=timezone.utc)
    captures = list(range(0, steps, cadence))
    for frame_id, step in enumerate(captures):
        folder = episode / f"step_{step:08d}"
        folder.mkdir(parents=True)
        Image.new("RGB", (4, 3), (step % 256, 10, 20)).save(folder / "rgb_rt.png")
        Image.new("RGB", (4, 3), (30, step % 256, 40)).save(folder / "rgb_pt.png")
        (folder / "frame.json").write_text(json.dumps({
            "frame_id": frame_id, "control_step": step, "captured_at": (at + timedelta(seconds=8 * frame_id)).isoformat(),
            "render_cost": {"realtime_s": 1.0, "pathtraced_s": 5.0},
            "realtime": {"rgb": f"step_{step:08d}/rgb_rt.png"}, "pathtraced": {"rgb": f"step_{step:08d}/rgb_pt.png"}}))
    (episode / "episode.json").write_text(json.dumps({"status": "completed", "pairs": len(captures)}))
    manifest = json.loads((run / "manifest.json").read_text())
    runtime = manifest.setdefault("runtime", {})
    runtime["group2_capture"] = {**(runtime.get("group2_capture") or {}), "image_storage_root": str(storage)}
    manifest["config"] = manifest.get("config") or {}
    manifest["config"]["capture"] = {**(manifest["config"].get("capture") or {}), "option": "optionA",
                                     "semantic_gt": False, "archive": True, "cadence_steps": cadence}
    (run / "manifest.json").write_text(json.dumps(manifest))
    return episode


def _write_gated_run(run: Path, token: str, *, steps: int, cadence: int, tree: Path, dwell: bool = True,
                     output_root: Path | None = None) -> Path:
    """Add to a fly() run what a gated shadow flight writes: the archive, the masks, both ledgers and the manifest blocks.

    ``token`` is the --perception-gate value (relative to the tree's package root or absolute); the policy rows are tied
    to the run's own telemetry, and ``dwell`` false gives masks that never reach theta.
    """
    package = tree / "autonomous/src/jwst_code"
    spec_path = (Path(token) if Path(token).is_absolute() else package / token).resolve()
    spec, digest = gate_module.load_spec(spec_path)
    model = spec["model"]
    episode = _write_capture(run, steps=steps, cadence=cadence, output_root=output_root)
    header = {
        "type": "header", "schema": gate_module.LEDGER_SCHEMA, "spec_path": str(spec_path), "spec_sha256": digest,
        "stream": "realtime", "image_key": "realtime_rgb", "counterfactual_key": "pathtraced_rgb",
        "enforce": spec["enforce"], "counterfactual": spec["counterfactual"], "theta": float(spec["theta"]),
        "max_dwell_captures": spec["max_dwell_captures"], "model_id": model["model_id"], "input_mode": model["input_mode"],
        "checkpoint_sha256": model["checkpoint_sha256"], "classes": dict(model["classes"]),
        "target_families": spec["target_families"], "excluded_families": spec["excluded_families"],
        "frameworks": {"python": "test"}, "device": {"type": "cpu", "name": "test", "total_memory_mib": None},
        "batch_size": 1, "precision": "fp32_tf32", "cudnn_deterministic": spec["cudnn_deterministic"],
        "g2_code_sha256": {f"{folder}/{path.name}": sha256_of(path) for folder in gate_module.G2_CODE_FOLDERS
                           for path in sorted((package / "G2_benchmark" / folder).glob("*.py"))},
        "module_sha256": {name: sha256_of(package / name) for name in gate_module.MODULE_FILES},
        "navigation_source": "truth", "decision_inputs": gate_module.DECISION_INPUTS,
        "ledger_path": str(run / gate_module.LEDGER_FILE), "masks_dir": str(run / gate_module.MASKS_DIR),
    }
    rich = np.ones((3, 4), np.uint8)               # mirror pixels: a view the gate dwells on
    rich[0, 0] = 0
    sparse = np.zeros((3, 4), np.uint8)            # background with two structure pixels: below theta
    sparse[0, :2] = 2
    rows, streak = [], 0
    for frame_id, step in enumerate(range(0, steps, cadence)):
        folder = episode / f"step_{step:08d}"
        mask = rich if dwell else sparse
        shadow = mask.copy()
        shadow[2, 3] = 9                           # the other renderer sees one inspector pixel more
        acting = _assessment(run, folder / "rgb_rt.png", "realtime", step, mask, spec)
        counterfactual = _assessment(run, folder / "rgb_pt.png", "pathtraced", step, shadow, spec)
        acting["decision"], after = rule.gate_decision(acting["target_fraction"], spec["theta"], streak,
                                                       spec["max_dwell_captures"])
        counterfactual["decision"] = rule.gate_decision(counterfactual["target_fraction"], spec["theta"], streak,
                                                        spec["max_dwell_captures"])[0]
        rows.append({"type": "capture", "episode_id": 1, "control_step": step, "frame_id": frame_id, "acting": acting,
                     "counterfactual": counterfactual, "theta": spec["theta"], "streak_before": streak,
                     "streak_after": after, "enforce": spec["enforce"], "cuda_max_reserved_mib": None})
        streak = after
    _jsonl(run / gate_module.LEDGER_FILE, [header, *rows])
    with (run / "telemetry.csv").open(newline="", encoding="utf-8") as handle:
        telemetry = {int(r["step"]): r for r in csv.DictReader(handle)}
    columns = dict(VECTOR_TELEMETRY_COLUMNS)["commanded_action"]
    law = perception_gate_smoke._law_inputs(tree)
    captures, policy, current = {r["control_step"]: r["acting"] for r in rows}, [], None
    for step in range(steps):
        current = captures.get(step, current)
        flags = [step >= 1 and telemetry[step]["phase"] == "inspect"]   # step 0 acts on the reset state
        overrides = [rule.override(flag, current["decision"], spec["enforce"]) for flag in flags]
        policy.append({"episode_id": 1, "step": step, "input_keys": law, "provenance": {k: INPUT_PROVENANCE for k in law},
                       "inspection_enabled_in": flags, "decision": current["decision"],
                       "evidence_step": step - step % cadence, "evidence_image_sha256": current["image_sha256"],
                       "enforce": spec["enforce"], "override": overrides,
                       "inspection_enabled_out": [f and not o for f, o in zip(flags, overrides)],
                       "action": [[float(telemetry[step + 1][c]) for c in columns]]})
    _jsonl(run / gate_module.POLICY_INPUTS_FILE, policy)
    manifest = json.loads((run / "manifest.json").read_text())
    runtime = manifest.setdefault("runtime", {})
    runtime["perception_gate"] = {**{k: v for k, v in header.items() if k != "type"},
                                  "policy_inputs_path": str(run.resolve() / gate_module.POLICY_INPUTS_FILE)}
    runtime["group2_capture"] = {**(runtime.get("group2_capture") or {}), "model_inference": True}
    manifest["arguments"] = {**(manifest.get("arguments") or {}), "perception_gate": token, "perception_stream": "realtime"}
    (run / "manifest.json").write_text(json.dumps(manifest))
    return run


def test_gate_smoke_recipe_and_submission(tmp_path):
    gate = recipe.GATE_SMOKE
    assert gate.extra_args == ("--viz", "kit", "--exit-after-flight", "--group2-capture-every", "50",
                               "--perception-gate", "qualify/perception_gate_spec.json", "--perception-stream", "realtime")
    assert recipe.SMOKES[-1] is gate and gate.images and not gate.compare_with_baseline and not gate.abort
    assert (gate.scene, gate.seed, gate.max_steps, gate.gpu_slices) == ("jwst", 50, 600, 4)
    assert perception_gate_smoke.gated(gate) and not any(perception_gate_smoke.gated(f) for f in recipe.SMOKES[:-1])
    wrapper = slurm.write_flight_wrapper(tmp_path / "flight.sbatch")
    argv, env = slurm.flight_job(wrapper, tmp_path, gate, tmp_path / "g", log_path=tmp_path / "l.log",
                                 partition="interactive", time_limit="01:00:00")
    assert "--gres=shard:4" in argv and env["MAX_STEPS"] == "600" and env["JWST_OUTPUT_ROOT"] == str(tmp_path / "g")
    assert env["EXTRA_ARGS"] == ("--viz kit --exit-after-flight --group2-capture-every 50 "
                                 "--perception-gate qualify/perception_gate_spec.json --perception-stream realtime")
    assert "U2_HANDOFF_ROOT" not in env and env["CONTINUOUS"] == "0" and env["SEED"] == "50"
    # A member's HEADLESS=1 would cancel the trailing --viz kit in AppLauncher; the job's environment overrides it.
    assert {key: env[key] for key in ("HEADLESS", "ENABLE_CAMERAS", "XR")} == {"HEADLESS": "0", "ENABLE_CAMERAS": "0", "XR": "0"}
    submitted = []
    with pytest.MonkeyPatch.context() as patch:
        patch.setenv("HEADLESS", "1")
        slurm.Slurm(execute=lambda argv, **kwargs: submitted.append(kwargs["env"])
                    or subprocess.CompletedProcess(argv, 0, "7\n", "")).submit(argv, env=env)
    assert submitted[0]["HEADLESS"] == "0"
    # The ungated twin is the same flight without the two gate flags, on the same slices, budget and image root.
    twin = recipe.GATE_TWIN
    assert recipe.SMOKES[-2] is twin and twin.extra_args == gate.extra_args[:5] == recipe.GATE_CAPTURE_ARGS
    assert (twin.scene, twin.seed, twin.max_steps, twin.gpu_slices, twin.images, twin.abort, twin.compare_with_baseline) == (
        gate.scene, gate.seed, gate.max_steps, gate.gpu_slices, gate.images, gate.abort, gate.compare_with_baseline)
    assert recipe.SMOKE_EXPECTATIONS[twin.name] == {"ungated_twin_of": gate.name}
    assert recipe.SMOKE_EXPECTATIONS[gate.name]["perception_gate"]["ungated_twin"] == twin.name
    argv_twin, env_twin = slurm.flight_job(wrapper, tmp_path, twin, tmp_path / "g", log_path=tmp_path / "l.log",
                                           partition="interactive", time_limit="01:00:00")
    assert argv_twin == [a.replace("smoke-perception-gate", twin.name) for a in argv]
    assert {**env_twin, "EXTRA_ARGS": env["EXTRA_ARGS"]} == env and env_twin["EXTRA_ARGS"] == " ".join(recipe.GATE_CAPTURE_ARGS)
    # Every other flight and smoke is submitted exactly as before: two slices, the gate budget, no image root, no new key.
    known = {*recipe.FLIGHT_ENVIRONMENT, "TREE", "SCENE_SOURCE", "SEED", "ABORT_EVERY", "OUT_DIR", "SURVEY_MODE",
             "EXTRA_ARGS", "U2_HANDOFF_ROOT", "GROUP1_SCENE_MODE"}
    for flight in (*recipe.level(3).flights, *recipe.SMOKES[:-2]):
        argv, env = slurm.flight_job(wrapper, tmp_path, flight, tmp_path / flight.name, log_path=tmp_path / "l.log",
                                     partition="interactive", time_limit="01:00:00")
        assert "--gres=shard:2" in argv and env["MAX_STEPS"] == "8000" and "JWST_OUTPUT_ROOT" not in env, flight.name
        assert set(env) <= known and (flight.max_steps, flight.gpu_slices, flight.images) == (None, None, False), flight.name


def test_pinned_gate_spec_is_the_j2_shadow_spec():
    path = run_qualify.PROJECT_ROOT / recipe.GATE_SPEC
    data = path.read_bytes()
    assert _sha(data) == J2_SPEC_SHA256
    spec, digest = gate_module.load_spec(path)
    assert digest == J2_SPEC_SHA256 and spec["enforce"] is False and spec["counterfactual"] is True
    assert perception_gate_smoke.SHA256_HEX.fullmatch(spec["calibration_sha256"])
    assert data == (json.dumps(spec, indent=2, sort_keys=True) + "\n").encode("utf-8")   # LF, as the harness writes it
    gate_module.check_class_table(spec)
    if not Path(spec["model"]["checkpoint"]).is_file():
        pytest.skip(f"Group 2 checkpoint {spec['model']['checkpoint']} is not readable here")
    gate_module.check_checkpoint(spec)


def test_law_inputs_are_the_scripted_act_arguments():
    import inspect
    pytest.importorskip("torch")
    from autonomous.controllers.scripted_controller import ScriptedFlightController

    expected = sorted(name for name in inspect.signature(ScriptedFlightController.act).parameters if name != "self")
    assert perception_gate_smoke._law_inputs(run_qualify.PROJECT_ROOT.parents[2]) == expected


REPO = run_qualify.PROJECT_ROOT.parents[2]


def _isaaclab_parser() -> bool:
    """True when Isaac Lab's AppLauncher imports here, so the launcher's real parser can be built."""
    try:
        import isaaclab.app  # noqa: F401
    except ImportError:
        return False
    return True


def test_launcher_arguments_are_what_the_real_wrapper_and_run_batch_pass(tmp_path):
    """Run the generated wrapper and the real sbatch/run_batch.sbatch with srun recording its argv; slurm agrees."""
    shims = tmp_path / "bin"
    shims.mkdir()
    (shims / "srun").write_text('#!/bin/bash\nprintf "%s\\n" "$@" > "$OUT_DIR/srun_argv.txt"\n'
                                'echo \'{"state": "completed"}\' > "$OUT_DIR/status.json"\n', encoding="utf-8")
    (shims / "nvidia-smi").write_text("#!/bin/bash\nexit 1\n", encoding="utf-8")
    for shim in shims.iterdir():
        shim.chmod(0o755)
    isaaclab = tmp_path / "isaaclab"
    (isaaclab / "env_isaaclab/bin").mkdir(parents=True)
    (isaaclab / "env_isaaclab/bin/activate").write_text("# the activate run_batch.sbatch sources\n", encoding="utf-8")
    wrapper = slurm.write_flight_wrapper(tmp_path / "flight.sbatch")
    outside = {"BC_WORKFLOW_REQUEST", "POLICY_CHECKPOINT", "PPO_CHECKPOINT", "GROUP2_OPTION", "TARGET_USD", "SCENE_USD",
               "GROUP2_STORAGE_ROOT", "GROUP2_RETENTION_ROOT", "DISPLAY_SPEED", "CONTROLLER", "OBSERVATION_SOURCE",
               "GROUP1_SCENE_USD", "RUN_ID"}
    simple = recipe.Flight("simple-054", "simple", 54, abort=True)
    for flight in (recipe.GATE_SMOKE, simple, recipe.SMOKES[5]):
        out = tmp_path / flight.name
        argv, env = slurm.flight_job(wrapper, REPO, flight, out, log_path=tmp_path / "l.log",
                                     partition="interactive", time_limit="01:00:00")
        environ = {**{k: v for k, v in os.environ.items() if k not in outside}, **env,
                   "PATH": f"{shims}:{os.environ['PATH']}", "ISAACLAB_ROOT": str(isaaclab), "RUN_ID": f"run_{flight.seed}",
                   "SLURM_JOB_ID": "77", "SLURM_JOB_PARTITION": "interactive", "SLURM_JOB_QOS": "normal"}
        completed = subprocess.run(["bash", str(wrapper)], env=environ, capture_output=True, text=True, timeout=120)
        assert completed.returncode == 0, completed.stdout + completed.stderr
        recorded = (out / "srun_argv.txt").read_text(encoding="utf-8").splitlines()
        assert recorded[:5] == ["python", "-u", "-B", "-m", "launchers.run_autonomous"], recorded
        assert slurm.launcher_arguments(environ, run_id="unused") == recorded[5:], flight.name
        # The flight's own tokens come last: the gate smoke's --viz kit follows the wrapper's --viz none.
        assert recorded[5:9] == ["--livestream", "0", "--viz", "none"]
        assert recorded[len(recorded) - len(flight.extra_args):] == list(flight.extra_args), flight.name
    with pytest.raises(ValueError, match="BC workflow"):
        slurm.launcher_arguments({**environ, "BC_WORKFLOW_REQUEST": "x"}, run_id="r")


def test_gate_preflight_runs_the_launchers_own_settings_checks(tmp_path, monkeypatch):
    """The gate smoke's job arguments through run_autonomous's parser with Isaac Lab's real AppLauncher arguments."""
    pytest.importorskip("isaaclab.app", reason="the launcher's parser needs Isaac Lab's AppLauncher arguments")
    from isaaclab.app import AppLauncher
    from launchers import run_autonomous

    for name in ("GROUP2_OPTION", "CONTROLLER", "OBSERVATION_SOURCE", "BC_WORKFLOW_REQUEST"):
        monkeypatch.delenv(name, raising=False)
    gate = perception_gate_smoke.prepare(recipe.GATE_SMOKE, REPO, override=_shadow_spec(tmp_path / "spec"))
    assert gate["refusal"] is None
    flight = perception_gate_smoke.with_spec(recipe.GATE_SMOKE, gate["token"])
    out = tmp_path / "runs" / flight.directory
    assert perception_gate_smoke.launcher_refusal(flight, REPO, gate, out) is None
    # D-jwei-058's premise on the real parser: the trailing --viz kit wins over the wrapper's --viz none.
    parser = run_autonomous.build_parser()
    AppLauncher.add_app_launcher_args(parser)
    environment = {**os.environ, **slurm.flight_environment(REPO, flight, out)}
    args = parser.parse_args(slurm.launcher_arguments(environment, run_id="r"))
    assert args.visualizer == ["kit"] and args.livestream == 0 and args.exit_after_flight is True
    assert args.max_steps == recipe.GATE_STEPS and args.perception_stream == recipe.GATE_STREAM
    # Without the trailing --viz kit the wrapper's flight never captures, and the launcher refuses it.
    arguments = list(flight.extra_args)
    headless = replace(flight, extra_args=tuple(arguments[2:]))
    assert "needs automatic capture" in perception_gate_smoke.launcher_refusal(headless, REPO, gate, out)
    # A member's exported GROUP2_OPTION reaches the job through sbatch; the preflight reads the same environment.
    monkeypatch.setenv("GROUP2_OPTION", "both")
    assert "needs capture.option 'optionA'" in perception_gate_smoke.launcher_refusal(flight, REPO, gate, out)
    monkeypatch.delenv("GROUP2_OPTION")
    # A folder that already holds a ledger is refused, as the launcher refuses it once the run id fixes the folder.
    out.mkdir(parents=True)
    (out / gate_module.LEDGER_FILE).write_text("{}\n", encoding="utf-8")
    assert "already holds" in perception_gate_smoke.launcher_refusal(flight, REPO, gate, out)


def test_launcher_exit_refusal_reads_the_flight_log(tmp_path):
    log = tmp_path / "smoke-perception-gate.log"
    log.write_text("Autonomous Isaac/PhysX output: x\nusage: run_autonomous.py [-h]\n"
                   "run_autonomous.py: error: --perception-gate needs capture.option 'optionA', detected 'both'\n", encoding="utf-8")
    refusal = perception_gate_smoke.launcher_exit_refusal({"launcher_exit": 2, "state": "missing"}, log)
    assert refusal == ("the launcher refused the flight (exit 2, no status.json): run_autonomous.py: error: "
                       "--perception-gate needs capture.option 'optionA', detected 'both'")
    for measure in (None, {"launcher_exit": 134, "state": "missing"}, {"launcher_exit": 2, "state": "completed"},
                    {"launcher_exit": 0, "state": "missing"}):
        assert perception_gate_smoke.launcher_exit_refusal(measure, log) is None, measure
    assert "no log at" in perception_gate_smoke.launcher_exit_refusal({"launcher_exit": 2, "state": "missing"}, tmp_path / "x")


def test_gate_smoke_preflight_refuses_before_submission(tmp_path):
    tree = _gate_tree(tmp_path / "tree")
    flight = recipe.GATE_SMOKE
    refused = perception_gate_smoke.prepare(flight, tree, override=perception_gate_spec(tmp_path / "enforced"))
    assert "shadow spec" in refused["refusal"] and refused["spec"] is None and refused["enforce"] is True
    good = _shadow_spec(tmp_path / "good")
    accepted = perception_gate_smoke.prepare(flight, tree, override=good)
    assert accepted["refusal"] is None and accepted["token"] == str(good.resolve()) and accepted["path"] == str(good.resolve())
    assert accepted["sha256"] == _sha(good.read_bytes()) and accepted["calibration_sha256"] == PINNED_SPEC["calibration_sha256"]
    record = perception_gate_smoke.refused_record(refused)
    assert record["job_id"] is None and record["summary"]["state"] == "refused" and not record["judgement"]["green"]
    assert record["judgement"]["reasons"][0].startswith("refused before submission: ")
    status = {"levels": {"smokes": {"runs": {flight.name: record}}}}
    assert report.verdict(status)[0] == "RED"
    # Without an override the tree's own pinned file is read: absent from an empty tree.
    pinned = perception_gate_smoke.prepare(flight, tmp_path / "empty")
    assert pinned["token"] == recipe.GATE_SPEC and "no spec file" in pinned["refusal"]
    assert "no spec file" in perception_gate_smoke.prepare(flight, tree, override=tmp_path / "absent.json")["refusal"]
    moved = _shadow_spec(tmp_path / "moved")
    (tmp_path / "moved" / "checkpoint.pt").write_bytes(b"another file")
    assert "hashes to" in perception_gate_smoke.prepare(flight, tree, override=moved)["refusal"]
    uncalibrated = perception_gate_spec(tmp_path / "uncalibrated", enforce=False)
    assert "names no calibration" in perception_gate_smoke.prepare(flight, tree, override=uncalibrated)["refusal"]
    # A hand-set theta under any well-formed hash is not a calibrated spec: an override flies the pinned calibration only.
    hand_set = _shadow_spec(tmp_path / "hand_set", theta=0.5, calibration_sha256="a" * 64)
    refusal = perception_gate_smoke.prepare(flight, tree, override=hand_set)["refusal"]
    assert "calibration_sha256 'aaaa" in refusal and "theta 0.5" in refusal and "pinned calibration" in refusal, refusal
    assert "theta 0.5 differ" in perception_gate_smoke.prepare(flight, tree, override=_shadow_spec(tmp_path / "theta", theta=0.5))["refusal"]
    assert "pinned spec to compare" in perception_gate_smoke.prepare(flight, tmp_path / "empty", override=good)["refusal"]
    # Paths the wrapper would split or flight_job would refuse after the other jobs were submitted.
    for folder in ("with space", "q'dir", 'd"q'):
        refusal = perception_gate_smoke.prepare(flight, tree, override=_shadow_spec(tmp_path / folder))["refusal"]
        assert "whitespace or a quote" in refusal and "EXTRA_ARGS" in refusal, (folder, refusal)
    # A value of the wrong type is a refusal, never a traceback out of the driver.
    for name, change in (("classes_list", {"model": {**json.loads(good.read_text())["model"], "classes": ["background"]}}),
                         ("targets_int", {"target_families": 5})):
        refusal = perception_gate_smoke.prepare(flight, tree, override=_shadow_spec(tmp_path / name, **change))["refusal"]
        assert refusal and "is malformed" in refusal, (name, refusal)
    swapped = perception_gate_smoke.with_spec(flight, "/elsewhere/spec.json")
    assert swapped.extra_args[swapped.extra_args.index("--perception-gate") + 1] == "/elsewhere/spec.json"
    assert swapped.max_steps == flight.max_steps and swapped.extra_args[:5] == flight.extra_args[:5]


def test_gate_smoke_judge_replays_its_own_ledgers(tmp_path, short_recipe):
    tree = _gate_tree(tmp_path / "tree")
    spec = _shadow_spec(tmp_path / "spec")
    flight, twin_flight = _short_gate(), _short_gate(flight=recipe.GATE_TWIN)
    gate = perception_gate_smoke.prepare(flight, tree, override=spec)
    assert gate["refusal"] is None

    def make(name: str, *, dwell: bool = True) -> Path:
        twin = fly(tmp_path / name / twin_flight.name, seed=50)
        _write_capture(twin, steps=STEPS, cadence=SHORT_CADENCE)
        run = fly(tmp_path / name / flight.name, seed=50)
        return _write_gated_run(run, gate["token"], steps=STEPS, cadence=SHORT_CADENCE, tree=tree, dwell=dwell)

    def judge(run: Path, gate_record=gate, **kwargs) -> dict:
        return runs.judge_smoke(runs.read_run(run), flight, tree=tree, gate=gate_record,
                                **{"runs_root": run.parent, **kwargs})

    green = judge(make("green"))
    assert green["green"], green["reasons"]
    record = green["perception_gate"]
    assert (record["captures"], record["masks"], record["policy_rows"]) == (3, 6, STEPS)
    assert record["decisions"] == {"dwell": 2, "proceed_forced": 1} and record["would_override_rows"] == 19
    assert record["decision_agreement"] == {"agree": 3, "compared": 3} and "prefix_vs_reference" not in record
    assert record["ungated_twin"]["differing"] == [] and record["ungated_twin"]["telemetry"]["identical"] == STEPS
    # The twin is judged as a reference: it flew ungated and archived the same captures.
    twin_judgement = runs.judge_smoke(runs.read_run(tmp_path / "green" / twin_flight.name), twin_flight)
    assert twin_judgement["green"], twin_judgement["reasons"]
    assert twin_judgement["ungated_twin"]["archive"]["pairs"] == 3
    # The session's headless flight of the same scene and seed is compared row by row and reported, never judged.
    fly(tmp_path / "green" / "jwst-050", seed=50)
    prefix = judge(tmp_path / "green" / flight.name)["perception_gate"]["prefix_vs_reference"]
    assert prefix["header_equal"] and prefix["compared"] == STEPS - 1 and prefix["identical"] == STEPS - 1

    def drop(path: Path, index: int) -> None:
        rows = path.read_text(encoding="utf-8").splitlines(keepends=True)
        path.write_text("".join(rows[:index] + rows[index + 1:]), encoding="utf-8")

    def duplicate_last(path: Path) -> None:
        rows = path.read_text(encoding="utf-8").splitlines(keepends=True)
        path.write_text("".join(rows + rows[-1:]), encoding="utf-8")

    def without_gate_block(run: Path) -> None:
        manifest = json.loads((run / "manifest.json").read_text())
        del manifest["runtime"]["perception_gate"]
        (run / "manifest.json").write_text(json.dumps(manifest))

    def steered(run: Path) -> None:
        # The wrapper or the gate's presence moved the vehicle: one commanded action differs from the ungated flight's.
        import io
        path = run / "telemetry.csv"
        lines = path.read_bytes().decode("utf-8").splitlines(keepends=True)   # the recorder's own line endings
        names, cells = next(csv.reader([lines[0]])), next(csv.reader([lines[6]]))   # line 6 is step 6
        index = names.index(dict(VECTOR_TELEMETRY_COLUMNS)["commanded_action"][0])
        cells[index] = repr(float(cells[index]) + 1.0)
        buffer = io.StringIO()
        csv.writer(buffer, lineterminator=lines[6][len(lines[6].rstrip("\r\n")):]).writerow(cells)
        lines[6] = buffer.getvalue()
        path.write_bytes("".join(lines).encode("utf-8"))

    # Each defect alone is RED with a reason that names it.
    defects = {
        "ledger": (lambda run: (run / gate_module.LEDGER_FILE).unlink(), "perception_gate.jsonl missing"),
        "image": (lambda run: _flip(next(run.rglob("step_00000010/rgb_rt.png"))),
                  "the acting (realtime) image is not the flight's own archived image at step(s) 10"),
        "counterfactual": (lambda run: _flip(next(run.rglob("step_00000010/rgb_pt.png"))),
                           "the counterfactual (pathtraced) image is not the flight's own archived image at step(s) 10"),
        "mask": (lambda run: _flip(run / gate_module.MASKS_DIR / "episode_1/step_00000020/pathtraced.png"),
                 "a mask does not decode to its recorded hash and class pixels at step(s) 20/pathtraced"),
        "decision": (lambda run: _edit_jsonl(run / gate_module.LEDGER_FILE, 2,
                                             lambda r: r["acting"].update(decision="dwell")),
                     "the recorded decision does not replay through the base rule at step(s) 10"),
        "capture_dropped": (lambda run: drop(run / gate_module.LEDGER_FILE, 2),
                            "2 ledger capture rows at steps [0, 20], expected 3 (episode 1, steps [0, 10, 20] ... every 10, "
                            "frame ids 0..2)"),
        "capture_extra": (lambda run: duplicate_last(run / gate_module.LEDGER_FILE),
                          "4 ledger capture rows at steps [0, 10, 20, 20], expected 3 (episode 1, steps [0, 10, 20] ... "
                          "every 10, frame ids 0..2)"),
        "policy_dropped": (lambda run: drop(run / gate_module.POLICY_INPUTS_FILE, STEPS - 1),
                           f"policy_inputs.jsonl holds {STEPS - 1} rows, expected episode 1 steps 0..{STEPS - 1}"),
        "policy_missing": (lambda run: (run / gate_module.POLICY_INPUTS_FILE).unlink(), "policy_inputs.jsonl missing"),
        "manifest_block": (without_gate_block, "manifest runtime.perception_gate missing"),
        "override": (lambda run: _edit_jsonl(run / gate_module.POLICY_INPUTS_FILE, 5, lambda r: r.update(override=[True])),
                     "the policy row's override does not follow the rule at step(s) 5"),
        "action": (lambda run: _edit_jsonl(run / gate_module.POLICY_INPUTS_FILE, 7,
                                           lambda r: r.update(action=[[1.0, 0.0, 0.0, 0.0, 0.0, 0.0]])),
                   "the policy row's action is not the telemetry's commanded action of the next row at step(s) 7"),
        "label": (lambda run: (run / "group2" / "semantic_segmentation.png").write_bytes(b"label"),
                  "label files reachable in the run: ['group2/semantic_segmentation.png']"),
        "steps": (lambda run: _patch_episode(run / "episodes.csv", steps="29"), f"steps 29 != {STEPS}"),
        "twin_missing": (lambda run: shutil.rmtree(run.parent / twin_flight.name),
                         f"the ungated twin {twin_flight.name} left no telemetry.csv and episodes.csv in this session; the "
                         "shadow flight's equality with the ungated flight is unjudged"),
    }
    for name, (edit, reason) in defects.items():
        run = make(name)
        edit(run)
        judgement = judge(run)
        assert not judgement["green"] and reason in judgement["reasons"], (name, judgement["reasons"])
    # The self-consistency checks cannot see a trajectory the wrapper changed: the ungated twin can (review finding 1).
    run = make("steered")
    steered(run)
    _write_policy_actions_from_telemetry(run)
    judgement = judge(run)
    assert not judgement["green"] and len(judgement["reasons"]) == 1, judgement["reasons"]
    assert judgement["reasons"][0].startswith(f"telemetry.csv differs from the ungated twin {twin_flight.name}'s (telemetry "
                                              "first differs at step 6 in 1 column(s)"), judgement["reasons"]
    assert judgement["perception_gate"]["ungated_twin"]["telemetry"]["identical"] == STEPS - 1
    other = judge(make("other_spec"), {**gate, "sha256": "f" * 64})
    assert any(r.startswith("ledger header spec_sha256 = ") for r in other["reasons"]), other["reasons"]
    vacuous = judge(make("vacuous", dwell=False))
    assert not vacuous["green"] and any("the shadow equality is vacuous" in r for r in vacuous["reasons"])
    assert vacuous["perception_gate"]["would_override_rows"] == 0
    assert judge(make("unaccepted"), None)["reasons"] == ["gate spec not accepted"]
    assert not judge(tmp_path / "nowhere")["green"]
    # A twin that flew gated, or never captured, is no reference.
    twin = tmp_path / "green" / twin_flight.name
    (twin / gate_module.LEDGER_FILE).write_text("{}\n", encoding="utf-8")
    assert "perception_gate.jsonl present: the ungated twin flew gated" in runs.judge_smoke(runs.read_run(twin), twin_flight)["reasons"]
    bare = fly(tmp_path / "bare" / twin_flight.name, seed=50)
    assert any("image_storage_root None is not inside the run" in r
               for r in runs.judge_smoke(runs.read_run(bare), twin_flight)["reasons"])


GATE_SESSION = os.environ.get("QUALIFY_TEST_GATE_SESSION", "")   # a level 3 session folder of this head, in scratch


def test_gate_smoke_judges_a_real_session_unpatched():
    """A real smoke-perception-gate and its twin, as the launcher wrote them, pass the judge with nothing replaced.

    Every gated run above is hand-built; this one proves the in-run image layout (group2/optionA/auto_capture/<run id>
    under the run's own JWST_OUTPUT_ROOT) and the image paths the ledger records are accepted by the real checks.
    """
    if not GATE_SESSION:
        pytest.skip("QUALIFY_TEST_GATE_SESSION is unset: no level 3 session with smoke-perception-gate has been flown yet")
    session = Path(GATE_SESSION)
    runs_root = session / "runs" if (session / "runs").is_dir() else session
    run = runs_root / recipe.GATE_SMOKE.directory
    token = json.loads((run / "manifest.json").read_text(encoding="utf-8"))["arguments"]["perception_gate"]
    gate = perception_gate_smoke.prepare(recipe.GATE_SMOKE, REPO, override=token if Path(token).is_absolute() else None)
    assert gate["refusal"] is None, gate["refusal"]
    flight = perception_gate_smoke.with_spec(recipe.GATE_SMOKE, gate["token"])
    judgement = runs.judge_smoke(runs.read_run(run), flight, tree=REPO, gate=gate, runs_root=runs_root)
    assert judgement["green"], judgement["reasons"]
    assert judgement["perception_gate"]["captures"] == recipe.GATE_STEPS // recipe.GATE_CADENCE
    twin = runs.judge_smoke(runs.read_run(runs_root / recipe.GATE_TWIN.directory), recipe.GATE_TWIN)
    assert twin["green"], twin["reasons"]


def _write_policy_actions_from_telemetry(run: Path) -> None:
    """Re-tie every policy row's action to the run's own telemetry, as a wrapper that logs what it commanded would."""
    with (run / "telemetry.csv").open(newline="", encoding="utf-8") as handle:
        telemetry = {int(r["step"]): r for r in csv.DictReader(handle)}
    columns = dict(VECTOR_TELEMETRY_COLUMNS)["commanded_action"]
    path = run / gate_module.POLICY_INPUTS_FILE
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
    for row in rows:
        row["action"] = [[float(telemetry[row["step"] + 1][c]) for c in columns]]
    _jsonl(path, rows)


def _flip(path: Path) -> None:
    """Change the last byte of a file, as a corrupted or replaced artifact would."""
    data = bytearray(path.read_bytes())
    data[-1] ^= 0xFF
    path.write_bytes(bytes(data))


# =============================================================================
# SLURM COMMANDS AND PLANS
# =============================================================================
def test_flight_job_sends_scene_mode_only_for_group1_and_quotes_extra_arguments(tmp_path):
    wrapper = slurm.write_flight_wrapper(tmp_path / "flight.sbatch")
    text = wrapper.read_text()
    assert "run_batch.sbatch" in text and '--set "survey_mode=\\"${SURVEY_MODE}\\""' in text   # two tokens, mode from the environment
    jwst = recipe.Flight("jwst-050", "jwst", 50)
    argv, env = slurm.flight_job(wrapper, tmp_path, jwst, tmp_path / "jwst-050", log_path=tmp_path / "l.log",
                                 partition="interactive", time_limit="01:00:00")
    assert env["GROUP1_SCENE_MODE"] == "jwst" and env["SCENE_SOURCE"] == "group1" and env["ABORT_EVERY"] == "0"
    assert env["SURVEY_MODE"] == "directional"
    _, env_r = slurm.flight_job(wrapper, tmp_path, recipe.SMOKES[3], tmp_path / "r", log_path=tmp_path / "l.log",
                                partition="interactive", time_limit="01:00:00")
    assert env_r["SURVEY_MODE"] == "directional" and env_r["GROUP1_SCENE_MODE"] == "jwst"
    _, env_roman = slurm.flight_job(wrapper, tmp_path, recipe.SMOKES[4], tmp_path / "ro", log_path=tmp_path / "l.log",
                                    partition="interactive", time_limit="01:00:00")
    assert env_roman["GROUP1_SCENE_MODE"] == "roman" and env_roman["SCENE_SOURCE"] == "group1"
    assert "U2_HANDOFF_ROOT" not in env and "U2_HANDOFF_ROOT" not in env_roman
    _, env_u2 = slurm.flight_job(wrapper, tmp_path, recipe.SMOKES[5], tmp_path / "u2", log_path=tmp_path / "l.log",
                                 partition="interactive", time_limit="01:00:00")
    assert env_u2["U2_HANDOFF_ROOT"] == str(tmp_path / "u2" / "u2_handoff") and env_u2["EXTRA_ARGS"] == "--u2-handoff"
    assert env["CONTINUOUS"] == "0" and env["MAX_STEPS"] == str(recipe.MAX_STEPS) and "--comment" not in " ".join(argv)
    assert "--open-mode=append" in argv   # a requeued flight's second attempt is logged after its first
    simple = recipe.Flight("simple-054", "simple", 54, abort=True)
    argv, env = slurm.flight_job(wrapper, tmp_path, simple, tmp_path / "simple-054", log_path=tmp_path / "l.log",
                                 partition="batch", time_limit="04:00:00", comment="gpu_plan:v1 x")
    assert "GROUP1_SCENE_MODE" not in env and env["ABORT_EVERY"] == "1" and "--comment=gpu_plan:v1 x" in argv
    smoke = recipe.SMOKES[2]
    _, env = slurm.flight_job(wrapper, tmp_path, smoke, tmp_path / "s", log_path=tmp_path / "l.log",
                              partition="interactive", time_limit="01:00:00")
    assert env["EXTRA_ARGS"] == "--relative-motion cw --cw-orbit-period-s 5554"


def test_generated_wrapper_hands_the_launcher_the_exact_tokens(tmp_path):
    """Run the real generated wrapper with a fake run_batch.sbatch that records its argument list."""
    tree = tmp_path / "tree"
    package = tree / "autonomous/src/jwst_code"
    (package / "sbatch").mkdir(parents=True)
    fake = package / "sbatch" / "run_batch.sbatch"
    fake.write_text('#!/bin/bash\nprintf "%s\\n" "$@" > "$OUT_DIR/args.txt"\n'
                    'mkdir -p "$OUT_DIR"; printf "%s\\n" "$@" > "$OUT_DIR/args.txt"\n'
                    'echo \'{"state": "completed"}\' > "$OUT_DIR/status.json"\n', encoding="utf-8")
    subprocess.run(["git", "init", "-q", str(tree)], check=True)
    wrapper = slurm.write_flight_wrapper(tmp_path / "flight.sbatch")
    flight = recipe.SMOKES[1]   # delays: two flags with values
    # a requeued test job carries SLURM_RESTART_COUNT, which the first three wrapper runs must not inherit
    inherited = {key: value for key, value in os.environ.items() if key != "SLURM_RESTART_COUNT"}
    argv, env = slurm.flight_job(wrapper, tree, flight, tmp_path / "out", log_path=tmp_path / "l.log",
                                 partition="interactive", time_limit="01:00:00")
    env = {**inherited, **env, "PATH": f"{tmp_path / 'bin'}:{os.environ['PATH']}"}
    (tmp_path / "bin").mkdir(); (tmp_path / "bin" / "nvidia-smi").write_text("#!/bin/bash\nexit 1\n"); (tmp_path / "bin" / "nvidia-smi").chmod(0o755)
    completed = subprocess.run(["bash", str(wrapper)], env=env, capture_output=True, text=True, timeout=60)
    assert completed.returncode == 0, completed.stdout + completed.stderr
    tokens = (tmp_path / "out" / "args.txt").read_text().splitlines()
    assert tokens == ["--set", 'survey_mode="directional"', "--observation-delay-steps", "2", "--command-delay-steps", "5"], tokens
    # The regions smoke: the same wrapper, a different survey mode from the environment.
    argv, env = slurm.flight_job(wrapper, tree, recipe.SMOKES[3], tmp_path / "out2", log_path=tmp_path / "l2.log",
                                 partition="interactive", time_limit="01:00:00")
    env = {**inherited, **env, "PATH": f"{tmp_path / 'bin'}:{os.environ['PATH']}"}
    assert subprocess.run(["bash", str(wrapper)], env=env, capture_output=True, text=True, timeout=60).returncode == 0
    assert (tmp_path / "out2" / "args.txt").read_text().splitlines() == ["--set", 'survey_mode="directional"', *recipe.SMOKES[3].extra_args]
    # The gate smoke: its trailing --viz kit comes after the wrapper's --viz none, so the launcher keeps it.
    argv, env = slurm.flight_job(wrapper, tree, recipe.GATE_SMOKE, tmp_path / "gate", log_path=tmp_path / "lg.log",
                                 partition="interactive", time_limit="01:00:00")
    env = {**inherited, **env, "PATH": f"{tmp_path / 'bin'}:{os.environ['PATH']}"}
    assert subprocess.run(["bash", str(wrapper)], env=env, capture_output=True, text=True, timeout=60).returncode == 0
    assert (tmp_path / "gate" / "args.txt").read_text().splitlines() == ["--set", 'survey_mode="directional"', *recipe.GATE_SMOKE.extra_args]
    measure = json.loads((tmp_path / "out" / "qualify_measure.json").read_text())
    assert measure["state"] == "completed" and measure["launcher_exit"] == 0 and measure["restarts"] == 0
    # A requeued job (SLURM_RESTART_COUNT set) finds its first attempt's files and starts in an empty directory.
    stale = tmp_path / "out3"
    (stale / "u2_handoff").mkdir(parents=True)
    (stale / "telemetry.jsonl").write_text("first attempt\n", encoding="utf-8")
    argv, env = slurm.flight_job(wrapper, tree, flight, stale, log_path=tmp_path / "l3.log",
                                 partition="batch", time_limit="01:00:00")
    env = {**dict(os.environ), **env, "PATH": f"{tmp_path / 'bin'}:{os.environ['PATH']}",
           "SLURM_RESTART_COUNT": "1", "SLURM_JOB_ID": "77"}
    completed = subprocess.run(["bash", str(wrapper)], env=env, capture_output=True, text=True, timeout=60)
    assert completed.returncode == 0 and "restart 1 of job 77: clearing" in completed.stdout, completed.stdout + completed.stderr
    assert not (stale / "telemetry.jsonl").exists() and not (stale / "u2_handoff").exists()
    assert (stale / "args.txt").read_text().splitlines()[:2] == ["--set", 'survey_mode="directional"']
    assert json.loads((stale / "qualify_measure.json").read_text())["restarts"] == 1


def test_plan_names_its_sources_and_refuses_unmeasured_numbers(tmp_path):
    plan = slurm.write_plan(tmp_path / "plan.json", scene="jwst", wall_s=92, vram_mib=666, source_job="11509")
    assert plan["gres_shards"] == 2 and plan["expected_wall_s"]["value"] == 112
    assert "11509" in plan["single_worker_profile"]["unit_wall_s"]["source"]
    assert json.loads((tmp_path / "plan.json").read_text())["per_worker_vram_mib"]["value"] == 666
    with pytest.raises(ValueError):
        slurm.write_plan(tmp_path / "bad.json", scene="jwst", wall_s=0, vram_mib=666, source_job="x")


def test_tests_job_runs_pytest_from_the_tree_on_the_cpu_lane(tmp_path, monkeypatch):
    # The default lane, whatever the shell running this suite exports (a qualification run that sets
    # JWST_QUALIFY_TESTS_PARTITION hands it to its own tests job; chain18 of 2026-11-04 failed here on that).
    monkeypatch.delenv("JWST_QUALIFY_TESTS_PARTITION", raising=False)
    argv = slurm.tests_job_argv(tmp_path, tmp_path / "tests.log")
    assert argv[:4] == ["sbatch", "--parsable", "-p", "cpu"] and "python -B -m pytest" in argv[-1]
    assert str(tmp_path / "autonomous/src/jwst_code") in argv[-1]


def test_cli_answers_are_judged():
    from qualify.cli_check import check_answer
    assert check_answer("capabilities", {"can_launch": True}) is None and check_answer("capabilities", "text")
    assert check_answer("dry-run-scripted-headless", {"config": run_config.defaults()}) is None
    assert check_answer("dry-run-scripted-headless", {"config": {"schema": "unknown-version", "controller": "scripted"}})
    assert check_answer("list", []) is None and check_answer("list", {})


def test_cli_qualification_accepts_current_resolved_defaults_and_rejects_wrong_policy():
    from qualify.cli_check import check_answer
    config = run_config.validate_config(run_config.defaults())
    assert config["schema"] == run_config.VERSION
    assert check_answer("dry-run-scripted-headless", {"kind": "flight", "config": config}) is None
    config["controller"] = "ppo"
    assert run_config.VERSION in check_answer("dry-run-scripted-headless", {"config": config})
    assert check_answer("dry-run-scripted-headless", {"config": []})


def test_slurm_submit_and_states_parse_the_tools_output():
    calls = []
    def execute(argv, **kwargs):
        calls.append(argv)
        if argv[0] == "sbatch":
            return subprocess.CompletedProcess(argv, 0, "4711;cluster\n", "")
        if argv[0] == "sacct":
            return subprocess.CompletedProcess(argv, 0, "4711|COMPLETED|302|0:0\n4712|RUNNING|10|0:0\n", "")
        if argv[:2] == ["jwst-gpu-plan", "comment"]:
            return subprocess.CompletedProcess(argv, 0, "gpu_plan:v1 shards=2 sha=abc\n", "")
        raise AssertionError(argv)
    s = slurm.Slurm(execute=execute, sleep=lambda _: None)
    assert s.submit(["sbatch", "--parsable", "x"]) == "4711"
    states = s.states(["4711", "4712"])
    assert states["4711"]["state"] == "COMPLETED" and states["4711"]["elapsed_s"] == 302 and states["4712"]["state"] == "RUNNING"
    assert s.plan_comment(Path("p.json")) == "gpu_plan:v1 shards=2 sha=abc"


def test_submit_waits_on_the_qos_submit_cap_and_still_fails_on_other_errors():
    answers = iter([(1, "sbatch: error: QOSMaxSubmitJobPerUserLimit\nsbatch: error: Batch job submission failed: Job violates accounting/QOS policy (job submit limit, user's size and/or time limits)\n"),
                    (1, "sbatch: error: Batch job submission failed: Job violates accounting/QOS policy (job submit limit, user's size and/or time limits)\n"),
                    (0, "")])
    slept = []
    def execute(argv, **kwargs):
        code, err = next(answers)
        return subprocess.CompletedProcess(argv, code, "4713;cluster\n" if code == 0 else "", err)
    s = slurm.Slurm(execute=execute, sleep=slept.append)
    assert s.submit(["sbatch", "--parsable", "x"]) == "4713" and slept == [slurm.SUBMIT_RETRY_S] * 2
    other = slurm.Slurm(execute=lambda argv, **kw: subprocess.CompletedProcess(argv, 1, "", "sbatch: error: invalid partition"), sleep=slept.append)
    with pytest.raises(RuntimeError, match="invalid partition"):
        other.submit(["sbatch", "--parsable", "x"])
    assert len(slept) == 2                                        # no waiting on an error that waiting cannot fix


# =============================================================================
# STATUS AND VERDICT
# =============================================================================
def test_verdict_rule():
    green = {"levels": {"tests": {"state": "green", "passed": 10, "failed": 0},
                        "flights": {"state": "green", "runs": {"jwst-050": {"summary": {"state": "completed"}, "judgement": {"green": True, "reasons": []}}}}}}
    assert report.verdict(green) == ("GREEN", [])
    red = {"levels": {"tests": {"state": "red", "passed": 9, "failed": 1}}}
    assert report.verdict(red)[0] == "RED"
    regression = {"levels": {"flights": {"runs": {"simple-075": {"summary": {"state": "completed"}, "judgement": {"green": False, "reasons": ["differs from the baseline: telemetry.csv"]}}}}}}
    assert report.verdict(regression) == ("RED", ["simple-075: differs from the baseline: telemetry.csv"])
    incomplete = {"levels": {"flights": {"runs": {"jwst-050": {"summary": {"state": "missing"}, "judgement": {"green": False, "reasons": ["not completed"]}}}}}}
    assert report.verdict(incomplete)[0] == "INCOMPLETE"
    assert "**GREEN**" in report.render_summary(report.finalize({**green, "identity": {}, "baseline": {}}))


# =============================================================================
# THE LAUNCHER, END TO END WITH A FAKE SCHEDULER
# =============================================================================
class FakeSite:
    """sbatch, sacct, srun, git and the plan tool as the tool sees them; flights write real recorder output."""

    def __init__(self, repo: Path, *, tests_passed=1858, tests_failed=0):
        self.repo, self.jobs, self.calls = repo, {}, []
        self.tests = (tests_passed, tests_failed)
        self.plan_checks = 0
        self.exports, self.validator_failures, self.manifest_bloat = [], 0, False   # the capture smoke's fake CLI, exporter and validators

    def __call__(self, argv, **kwargs):
        self.calls.append(argv)
        if argv[0] == "git":
            answers = {"rev-parse": "abc1234", "branch": "topic", "status": ""}
            return subprocess.CompletedProcess(argv, 0, answers[argv[3]] + "\n", "")
        if argv[0] == "sbatch":
            job = str(5000 + len(self.jobs)); self.jobs[job] = argv
            name = next(a for a in argv if a.startswith("--job-name=")).split("=", 1)[1]
            if "--wait" in argv:   # a blocking CPU job: the CLI checks and the drift check write their outputs
                log = next(a for a in argv if a.startswith("--output=")).split("=", 1)[1]
                script = shlex.split(argv[-1])[-1]   # unwrap "bash -c '<script>'"
                if "run_drift_check" in script:
                    out = Path(shlex.split(script.split("--out", 1)[1])[0]); out.write_text(json.dumps({"target_class_met": True, "final_drift_m": 0.07}))
                if "--capabilities" in script:
                    answer = '{"can_launch": true, "gpu_limits": {}}'
                elif "--dry-run" in script:
                    answer = json.dumps({"kind": "flight", "config": run_config.defaults()})
                elif "--list" in script:
                    answer = "[]"
                else:
                    answer = '{"ok": true}'
                Path(log).write_text(answer + "\n")
                return subprocess.CompletedProcess(argv, 0, f"Submitted batch job {job}\n", "")
            if name == "qualify-tests":   # the test suite: write the log the tool parses
                log = next(a for a in argv if a.startswith("--output=")).split("=", 1)[1]
                passed, failed = self.tests
                Path(log).write_text(f"...\n{failed} failed, {passed} passed in 100.0s\n" if failed else f"...\n{passed} passed in 100.0s\n")
            else:                  # a flight: run the wrapper's effect, a recorder output in OUT_DIR
                env = kwargs.get("env") or {}
                extra = shlex.split(env.get("EXTRA_ARGS", ""))
                out = Path(env["OUT_DIR"]); fly(out, seed=int(env["SEED"]), abort=env["ABORT_EVERY"] == "1",
                                                stop_on_target="--stop-on-coverage-target" in extra)
                (out / "qualify_measure.json").write_text(json.dumps({"wall_s": 92, "vram_mib": 666, "state": "completed", "job_id": job}))
                # Mirror what the launcher records for the capability flags; the valve smoke is left without a
                # thruster model or ledger on purpose, so the verdict exercises a RED smoke.
                manifest = json.loads((out / "manifest.json").read_text())
                if "--stop-on-coverage-target" in extra:
                    manifest["mission"]["stop_on_coverage_target"] = True
                if "--relative-motion" in extra:
                    manifest["mission"]["relative_motion_model"] = "cw"
                if "--close-up-at-step" in extra:
                    manifest["mission"]["close_up_trigger_step"] = int(extra[extra.index("--close-up-at-step") + 1])
                    _patch_episode(out / "episodes.csv", hover_completed_count="1", abort_completed_count="1", abort_success="True")
                if "--observation-delay-steps" in extra:
                    manifest["mission"]["observation_delay_steps"] = int(extra[extra.index("--observation-delay-steps") + 1])
                    manifest["mission"]["command_delay_steps"] = int(extra[extra.index("--command-delay-steps") + 1])
                manifest["mission"]["survey_mode"] = env.get("SURVEY_MODE", "directional")
                manifest.setdefault("scene", {})["group1_scene_mode"] = env.get("GROUP1_SCENE_MODE")
                if env.get("GROUP1_SCENE_MODE") == "jwst_eval":
                    manifest["scene"].setdefault("source_contract", {})["published_assets"] = _jwst_eval_pins()
                if "--u2-handoff" in extra:
                    package = Path(env["U2_HANDOFF_ROOT"]); (package / "tools").mkdir(parents=True, exist_ok=True)
                    (package / "manifest.json").write_text("{}")
                    (package / "contract.json").write_text(json.dumps({"package_schema": "group3-u2-native-package-v2"}))
                    episode = package / "episode_0001"; episode.mkdir(exist_ok=True)
                    (episode / "truth_state.csv").write_text(f"episode_id,seed,step,t_sim_s,phase\n1,{env['SEED']},0,0.0,approach\n")
                    (episode / "events.csv").write_text("episode_id,seed,event_id,step,event_time_s,event_type,detail\n")
                    (episode / "episode.json").write_text(json.dumps({"episode_id": 1, "seed": int(env["SEED"]), "steps": STEPS}))
                    (package / "tools" / "u2_native_validation.py").write_text(FAKE_U2_VALIDATOR)
                    manifest.setdefault("runtime", {})["u2_handoff"] = {"path": str(package), "status": "completed"}
                (out / "manifest.json").write_text(json.dumps(manifest))
                if "--perception-gate" in extra:
                    _write_gated_run(out, extra[extra.index("--perception-gate") + 1], steps=int(env["MAX_STEPS"]),
                                     cadence=int(extra[extra.index("--group2-capture-every") + 1]), tree=Path(env["TREE"]),
                                     output_root=Path(env["JWST_OUTPUT_ROOT"]))
                elif "--group2-capture-every" in extra:
                    _write_capture(out, steps=int(env["MAX_STEPS"]), cadence=int(extra[extra.index("--group2-capture-every") + 1]),
                                   output_root=Path(env["JWST_OUTPUT_ROOT"]))
            return subprocess.CompletedProcess(argv, 0, f"{job}\n", "")
        if argv[0] == "sacct":
            ids = argv[2].split(","); return subprocess.CompletedProcess(argv, 0, "".join(f"{j}|COMPLETED|302|0:0\n" for j in ids), "")
        if argv[:2] == ["jwst-gpu-plan", "comment"]:
            self.plan_checks += 1; return subprocess.CompletedProcess(argv, 0, "gpu_plan:v1 ok\n", "")
        if argv[0] in ("chgrp", "chmod"):
            return subprocess.CompletedProcess(argv, 0, "", "")
        if argv[0] == sys.executable and "launchers.run_cli" in argv:
            self.cli_environment = kwargs.get("env")
            return self.capture_flight(argv)
        if argv[0] == sys.executable and "interface.group2.component_gt" in argv:
            out = Path(argv[argv.index("--output") + 1]); (out / "tools").mkdir(parents=True)
            (out / "tools" / "delivery_validation.py").write_text("# the validator every delivery ships\n"); (out / "manifest.json").write_text("{}")
            self.exports.append(argv)
            return subprocess.CompletedProcess(argv, 0, "exported\n", "")
        if argv[0] == sys.executable and argv[1:3] == ["tools/delivery_validation.py", "."]:
            return subprocess.CompletedProcess(argv, 0, f"PASS 12 checks\nPASS=12 FAIL={self.validator_failures} SKIP=1\n", "")
        if argv[0] == sys.executable and argv[1:3] == ["tools/u2_native_validation.py", "."]:
            return subprocess.CompletedProcess(argv, 0, "PASS=6 FAIL=0 SKIP=1\n", "")
        raise AssertionError(f"unexpected command {argv}")

    def capture_flight(self, argv):
        """The CLI's streamed capture flight: metrics, the live archives and a U2 package under --output; JSON lines out."""
        value = lambda flag: argv[argv.index(flag) + 1]
        root, steps, seed = Path(value("--output")), int(value("--max-steps")), int(value("--seed"))
        cadence = int(next(a for a in argv if a.startswith("capture.cadence_steps=")).split("=")[1])
        run_id = f"fake_capture_{len(self.jobs)}"; self.jobs[run_id] = argv
        metrics = root / "scripted/cli/webrtc" / run_id / "metrics"
        fly(metrics, seed=seed); _patch_episode(metrics / "episodes.csv", steps=str(steps))
        options = ("optionA", "optionB") if value("--group2-option") in ("both", "B") else ("optionA",)
        at = datetime(2026, 10, 19, 1, 0, tzinfo=timezone.utc)
        for name in options:
            episode = root / "group2" / name / "auto_capture" / run_id / "episode_fake"
            for i in range(steps // cadence):
                step = episode / f"step_{i * cadence:08d}"; step.mkdir(parents=True)
                (step / "frame.json").write_text(json.dumps({"frame_id": i, "control_step": i * cadence, "captured_at": at.isoformat(),
                                                            "render_cost": {"realtime_s": 1.5, "pathtraced_s": 5.0}}))
                for png in ("rgb_rt.png", "rgb_pt.png"):
                    (step / png).write_bytes(b"png")
                at += timedelta(seconds=8.0)                                        # renders 6.5 s + a 1.5 s remainder
            (episode / "episode.json").write_text(json.dumps({"status": "completed", "pairs": steps // cadence}))
            per_pair = 200_000 if self.manifest_bloat else 2_000                     # the 2026-10-16 regression against the fixed archive
            (episode / "manifest.json").write_text(json.dumps({"captures": {str(i): "x" * per_pair for i in range(steps // cadence)}}))
        if "--u2-handoff" in argv:
            package = root / "group2/optionA/u2_handoff/scripted" / run_id; (package / "tools").mkdir(parents=True)
            (package / "manifest.json").write_text("{}"); (package / "tools" / "u2_native_validation.py").write_text("# validator\n")
        lines = ({"kind": "flight"}, {"id": run_id, "state": "starting", "children": [{"state": "starting"}]}, {"id": run_id, "close_session": True})
        return subprocess.CompletedProcess(argv, 0, "".join(json.dumps(line) + "\n" for line in lines), "")


def test_launcher_dry_run_submits_nothing(tmp_path, capsys):
    site = FakeSite(tmp_path)
    code = run_qualify.main(["--tree", str(tmp_path), "--level", "3", "--dry-run", "--scratch", str(tmp_path / "scratch")], execute=site)
    assert code == 0
    assert not any(a[0] in ("sbatch", "srun") for a in site.calls)
    assert not (tmp_path / "scratch").exists()
    out = capsys.readouterr().out
    assert "would run" in out and "sbatch" in out and "nothing was submitted" in out
    assert "perception gate smoke refused before submission" in out and "qualify-smoke-perception-gate" not in out


def test_qualifier_uses_shared_output_root_and_preserves_explicit_scratch(tmp_path, monkeypatch):
    shared = tmp_path / "jwst_output"
    monkeypatch.setenv("JWST_OUTPUT_ROOT", str(shared))
    args = run_qualify.build_parser().parse_args(["--tree", str(tmp_path), "--dry-run"])
    qualifier = run_qualify.Qualifier(args, execute=FakeSite(tmp_path))
    assert qualifier.root.parent == shared / "test"
    args.scratch = str(tmp_path / "explicit")
    assert run_qualify.Qualifier(args, execute=FakeSite(tmp_path)).root.parent == tmp_path / "explicit"


def test_launcher_level_3_end_to_end_with_a_fake_site(tmp_path, short_recipe, monkeypatch):
    # The baseline for this run is the fake site's own output, so every flight is byte-identical.
    probe = tmp_path / "probe"
    for f in recipe.level(3).flights:
        fly(probe / f.name, seed=f.seed, abort=f.abort)
    pointer = build_pointer(probe, tag="t", main="abc1234", evidence=str(probe))
    (tmp_path / "baseline.json").write_text(json.dumps(pointer))
    monkeypatch.setattr(run_qualify, "load_baseline", lambda: pointer)
    monkeypatch.setattr(report, "TEAM_ROOT", tmp_path / "team")
    site = FakeSite(tmp_path)
    logs = []
    _gate_tree(tmp_path)
    spec = _shadow_spec(tmp_path / "gate")
    if not _isaaclab_parser():
        # test_gate_preflight_runs_the_launchers_own_settings_checks skips by name here; this run keeps the driver's flow
        monkeypatch.setattr(perception_gate_smoke, "launcher_refusal", lambda *args, **kwargs: None)
    code = run_qualify.main(["--tree", str(tmp_path), "--level", "3", "--scratch", str(tmp_path / "scratch"), "--poll", "0",
                             "--gate-spec", str(spec)], execute=site, sleep=lambda _: None, log=logs.append)
    assert code == 1, "\n".join(logs)   # the valve smoke cannot pass on a fake flight (no thruster model, no ledger)
    status_path = next((tmp_path / "scratch").glob("*/reports/latest.json"))
    status = json.loads(status_path.read_text())
    root = status_path.parent.parent
    assert all((root / name).is_dir() for name in ("reports", "runs", "logs", "tmp"))
    assert (root / "runs/jwst-050/telemetry.csv").is_file()
    assert (root / "logs/tests.log").is_file()
    assert (root / "tmp/flight.sbatch").is_file()
    assert not (root / "tests.log").exists()
    assert status["levels"]["tests"]["state"] == "green" and status["levels"]["tests"]["passed"] == 1858
    assert status["levels"]["cli"]["state"] == "green" and len(status["levels"]["cli"]["checks"]) == 3
    flights = status["levels"]["flights"]["runs"]
    assert len(flights) == 9 and all(r["judgement"]["green"] and r["judgement"]["byte_identical"] for r in flights.values())
    smokes = status["levels"]["smokes"]["runs"]
    assert smokes["smoke-cw"]["judgement"]["green"] and smokes["smoke-delays"]["judgement"]["green"]
    assert not smokes["smoke-segment"]["judgement"]["green"] and smokes["smoke-roman"]["judgement"]["green"] and smokes["smoke-u2"]["judgement"]["green"], smokes
    assert smokes["smoke-close-up"]["judgement"]["green"] and smokes["smoke-jwst_eval"]["judgement"]["green"], smokes["smoke-jwst_eval"]
    assert smokes["smoke-stop-on-target"]["judgement"]["green"], smokes["smoke-stop-on-target"]["judgement"]["reasons"]
    assert int(smokes["smoke-stop-on-target"]["summary"]["steps"]) < STEPS
    assert not smokes["smoke-valves"]["judgement"]["green"]
    assert status["verdict"] == "RED" and any("smoke-valves" in r for r in status["reasons"])
    assert site.plan_checks == 2
    # The gate smoke flew the --gate-spec shadow spec on four slices with its own budget and image root, and is green.
    gated = smokes["smoke-perception-gate"]
    assert gated["judgement"]["green"], gated["judgement"]["reasons"]
    assert gated["judgement"]["perception_gate"]["captures"] == STEPS // SHORT_CADENCE
    assert gated["judgement"]["perception_gate"]["ungated_twin"]["differing"] == []
    twin = smokes[recipe.GATE_TWIN.name]
    assert twin["judgement"]["green"] and twin["judgement"]["ungated_twin"]["archive"]["pairs"] == STEPS // SHORT_CADENCE, twin
    submitted = next(argv for argv in site.jobs.values() if "--job-name=qualify-smoke-perception-gate" in argv)
    assert "--gres=shard:4" in submitted and status["perception_gate_spec"]["path"] == str(spec.resolve())
    assert "--gres=shard:4" in next(argv for argv in site.jobs.values() if f"--job-name=qualify-{recipe.GATE_TWIN.name}" in argv)
    assert status["perception_gate_spec"]["refusal"] is None
    assert not any("smoke-perception-gate" in r for r in status["reasons"])
    assert any("perception gate smoke: spec" in line and "launcher settings accepted" in line for line in logs)
    published = tmp_path / "team" / "abc1234"
    assert (published / "latest.json").is_file() and (published / "jwst-050" / "episodes.csv").is_file()
    assert not (published / "jwst-050" / "telemetry.csv").exists()   # telemetry stays in scratch
    assert (published / "smoke-perception-gate" / "perception_gate.jsonl").is_file()
    assert not (published / "smoke-perception-gate" / "policy_inputs.jsonl").exists()
    summary = (root / "reports/summary.md").read_text()
    assert "**Perception gate smoke:** 3 captures" in summary
    assert f"telemetry and episodes byte-identical to {recipe.GATE_TWIN.name}; telemetry prefix vs jwst-050" in summary
    # The capture smoke flew through the fake CLI, exported both options and validated them; its record is published.
    smoke = status["levels"]["capture"]
    assert smoke["state"] == "green" and smoke["run_id"].startswith("fake_capture_") and smoke["archive"]["optionA"]["pairs"] == 40, smoke.get("judgement")
    assert set(smoke["validators"]) == {"A", "B", "U2"} and (published / "smoke-capture" / "capture.json").is_file()
    assert "**Capture smoke:** green" in (root / "reports/summary.md").read_text()
    assert not any("capture smoke" in r for r in status["reasons"])


def test_level_3_refuses_the_gate_smoke_without_its_spec(tmp_path, short_recipe, monkeypatch):
    # The qualified tree lacks qualify/perception_gate_spec.json: the smoke is RED on the CPU and never submitted.
    probe = tmp_path / "probe"
    for f in recipe.level(3).flights:
        fly(probe / f.name, seed=f.seed, abort=f.abort)
    pointer = build_pointer(probe, tag="t", main="abc1234", evidence=str(probe))
    monkeypatch.setattr(run_qualify, "load_baseline", lambda: pointer)
    monkeypatch.setattr(report, "TEAM_ROOT", tmp_path / "team")
    site, logs = FakeSite(tmp_path), []
    code = run_qualify.main(["--tree", str(tmp_path), "--level", "3", "--scratch", str(tmp_path / "scratch"), "--poll", "0"],
                            execute=site, sleep=lambda _: None, log=logs.append)
    assert code == 1, "\n".join(logs)
    assert not any("--job-name=qualify-smoke-perception-gate" in argv for argv in site.jobs.values())
    assert not any(f"--job-name=qualify-{recipe.GATE_TWIN.name}" in argv for argv in site.jobs.values())   # nothing to compare
    status = json.loads(next((tmp_path / "scratch").glob("*/reports/latest.json")).read_text())
    gated = status["levels"]["smokes"]["runs"]["smoke-perception-gate"]
    assert gated["summary"]["state"] == "refused" and gated["job_id"] is None and status["levels"]["smokes"]["state"] == "red"
    twin = status["levels"]["smokes"]["runs"][recipe.GATE_TWIN.name]
    assert twin["summary"]["state"] == "not flown" and twin["judgement"]["green"] is None and twin["job_id"] is None
    assert not any(r.startswith(recipe.GATE_TWIN.name) for r in status["reasons"]), status["reasons"]
    assert any(r.startswith("smoke-perception-gate: refused before submission: ") and "no spec file" in r
               for r in status["reasons"]), status["reasons"]
    assert status["perception_gate_spec"]["refusal"] and len(status["levels"]["smokes"]["runs"]) == len(recipe.SMOKES)
    assert any("perception gate smoke refused before submission" in line for line in logs)


def test_publish_failure_keeps_the_verdict_in_scratch(tmp_path, short_recipe, monkeypatch):
    (tmp_path / "team").write_text("not a directory")   # the team folder refuses writes (a full pool does the same)
    monkeypatch.setattr(report, "TEAM_ROOT", tmp_path / "team")
    logs = []
    code = run_qualify.main(["--tree", str(tmp_path), "--level", "1", "--scratch", str(tmp_path / "scratch"), "--poll", "0"],
                            execute=FakeSite(tmp_path), sleep=lambda _: None, log=logs.append)
    assert code == 0, "\n".join(logs)
    status = json.loads(next((tmp_path / "scratch").glob("*/reports/latest.json")).read_text())
    assert status["verdict"] == "GREEN" and "publish_error" in status and "published" not in status
    assert any("publish failed" in line for line in logs)


def test_fly_holds_at_most_the_window_of_unfinished_submissions(tmp_path, short_recipe, monkeypatch):
    # QOS `normal` allows 24 submitted jobs per member: the full gate must be fed through a window, not queued whole.
    args = run_qualify.build_parser().parse_args(["--tree", str(tmp_path), "--level", "3", "--full",
                                                  "--scratch", str(tmp_path / "scratch"), "--poll", "0", "--window", "3"])
    qualifier = run_qualify.Qualifier(args, execute=FakeSite(tmp_path), sleep=lambda _: None, log=lambda _: None)
    qualifier.root.mkdir(parents=True)
    submitted, widest = [], []
    monkeypatch.setattr(qualifier, "submit", lambda argv, env=None: submitted.append(env["SEED"]) or f"j{len(submitted)}")
    def wait(job_ids, *, timeout_s, until_any=False):
        widest.append(len(job_ids)); assert until_any
        return {job_ids[0]: {"state": "COMPLETED"}}                 # the oldest unfinished flight lands
    monkeypatch.setattr(qualifier, "wait", wait)
    flights = recipe.gate_flights("jwst")[:10]
    jobs = qualifier.fly(flights, partition="batch", time_limit="01:00:00", window=3)
    assert len(jobs) == 10 and submitted == [str(f.seed) for f in flights] and max(widest) == 3 and len(widest) == 7
    monkeypatch.setattr(qualifier, "wait", lambda job_ids, **kw: {j: {"state": "RUNNING"} for j in job_ids})
    with pytest.raises(RuntimeError, match="no flight finished"):
        qualifier.fly(flights, partition="batch", time_limit="01:00:00", window=3, timeout_s=1)


def test_startup_abort_signature():
    # The Isaac startup abort: SIGABRT (134) within a minute and no status.json; everything else is a real result.
    assert slurm.startup_abort({"launcher_exit": 134, "state": "missing", "wall_s": 1, "vram_mib": 0})
    assert not slurm.startup_abort({"launcher_exit": 134, "state": "missing", "wall_s": 400, "vram_mib": 0})
    assert not slurm.startup_abort({"launcher_exit": 1, "state": "stopped", "wall_s": 6, "vram_mib": 0})     # a requeued flight
    assert not slurm.startup_abort({"launcher_exit": 0, "state": "completed", "wall_s": 92, "vram_mib": 666})
    assert not slurm.startup_abort(None) and not slurm.startup_abort({})


def test_refly_once_after_an_isaac_startup_abort(tmp_path, short_recipe, monkeypatch):
    args = run_qualify.build_parser().parse_args(["--tree", str(tmp_path), "--level", "3",
                                                  "--scratch", str(tmp_path / "scratch"), "--poll", "0"])
    qualifier = run_qualify.Qualifier(args, execute=FakeSite(tmp_path), sleep=lambda _: None, log=lambda _: None)
    qualifier.root.mkdir(parents=True)
    aborted, landed = recipe.gate_flights("jwst")[:2]
    for flight, measure in ((aborted, {"launcher_exit": 134, "state": "missing", "wall_s": 1, "vram_mib": 0}),
                            (landed, {"launcher_exit": 0, "state": "completed", "wall_s": 92, "vram_mib": 666})):
        out = qualifier.output.runs / flight.directory
        out.mkdir(parents=True)
        (out / "qualify_measure.json").write_text(json.dumps(measure))
        (out / "worker.log").write_text("first attempt")
    flown, waited = [], []
    monkeypatch.setattr(qualifier, "fly", lambda flights, **kw: flown.append((list(flights), kw)) or {f.name: "j-retry" for f in flights})
    monkeypatch.setattr(qualifier, "wait", lambda job_ids, **kw: waited.append(list(job_ids)) or {})
    jobs = {aborted.name: "j1", landed.name: "j2"}
    new = qualifier.refly_startup_aborts([aborted, landed], jobs, partition="batch", time_limit="01:00:00",
                                         comments={"jwst": "gpu_plan:v1 ok"}, timeout_s=7)
    assert new == {aborted.name: "j-retry"} and jobs == {aborted.name: "j-retry", landed.name: "j2"}
    assert flown == [([aborted], {"partition": "batch", "time_limit": "01:00:00", "comments": {"jwst": "gpu_plan:v1 ok"}, "timeout_s": 7})]
    assert waited == [["j-retry"]]
    assert not (qualifier.output.runs / aborted.directory).exists()                       # the retry starts clean
    assert (qualifier.output.runs / landed.directory / "worker.log").is_file()
    assert qualifier.retries[aborted.name]["first_job"] == "j1" and qualifier.status["retries"] is qualifier.retries
    assert qualifier.retries[aborted.name]["first_measure"]["launcher_exit"] == 134
    # Never twice: the same signature after the retry is a real failure for the judge to report.
    (qualifier.output.runs / aborted.directory).mkdir(parents=True)
    (qualifier.output.runs / aborted.directory / "qualify_measure.json").write_text(json.dumps({"launcher_exit": 134, "state": "missing", "wall_s": 1}))
    assert qualifier.refly_startup_aborts([aborted], jobs, partition="batch", time_limit="01:00:00") == {} and len(flown) == 1


class AbortingSite(FakeSite):
    """The first attempt of one flight dies in the Isaac startup abort; its retry flies normally."""

    def __init__(self, repo, aborting="qualify-jwst-050"):
        super().__init__(repo)
        self.aborting, self.aborted = aborting, []

    def __call__(self, argv, **kwargs):
        if argv[0] == "sbatch" and f"--job-name={self.aborting}" in argv and not self.aborted:
            self.calls.append(argv)
            job = str(5000 + len(self.jobs)); self.jobs[job] = argv; self.aborted.append(job)
            out = Path(kwargs["env"]["OUT_DIR"]); out.mkdir(parents=True, exist_ok=True)
            (out / "qualify_measure.json").write_text(json.dumps({"launcher_exit": 134, "state": "missing", "wall_s": 1, "vram_mib": 0, "job_id": job}))
            return subprocess.CompletedProcess(argv, 0, f"{job}\n", "")
        return super().__call__(argv, **kwargs)


class RefusingSite(FakeSite):
    """The gate smoke's launcher refuses its settings with parser.error: exit 2, no status.json, the error in its log."""

    def __call__(self, argv, **kwargs):
        if argv[0] == "sbatch" and f"--job-name=qualify-{recipe.GATE_SMOKE.name}" in argv:
            self.calls.append(argv)
            job = str(5000 + len(self.jobs)); self.jobs[job] = argv
            out = Path(kwargs["env"]["OUT_DIR"]); out.mkdir(parents=True, exist_ok=True)
            (out / "qualify_measure.json").write_text(json.dumps({"launcher_exit": 2, "state": "missing", "wall_s": 31,
                                                                  "vram_mib": 0, "job_id": job, "restarts": 0}))
            log = Path(next(a for a in argv if a.startswith("--output=")).split("=", 1)[1])
            log.write_text("run_autonomous.py: error: --perception-gate needs capture.option 'optionA', detected 'both'\n")
            return subprocess.CompletedProcess(argv, 0, f"{job}\n", "")
        return super().__call__(argv, **kwargs)


def test_level_3_reads_a_launcher_refusal_of_the_gate_smoke_as_red(tmp_path, short_recipe, monkeypatch):
    probe = tmp_path / "probe"
    for f in recipe.level(3).flights:
        fly(probe / f.name, seed=f.seed, abort=f.abort)
    pointer = build_pointer(probe, tag="t", main="abc1234", evidence=str(probe))
    monkeypatch.setattr(run_qualify, "load_baseline", lambda: pointer)
    monkeypatch.setattr(report, "TEAM_ROOT", tmp_path / "team")
    _gate_tree(tmp_path)
    # A settings difference only the job sees (its own environment) passes the CPU preflight and is refused in the job.
    monkeypatch.setattr(perception_gate_smoke, "launcher_refusal", lambda *args, **kwargs: None)
    logs = []
    code = run_qualify.main(["--tree", str(tmp_path), "--level", "3", "--scratch", str(tmp_path / "scratch"), "--poll", "0",
                             "--gate-spec", str(_shadow_spec(tmp_path / "gate"))],
                            execute=RefusingSite(tmp_path), sleep=lambda _: None, log=logs.append)
    assert code == 1, "\n".join(logs)
    status = json.loads(next((tmp_path / "scratch").glob("*/reports/latest.json")).read_text())
    gated = status["levels"]["smokes"]["runs"][recipe.GATE_SMOKE.name]
    assert gated["summary"]["state"] == "refused" and gated["measure"]["launcher_exit"] == 2
    expected = ("smoke-perception-gate: the launcher refused the flight (exit 2, no status.json): run_autonomous.py: error: "
                "--perception-gate needs capture.option 'optionA', detected 'both'")
    assert expected in status["reasons"], status["reasons"]


def test_level_3_re_flies_a_startup_aborted_measurement_flight_once(tmp_path, short_recipe, monkeypatch):
    probe = tmp_path / "probe"
    for f in recipe.level(3).flights:
        fly(probe / f.name, seed=f.seed, abort=f.abort)
    pointer = build_pointer(probe, tag="t", main="abc1234", evidence=str(probe))
    monkeypatch.setattr(run_qualify, "load_baseline", lambda: pointer)
    monkeypatch.setattr(report, "TEAM_ROOT", tmp_path / "team")
    site = AbortingSite(tmp_path)
    logs = []
    run_qualify.main(["--tree", str(tmp_path), "--level", "3", "--scratch", str(tmp_path / "scratch"), "--poll", "0"],
                     execute=site, sleep=lambda _: None, log=logs.append)
    status = json.loads(next((tmp_path / "scratch").glob("*/reports/latest.json")).read_text())
    flights = status["levels"]["flights"]["runs"]
    assert len(flights) == 9 and all(r["judgement"]["green"] and r["judgement"]["byte_identical"] for r in flights.values()), flights
    assert status["retries"] == {"jwst-050": flights["jwst-050"]["retry"]}
    assert status["retries"]["jwst-050"]["first_job"] == site.aborted[0] and flights["jwst-050"]["job_id"] != site.aborted[0]
    assert status["retries"]["jwst-050"]["first_measure"]["launcher_exit"] == 134
    assert flights["jwst-050"]["measure"]["state"] == "completed" and site.plan_checks == 2   # the retry's wall wrote the plan
    assert any("re-flying once after an Isaac startup abort: jwst-050" in line for line in logs)
    summary = next((tmp_path / "scratch").glob("*/reports/summary.md")).read_text()
    assert f"Re-flown once after an Isaac startup abort (launcher exit 134 before the first step): jwst-050 (first job {site.aborted[0]})" in summary


def test_level_3_carries_the_capture_smoke():
    assert recipe.level(3).capture is recipe.CAPTURE_SMOKE and recipe.level(2).capture is None and recipe.level(1).capture is None
    assert recipe.CAPTURE_SMOKE.pairs == 40 and recipe.CAPTURE_SMOKE.option == "both" and recipe.CAPTURE_SMOKE.u2_handoff
    argv = capture.cli_argv(recipe.CAPTURE_SMOKE, Path("/out"))
    assert argv[-2:] == ["--output", "/out"] and "--wait" in argv and "capture.cadence_steps=10" in argv
    assert argv[argv.index("--mode") + 1] == "webrtc" and argv[argv.index("--max-steps") + 1] == "400"


def test_capture_smoke_reads_the_archive_and_judges_pairs_validators_and_growth(tmp_path):
    site, smoke = FakeSite(tmp_path), recipe.CAPTURE_SMOKE
    root = tmp_path / "smoke"
    run_id = capture.run_id_from_output(site(capture.cli_argv(smoke, root)).stdout)
    assert run_id == "fake_capture_0" and capture.run_id_from_output("not json\n{\"kind\": \"flight\"}\n") is None
    paths = capture.layout(root, run_id, smoke)
    archive = capture.read_archive(paths["optionA"])
    assert archive["pairs"] == 40 and archive["status"] == "completed" and archive["last_step"] == 390
    assert archive["timing"]["render_mean_s"] == 6.5 and archive["timing"]["remainder_first_s"] == archive["timing"]["remainder_last_s"] == 1.5
    assert 80_000 < archive["manifest_bytes"] < 90_000 and capture.MANIFEST_BYTES_PER_PAIR * 40 > archive["manifest_bytes"]
    assert capture.read_archive(tmp_path / "nowhere") == {"present": False, "pairs": 0, "status": None, "timing": {}}
    assert capture.counts("...\nPASS=12 FAIL=0 SKIP=1\n") == {"pass": 12, "fail": 0, "skip": 1} and capture.counts("nothing") is None
    record = capture.run(smoke, tmp_path / "run1", tmp_path, execute=site, log_dir=tmp_path / "logs")
    assert capture.judge(record, smoke) == {"green": True, "incomplete": False, "reasons": []}
    assert set(record["validators"]) == {"A", "B", "U2"} and record["exports"]["A"]["exit"] == 0 and "--u2-package" in site.exports[0]
    assert (tmp_path / "logs" / "smoke-capture.log").is_file() and record["flight"] == {"state": "completed", "steps": "400", "error": ""}
    # The CLI runs as from a login shell: the driver's own Slurm allocation must not be offered to it.
    assert site.cli_environment is not None and not any(key.startswith("SLURM_") for key in site.cli_environment)
    assert capture.cli_environment({"SLURM_JOB_ID": "7", "SLURM_JOB_PARTITION": "interactive", "PATH": "/bin"}) == {"PATH": "/bin"}
    # The CLI looks for an active learning job under its output root; the smoke gives it a root of its own, so the member's
    # training elsewhere cannot turn the smoke incomplete (jobs 28142 and 28144, 2026-10-28). Other root variables are dropped.
    assert site.cli_environment["JWST_OUTPUT_ROOT"] == str(tmp_path / "run1" / "cli_root")
    assert capture.cli_environment({"JWST_DASHBOARD_ROOT": "/d", "JWST_LEARNING_HISTORY_ROOTS": "/h", "PATH": "/bin"},
                                   output_root=Path("/r")) == {"PATH": "/bin", "JWST_OUTPUT_ROOT": "/r"}
    # A failed check in a shipped validator is red; an archive manifest that grows with every pair is red; a flight that never
    # started is incomplete.
    site.validator_failures = 2
    red = capture.judge(capture.run(smoke, tmp_path / "run2", tmp_path, execute=site, log_dir=tmp_path / "logs"), smoke)
    assert not red["green"] and not red["incomplete"] and any("validator A: 2 failed" in r for r in red["reasons"])
    site.validator_failures, site.manifest_bloat = 0, True
    grown = capture.judge(capture.run(smoke, tmp_path / "run3", tmp_path, execute=site, log_dir=tmp_path / "logs"), smoke)
    assert not grown["green"] and any("manifest.json is 200 KB per pair" in r for r in grown["reasons"]), grown
    assert capture.judge({"run_id": None, "cli_exit": 2}, smoke) == {"green": False, "incomplete": True, "reasons": ["the CLI started no flight (exit 2)"]}
    assert capture.judge({"run_id": "x", "flight": {"state": "running"}}, smoke)["incomplete"]
    assert not capture.judge({"run_id": "x", "flight": {"state": "failed", "error": "boom"}}, smoke)["incomplete"]


def test_campaign_flights_follow_the_gate_seeds_with_the_capability_on():
    valves = recipe.CAMPAIGNS["valves"]
    flights = valves.flights()
    assert len(flights) == 100 and {f.scene for f in flights} == {"jwst"}
    assert all(f.extra_args == ("--published-thrusters",) and not f.compare_with_baseline for f in flights)
    assert [f.seed for f in flights if f.abort] == [s for s in recipe.GATE_SEEDS if recipe.abort_injected(s)]
    assert "regions" not in recipe.CAMPAIGNS  # Historical two-region results remain readable, not runnable.
    assert recipe.CAMPAIGNS["roman"].flights()[0].scene == "roman"
    assert sorted(recipe.CAMPAIGNS) == ["all-constraints-with-valves", "close-up", "coasting", "cw", "delays", "propellant-saver", "roman",
                                        *sorted(f"segment-{r}" for r in ("all", *recipe.SEGMENT_REGIONS)), "valves"]
    assert recipe.CAMPAIGNS["propellant-saver"].reference.endswith("7215016_campaign-valves") and recipe.CAMPAIGNS["coasting"].reference is None
    for name, campaign in recipe.CAMPAIGNS.items():
        assert all(" " not in token for token in campaign.extra_args), name   # the wrapper splits EXTRA_ARGS on spaces


def test_segment_campaigns_cover_every_family_and_mirror_the_planner():
    from autonomous.environment.segment_nbv_planner import SEGMENT_REGIONS
    assert recipe.SEGMENT_REGIONS == tuple(SEGMENT_REGIONS)
    names = [n for n in recipe.CAMPAIGNS if n.startswith("segment-")]
    assert names == ["segment-all", *(f"segment-{r}" for r in SEGMENT_REGIONS)]
    everything = recipe.CAMPAIGNS["segment-all"].flights()
    assert len(everything) == 100 and everything[0].extra_args == recipe.SEGMENT_ARGS and not everything[0].compare_with_baseline
    mirror = recipe.CAMPAIGNS["segment-mirror"]
    assert mirror.extra_args == (*recipe.SEGMENT_ARGS, "--segment-regions", "mirror") and mirror.scenes == ("jwst",)
    assert all(" " not in token for c in recipe.CAMPAIGNS.values() for token in c.extra_args)


def test_regional_metrics_reach_the_campaign_table_only_when_recorded(tmp_path, short_recipe):
    run_dir = fly(tmp_path / "jwst-050", seed=50)
    _patch_episode(run_dir / "episodes.csv", inspection_mode="segment_total_nbv", inspection_task_count="1", completed_task_count="1", region_visit_count="2",
                   completed_region_visit_count="2", region_visit_coverage="0.96", mirror_sample_coverage="0.97")
    metrics = runs.campaign_metrics(runs.read_run(run_dir))
    assert metrics["completed_region_visit_count"] == 2.0 and metrics["mirror_sample_coverage"] == 0.97
    plain = runs.campaign_metrics(runs.read_run(fly(tmp_path / "jwst-051", seed=51)))
    assert all(math.isnan(plain[key]) for key in ("region_visit_coverage", "mirror_sample_coverage", "completed_task_count"))
    comparison = report.campaign_comparison({"jwst-050": metrics}, {"jwst-050": plain})
    rows = {row["key"]: row for row in comparison}
    assert rows["completed_region_visit_count"]["campaign_n"] == 1 and rows["completed_region_visit_count"]["reference_n"] == 0
    status = {"identity": {"head": "abc1234", "tree": "/t"}, "branch": "b", "verdict": "MEASURED", "reasons": [],
              "campaign": {"name": "segment-mirror", "scenes": ["jwst"], "extra_args": list(recipe.SEGMENT_ARGS), "survey_mode": "directional",
                           "note": "n", "reference": "/ref", "reference_count": 1, "comparison": comparison},
              "levels": {"flights": {"state": "red", "runs": {}}}, "baseline": {"tag": "t"}}
    text = report.render_campaign(status)
    assert "| mirror sample coverage |" in text and "| regional visits completed |" in text
    assert "| sunshield sample coverage |" not in text          # no flight recorded it: the row is hidden
    assert "| coverage |" in text




@pytest.mark.parametrize("reference_source", ["explicit", "campaign", "baseline"])
@pytest.mark.parametrize("structured_reference", [False, True])
def test_campaign_measures_a_capability_against_the_reference_runs(
        tmp_path, short_recipe, monkeypatch, reference_source, structured_reference):
    monkeypatch.setattr(recipe, "GATE_SEEDS", tuple(range(50, 56)))        # six seeds: 50 nominal ... 54 abort
    reference = tmp_path / "reference"
    # Exercise the merged precedence: explicit CLI > campaign reference > baseline reference.
    campaign_reference = str(reference if reference_source == "campaign" else tmp_path / "unused_campaign")
    if reference_source == "baseline":
        campaign_reference = None
    monkeypatch.setitem(recipe.CAMPAIGNS, "valves", replace(recipe.CAMPAIGNS["valves"], reference=campaign_reference))
    monkeypatch.setattr(run_qualify, "reference_runs", lambda _: str(
        reference if reference_source == "baseline" else tmp_path / "unused_baseline"))
    for f in recipe.CAMPAIGNS["valves"].flights():
        fly((reference / "runs" if structured_reference else reference) / f.name, seed=f.seed, abort=f.abort)
    monkeypatch.setattr(report, "TEAM_ROOT", tmp_path / "team")
    site = FakeSite(tmp_path)
    logs = []
    reference_args = ["--reference", str(reference)] if reference_source == "explicit" else []
    code = run_qualify.main(["--tree", str(tmp_path), "--campaign", "valves", *reference_args,
                             "--scratch", str(tmp_path / "scratch"), "--poll", "0"],
                            execute=site, sleep=lambda _: None, log=logs.append)
    assert code == 0, "\n".join(logs)
    status = json.loads(next((tmp_path / "scratch").glob("*/reports/latest.json")).read_text())
    assert status["verdict"] == "MEASURED" and status["campaign"]["name"] == "valves" and status["campaign"]["reference_count"] == 6
    assert Path(status["campaign"]["reference"]) == reference
    flights = status["levels"]["flights"]["runs"]
    assert len(flights) == 6 and all("metrics" in r and r["judgement"]["byte_identical"] is None for r in flights.values())
    rows = {row["key"]: row for row in status["campaign"]["comparison"]}
    assert rows["final_coverage"]["pairs"] == 6 and rows["final_coverage"]["campaign_n"] == 6
    assert abs(rows["final_coverage"]["difference"]) < 1e-9             # the fake site flies the reference's own output
    assert rows["abort_success"]["pairs"] == 1 and rows["propellant_used_kg"]["campaign_n"] == 0   # no ledger on a fake flight
    summary = (tmp_path / "team" / "abc1234_campaign-valves" / "summary.md").read_text()
    assert "# Campaign `valves`" in summary and "| coverage |" in summary and "MEASURED" in summary
    assert site.plan_checks == 1                                          # one scene, one plan


def test_campaign_report_without_reference_runs_keeps_the_campaign_numbers():
    status = {"identity": {"head": "abc1234", "tree": "/t"}, "branch": "b", "verdict": "MEASURED", "reasons": [],
              "campaign": {"name": "roman", "scenes": ["roman"], "extra_args": [], "survey_mode": "directional", "note": "n",
                           "reference": "/missing", "reference_count": 0, "comparison": []},
              "levels": {"flights": {"state": "green", "runs": {"roman-050": {"summary": {"state": "completed", "steps": 8000},
                                                                               "judgement": {"green": True, "reasons": []}}}}},
              "baseline": {"tag": "t"}}
    text = report.render_campaign(status)
    assert "No reference runs were readable" in text and "| roman-050 |" in text
    assert report.verdict(status) == ("MEASURED", [])
    status["levels"]["flights"]["runs"]["roman-050"]["summary"]["state"] = "running"
    assert report.verdict(status)[0] == "INCOMPLETE"


def test_u2_export_flights_are_the_gate_flights_with_the_export_on():
    flights = recipe.u2_export_flights("jwst")
    assert len(flights) == 100 and all(f.extra_args == ("--u2-handoff",) and f.compare_with_baseline for f in flights)
    assert [f.seed for f in flights if f.abort] == [s for s in recipe.GATE_SEEDS if recipe.abort_injected(s)]
    assert not recipe.u2_export_flights("roman")[0].compare_with_baseline   # the baseline has no Roman runs


def test_gate_flight_with_the_export_on_needs_a_valid_package(tmp_path, short_recipe):
    run_dir = fly(tmp_path / "jwst-051", seed=51)
    flight = replace(recipe.u2_export_flights("jwst")[1], compare_with_baseline=False)
    judgement = runs.judge_flight(runs.read_run(run_dir), flight, None)
    assert not judgement["green"] and any("u2_handoff.path missing" in r for r in judgement["reasons"])


def test_u2_export_assembles_the_group2_dataset(tmp_path, short_recipe, monkeypatch):
    monkeypatch.setattr(recipe, "GATE_SEEDS", (50, 51, 54))                  # the measurement seed, one nominal, one abort
    probe = tmp_path / "probe"
    for f in recipe.u2_export_flights("jwst"):
        fly(probe / f.name, seed=f.seed, abort=f.abort)
    pointer = build_pointer(probe, tag="t", main="abc1234", evidence=str(probe))
    monkeypatch.setattr(run_qualify, "load_baseline", lambda: pointer)
    monkeypatch.setattr(report, "TEAM_ROOT", tmp_path / "team")
    # The qualified tree carries the pinned inspector profile and the runtime asset manifest; the shared assets are faked.
    for rel in ("interface/group1/group1_scene/inspector_profile.json", "interface/runtime_assets.json"):
        target = tmp_path / "autonomous/src/jwst_code" / rel; target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy(run_qualify.PROJECT_ROOT / rel, target)
    manifest = json.loads((run_qualify.PROJECT_ROOT / "interface/runtime_assets.json").read_text())
    shared = tmp_path / "shared"
    for name in u2_dataset.SCENE_INPUTS["jwst"]:
        path = shared / manifest["entries"][name][len(u2_dataset.SNAPSHOT_PREFIX):]; path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(name)
    monkeypatch.setattr(u2_dataset, "SHARED_ASSETS", shared)
    monkeypatch.setenv("SLURM_JOB_ID", "4242")
    logs = []
    code = run_qualify.main(["--tree", str(tmp_path), "--u2-export", "jwst", "--scratch", str(tmp_path / "scratch"), "--poll", "0"],
                            execute=FakeSite(tmp_path), sleep=lambda _: None, log=logs.append)
    assert code == 0, "\n".join(logs)
    status = json.loads(next((tmp_path / "scratch").glob("*/reports/latest.json")).read_text())
    export = status["u2_export"]
    assert status["verdict"] == "GREEN" and not export["problems"], status["reasons"]
    assert (export["flights_included"], export["nominal"], export["abort"]) == (3, 2, 1) and export["inputs_hashed"] == 4
    assert all(r["judgement"]["byte_identical"] for r in status["levels"]["flights"]["runs"].values())
    dataset = Path(export["dataset"])
    rows = list(csv.DictReader((dataset / "index.csv").open()))
    assert [r["name"] for r in rows] == ["jwst-050", "jwst-051", "jwst-054"] and [r["abort_injected"] for r in rows] == ["False", "False", "True"]
    assert rows[0]["u2_validation"] == "PASS=1 FAIL=0 SKIP=0" and rows[0]["byte_identical"] == "True"
    assert (dataset / "flights/jwst-054/truth_state.csv").is_file() and (dataset / "flights/jwst-054/episode.json").is_file()
    assert json.loads((dataset / "contract.json").read_text())["package_schema"] == "group3-u2-native-package-v2"
    camera = json.loads((dataset / "camera.json").read_text())
    assert [round(x, 9) for x in camera["boresight_body"]] == [-1.0, 0.0, 0.0] and [round(x, 9) for x in camera["up_body"]] == [0.0, 0.0, 1.0]
    assert [round(x, 4) for x in camera["position_body_m"]] == [-0.2745, -0.312, 0.025]
    assert camera["resolution_pixels"] == [2464, 2056] and camera["intrinsics_pixels"][0][0] > 4600
    reproduce = json.loads((dataset / "REPRODUCE.json").read_text())
    assert reproduce["schema"] == "jwst-asset-reproduce-v1" and reproduce["run_record"] == "slurm:4242"
    assert reproduce["entry_point"].endswith("--u2-export jwst") and reproduce["environment"] == "/data/shared/env/IsaacLab/env_isaaclab"
    assert len(reproduce["inputs"]) == 4 and all(len(i["sha256"]) == 64 for i in reproduce["inputs"])
    card = (dataset / "README.md").read_text()
    assert "2 nominal and 1 with one abort" in card and "camera.json" in card and "/data/scratch" not in card
    summary = (tmp_path / "team" / "abc1234_u2-export-jwst" / "summary.md").read_text()
    assert "# U2 export `jwst`" in summary and "**Group 2 dataset:**" in summary and "3 flights (2 nominal, 1 with the injected abort)" in summary
    assert not (tmp_path / "team" / "abc1234_u2-export-jwst" / "dataset").exists()   # the dataset stays in scratch for the publisher
    # A private path anywhere in the dataset is a problem the verdict reports: the publisher would refuse it.
    # On the workstation this test's own temp folder (and so the fake shared root the record cites) sits under
    # /data/scratch, so the scan is always asked with the shared root allowed, as the tool asks it.
    (dataset / "flights/jwst-051/events.csv").write_text("episode_id,detail\n1,/data/scratch/someone/run\n")
    assert u2_dataset.private_path_hits(dataset, allowed=(str(shared),)) == {"flights/jwst-051/events.csv": 1}
    # Inputs cited under the shared assets root are permitted even when that root itself lives under a scratch path,
    # while any other scratch or home path still counts.
    (dataset / "flights/jwst-051/events.csv").write_text(
        "episode_id,detail\n1,/data/scratch/u/shared/assets/scene.usda\n2,/data/scratch/u/other/run\n3,/home/u/x\n")
    hits = u2_dataset.private_path_hits(dataset, allowed=("/data/scratch/u/shared/assets", str(shared)))
    assert hits == {"flights/jwst-051/events.csv": 2}
    assert u2_dataset.private_path_hits(dataset)["flights/jwst-051/events.csv"] == 3
    status["u2_export"]["problems"] = ["private paths in 1 file(s): flights/jwst-051/events.csv"]
    assert report.verdict(status) == ("RED", ["u2 export: private paths in 1 file(s): flights/jwst-051/events.csv"])


def test_launcher_refuses_a_dirty_tree_unless_allowed(tmp_path):
    def execute(argv, **kwargs):
        if argv[0] == "git" and argv[3] == "status":
            return subprocess.CompletedProcess(argv, 0, " M file.py\n", "")
        return subprocess.CompletedProcess(argv, 0, "abc1234\n", "")
    logs = []
    assert run_qualify.main(["--tree", str(tmp_path), "--level", "1", "--dry-run", "--scratch", str(tmp_path)], execute=execute, log=logs.append) == 2
    assert any("uncommitted" in line for line in logs)


def test_pytest_tail_parser():
    assert run_qualify.parse_pytest_tail("....\n1858 passed, 13 warnings in 141.99s (0:02:21)\n") == (1858, 0)
    assert run_qualify.parse_pytest_tail("3 failed, 1855 passed, 13 warnings in 142.69s\n") == (1855, 3)
    assert run_qualify.parse_pytest_tail("no summary here") == (None, None)


def test_jobs_carry_the_operator_note_in_extra(tmp_path, monkeypatch):
    """JWST_JOB_NOTE rides along as --extra on the tests job, every flight and every CPU step; unset, nothing is added."""
    wrapper = slurm.write_flight_wrapper(tmp_path / "flight.sbatch")

    def argvs():
        flight, _ = slurm.flight_job(wrapper, tmp_path, recipe.SMOKES[3], tmp_path / "s", log_path=tmp_path / "l.log",
                                     partition="interactive", time_limit="01:00:00", comment="gpu_plan:v1 fixture")
        return [slurm.tests_job_argv(tmp_path, tmp_path / "t.log"), flight, slurm.cpu_step_argv("true", tmp_path / "c.log")]

    monkeypatch.delenv("JWST_JOB_NOTE", raising=False)
    assert all(not any(argument.startswith("--extra=") for argument in argv) for argv in argvs())
    monkeypatch.setenv("JWST_JOB_NOTE", " read /data/scratch2/<member>/AGENT_LOG.md before acting ")
    note = "--extra=read /data/scratch2/<member>/AGENT_LOG.md before acting"
    for argv in argvs():
        assert argv.count(note) == 1
        assert argv.index(note) < len(argv) - 1, "the note comes before the script or wrapper, like every sbatch option"
    assert "--comment=gpu_plan:v1 fixture" in argvs()[1], "the plan comment stays as it was"


def test_jobs_carry_the_operator_qos(tmp_path, monkeypatch):
    """JWST_JOB_QOS rides along as --qos on the tests job, every flight and every CPU step; unset, nothing is added."""
    wrapper = slurm.write_flight_wrapper(tmp_path / "flight.sbatch")

    def argvs():
        flight, _ = slurm.flight_job(wrapper, tmp_path, recipe.SMOKES[3], tmp_path / "s", log_path=tmp_path / "l.log",
                                     partition="interactive", time_limit="01:00:00", comment="gpu_plan:v1 fixture")
        return [slurm.tests_job_argv(tmp_path, tmp_path / "t.log"), flight, slurm.cpu_step_argv("true", tmp_path / "c.log")]

    monkeypatch.delenv("JWST_JOB_QOS", raising=False)
    assert all(not any(argument.startswith("--qos=") for argument in argv) for argv in argvs())
    monkeypatch.setenv("JWST_JOB_QOS", " interactive ")
    for argv in argvs():
        assert argv.count("--qos=interactive") == 1
        assert argv.index("--qos=interactive") < len(argv) - 1, "the QOS comes before the script or wrapper, like every sbatch option"
    assert "--comment=gpu_plan:v1 fixture" in argvs()[1], "the plan comment stays as it was"


def test_lane_overrides_move_the_tests_job_and_the_gate_flights(tmp_path, monkeypatch):
    """JWST_QUALIFY_TESTS_PARTITION and JWST_QUALIFY_BATCH_PARTITION replace the tool's default lanes; unset, the defaults hold."""
    import inspect
    for name in ("JWST_QUALIFY_TESTS_PARTITION", "JWST_QUALIFY_BATCH_PARTITION"):
        monkeypatch.delenv(name, raising=False)
    assert (slurm.lane("TESTS"), slurm.lane("BATCH")) == (slurm.TESTS_PARTITION, slurm.BATCH_PARTITION) == ("cpu", "batch")

    def partitions():
        tests, step = slurm.tests_job_argv(tmp_path, tmp_path / "t.log"), slurm.cpu_step_argv("true", tmp_path / "c.log")
        return tests[tests.index("-p") + 1], step[step.index("-p") + 1]

    assert partitions() == ("cpu", "cpu")
    monkeypatch.setenv("JWST_QUALIFY_TESTS_PARTITION", " interactive ")
    monkeypatch.setenv("JWST_QUALIFY_BATCH_PARTITION", "interactive")
    assert (slurm.lane("TESTS"), slurm.lane("BATCH")) == ("interactive", "interactive")
    assert partitions() == ("interactive", "interactive")
    monkeypatch.setenv("JWST_QUALIFY_BATCH_PARTITION", "   ")
    assert slurm.lane("BATCH") == "batch", "blank means unset"
    with pytest.raises(KeyError):
        slurm.lane("MEASURE")                     # the measure flights and smokes keep their exempt lane
    # The gate flights are flown by run_qualify, which asks the lane at flight time rather than reading the constant.
    for method in (run_qualify.Qualifier.fly_gate_set, run_qualify.Qualifier.run_flights):
        source = inspect.getsource(method)
        assert 'partition=lane("BATCH")' in source and "BATCH_PARTITION" not in source, method.__name__
