"""We prove the package integrates end to end on real launcher outputs with no GPU: an attempt whose arm runs are symlinks to one real capture run collects, validates and publishes no private path."""

from __future__ import annotations

import getpass
import json
import os
from pathlib import Path

import pytest

from r2p_harness import arms, cli, export, identity, pairs, slurm, validate

# README section 2 resolves the base root from R2P_BASE_ROOT, then INSPECTION_ROOT, then the team default clone path; tests skip when none holds the launcher
_BASE_CANDIDATES = [Path(v).expanduser() for v in (os.environ.get("R2P_BASE_ROOT"), os.environ.get("INSPECTION_ROOT")) if v] + [Path.home() / "jwst_inspect" / "autonomous" / "src" / "jwst_code"]
BASE_ROOT = next((c for c in _BASE_CANDIDATES if (c / "launchers" / "run_autonomous.py").is_file()), _BASE_CANDIDATES[-1])
FACTORY_ROOT = Path("/data/groups/benchmark/source/src/generation")
# the real run the offline attempt mirrors: seed 50, 300 steps, capture every 100, 3 frame pairs at 2464x2056
REAL_RUN_SEED = 50
REAL_RUN_KNOBS = {"R2P_MAX_STEPS": "300", "R2P_CAPTURE_EVERY": "100", "R2P_STREAM_PUBLIC_IP": "127.0.0.1"}
PRIVATE_PREFIXES = (f"/home/{getpass.getuser()}", f"/data/scratch/{getpass.getuser()}")


def _require_dir(path: Path) -> Path:
    """We skip when a real tree is absent rather than fabricate it."""
    if not path.is_dir():
        pytest.skip(f"real tree absent: {path}")
    return path


def test_public_result_relativizes_evidence_and_details(tmp_path):
    # paths under the root become relative, the root itself becomes a dot, and paths elsewhere are untouched
    root = tmp_path / "attempt"
    result = {"name": "schema_valid", "status": "pass", "details": f"inputs missing (1): {root}/job/sacct.json; root {root}", "evidence": [f"{root}/exports/a.csv", f"{root}", "/data/shared/x"]}
    public = validate.public_result(result, root)
    assert public["evidence"] == sorted({".", "/data/shared/x", "exports/a.csv"})
    assert public["details"] == "inputs missing (1): job/sacct.json; root ."
    assert result["evidence"][0].startswith(root.as_posix())


def test_public_identity_tokenizes_every_private_root(tmp_path):
    # base root, factory root, harness repo and home are replaced longest first, nested values included, and relative text stays as it is
    home = Path.home().as_posix()
    doc = {"base_root": f"{home}/clone/autonomous/src/jwst_code", "factory_root": "/data/groups/benchmark/source/src/generation", "harness_repo": f"{home}/gittemu"}
    tokens = cli.public_path_tokens(doc)
    names = [name for _, name in tokens]
    assert set(names) == {"R2P_BASE_ROOT", "R2P_FACTORY_ROOT", "HARNESS_REPO", "HOME"}
    assert names.index("HOME") > names.index("R2P_BASE_ROOT") and names.index("HOME") > names.index("HARNESS_REPO")
    block = {"repo_dir": doc["base_root"], "toplevel": f"{home}/clone", "nested": {"package_dir": f"{home}/gittemu/autonomous/src/r2p_harness"}, "items": [doc["factory_root"], "relative/path"], "status_porcelain": " M x\n", "dirty": True}
    public = cli.public_identity(block, tokens)
    assert public == {"repo_dir": "${R2P_BASE_ROOT}", "toplevel": "${HOME}/clone", "nested": {"package_dir": "${HARNESS_REPO}/autonomous/src/r2p_harness"}, "items": ["${R2P_FACTORY_ROOT}", "relative/path"], "status_porcelain": " M x\n", "dirty": True}
    assert json.dumps(public).find(home) == -1


def test_identity_document_matches_run_shape(monkeypatch):
    # the shared builder yields the keys run writes, with the pin mismatches it prints and the renderer digest it exports
    _require_dir(BASE_ROOT)
    _require_dir(FACTORY_ROOT)
    for name, value in REAL_RUN_KNOBS.items():
        monkeypatch.setenv(name, value)
    plan = pairs.build_plan("identity_shape", 1, "scripted", Path("/data/scratch") / getpass.getuser() / "jwst_output" / "r2p_harness" / "_pytest" / "identity_shape", {})
    doc = cli.identity_document(plan, "", "livestream", BASE_ROOT, FACTORY_ROOT, cli.harness_repo())
    assert set(doc) >= {"schema_version", "attempt_id", "recorded_utc", "slurm_job_id", "base_root", "factory_root", "harness_repo", "launch_mode", "base_identity", "harness_identity", "inputs", "renderer_settings", "renderer_settings_digest", "pin_mismatches"}
    assert doc["attempt_id"] == plan["attempt_id"] and doc["launch_mode"] == "livestream"
    assert doc["pin_mismatches"] == identity.pin_check(doc["inputs"])
    assert doc["renderer_settings_digest"] == identity.renderer_settings_digest(doc["renderer_settings"])
    assert cli.identity_summary(doc)["factory_replicator_sha256"] == doc["inputs"]["factory_replicator_sha256"]


def test_offline_symlink_attempt_collects_and_validates(latest_run_root, scratch_tmp_root, monkeypatch):
    # one real capture run stands in for both arms through symlinks; collect exports every table, the null control and pairing pass, the start check fails only on the seed the real run was given, and no export names a private tree
    _require_dir(BASE_ROOT)
    _require_dir(FACTORY_ROOT)
    for name, value in REAL_RUN_KNOBS.items():
        monkeypatch.setenv(name, value)
    monkeypatch.setenv("R2P_BASE_ROOT", BASE_ROOT.as_posix())
    monkeypatch.setenv("R2P_FACTORY_ROOT", FACTORY_ROOT.as_posix())
    monkeypatch.setenv("R2P_RUN_ROOT", scratch_tmp_root.as_posix())
    assert cli.main(["plan", "--scenario", "offline_symlink", "--pairs", "1"]) == cli.EXIT_OK
    roots = [p for p in scratch_tmp_root.iterdir() if p.is_dir() and (p / cli.PLAN_FILE).is_file()]
    assert len(roots) == 1
    root = roots[0]
    plan = pairs.load_plan(root / cli.PLAN_FILE)
    settings = plan["settings"]
    pair = plan["pairs"][0]
    assert pair["launcher_seed"] != REAL_RUN_SEED
    for arm in pair["arms"]:
        paths = arms.arm_paths(Path(arm["arm_root"]), arm["run_id"])
        paths["retention_root"].mkdir(parents=True, exist_ok=True)
        os.symlink(latest_run_root.as_posix(), paths["run_dir"].as_posix())
        verdict = arms.verify_arm(Path(arm["arm_root"]), settings)
        assert verdict["accepted"] is True, verdict["reasons"]
        assert verdict["counts"]["frame_pairs"] == 3 and verdict["counts"]["saved_rows"] == 300
        receipt = {"pair_id": pair["pair_id"], "arm": arm["arm"], "run_id": arm["run_id"], "wall_s": None, "exit_status": None, "started_utc": "2026-10-04T02:23:25Z", "ended_utc": "2026-10-04T02:29:31Z", "accepted": True, "reasons": verdict["reasons"], "paths": verdict["paths"], "counts": verdict["counts"], "note": f"offline symlink of {latest_run_root}"}
        arms.write_receipt(Path(arm["arm_root"]), receipt)
    document = cli.identity_document(plan, "", arms.launch_mode(), BASE_ROOT, FACTORY_ROOT, cli.harness_repo())
    identity.write_identity(root / cli.IDENTITY_FILE, document)
    export.atomic_write_json(root / cli.JOB_DIR / cli.JOB_IDENTITY_FILE, slurm.job_identity())
    assert cli.main(["collect", "--attempt", root.as_posix()]) == cli.EXIT_VALIDATION_FAILED
    exports = root / cli.EXPORTS_DIR
    report = json.loads((exports / cli.VALIDATION_FILE).read_text(encoding="utf-8"))
    checks = {check["name"]: check for check in report["checks"]}
    assert checks["null_control"]["status"] == validate.STATUS_PASS, checks["null_control"]["details"]
    assert checks["frame_pairing"]["status"] == validate.STATUS_PASS, checks["frame_pairing"]["details"]
    assert checks["schema_valid"]["status"] == validate.STATUS_PASS, checks["schema_valid"]["details"]
    assert checks["inputs_pinned"]["status"] == validate.STATUS_PASS, checks["inputs_pinned"]["details"]
    assert checks["modes_distinguishable"]["status"] == validate.STATUS_PASS
    assert checks["divergence_trace"]["status"] == validate.STATUS_PASS
    assert checks["truth_firewall"]["status"] == validate.STATUS_NOT_APPLICABLE
    assert checks["clean_headless_export"]["status"] == validate.STATUS_NOT_RUN
    start = checks["matching_start"]
    assert start["status"] == validate.STATUS_FAIL and "problems=2" in start["details"]
    assert f"telemetry seed detected {REAL_RUN_SEED} expected {pair['launcher_seed']}" in start["details"]
    assert "true_state differs" not in start["details"] and "telemetry row 1 differs" not in start["details"]
    assert "attempt_root" not in report
    assert all(not path.startswith("/data/scratch") for check in report["checks"] for path in check["evidence"])
    # the two tables agree on the mean intensity of the same image bit for bit
    from r2p_harness import records
    frame_rows = {(r["arm"], r["mode"], r["control_step"], r["renderer_label"]): r for r in records.read_csv_rows(exports / "frame_records.csv")}
    for row in records.read_csv_rows(exports / "frame_divergence.csv"):
        assert row["mean_intensity_rasterized"] == frame_rows[(row["arm"], "replay", row["control_step"], "rasterized")]["mean_intensity"]
        assert row["mean_intensity_path_traced"] == frame_rows[(row["arm"], "replay", row["control_step"], "path_traced")]["mean_intensity"]
    leaks = {}
    for path in sorted(exports.iterdir()):
        text = path.read_text(encoding="utf-8")
        hits = [prefix for prefix in PRIVATE_PREFIXES if prefix in text]
        if hits:
            leaks[path.name] = hits
    assert leaks == {}, leaks
    receipt_doc = json.loads((exports / cli.RUN_RECEIPT_FILE).read_text(encoding="utf-8"))
    assert receipt_doc["base_identity"]["repo_dir"] == "${R2P_BASE_ROOT}"
    assert receipt_doc["harness_identity"]["package_dir"].startswith("${HARNESS_REPO}/")
    assert "${HOME}" in receipt_doc["path_tokens"]
    assert cli.main(["validate", "--attempt", root.as_posix()]) == cli.EXIT_VALIDATION_FAILED
