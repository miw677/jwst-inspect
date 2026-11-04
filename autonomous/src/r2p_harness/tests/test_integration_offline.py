"""We prove the package integrates end to end through its own command line on real launcher outputs with no GPU: plan on the real base, arrange the real arms of a finished job by symlink, judge them with the real verifier, build identity as run does, collect, validate and publish no private path."""

from __future__ import annotations

import getpass
import json
import shutil
from pathlib import Path

import pytest

from r2p_harness import arms, base, cli, export, identity, pairs, records, schema, slurm, validate

SCENARIO_KNOBS = (
    "R2P_SCENE_SOURCE", "R2P_GROUP1_SCENE_MODE", "R2P_CONTROLLER", "R2P_CHECKPOINT", "R2P_EPISODES", "R2P_MAX_STEPS",
    "R2P_ABORT_EVERY", "R2P_ABORT_TRIGGER_STEP", "R2P_DISPLAY_SPEED", "R2P_CAPTURE_EVERY", "R2P_RESOLUTION", "R2P_PT_SPP",
    "R2P_SAVE_MODE", "R2P_KEEP_EPISODES", "R2P_DEVICE", "JWST_PROJECT_SEED", "R2P_SEED_MAX", "R2P_CONFIG_SET",
    "R2P_LAUNCH_MODE", "R2P_FACTORY_ROOT", "R2P_DIVERGENCE_TOLERANCE", "R2P_IMAGE_STATS", "R2P_SATURATION_LEVEL", "R2P_REPLAY_SOURCE_ARM",
    # the survey pin and the condition flags of version 1.2
    "R2P_SURVEY_MODE", "R2P_OBSERVATION_DELAY_STEPS", "R2P_COMMAND_DELAY_STEPS", "R2P_RELATIVE_MOTION", "R2P_CW_MEAN_MOTION_RADPS", "R2P_CW_ORBIT_PERIOD_S", "R2P_PUBLISHED_THRUSTERS",
)
PRIVATE_PREFIXES = (f"/home/{getpass.getuser()}", f"/data/scratch/{getpass.getuser()}")
# the real receipt fields a finished harness job recorded for an arm, carried into the arranged receipt beside the verifier's own verdict
RUN_RECEIPT_FIELDS = ("wall_s", "exit_status", "started_utc", "ended_utc", "slurm_job_id", "pid")
# the v1.1 livestream probe keeps its accounting as sacct text beside its attempt; the first cell of its first row is the job id
PROBE_SACCT_FILE = "sacct.txt"
SACCT_SEPARATOR = "|"


@pytest.fixture(autouse=True)
def clean_knobs(monkeypatch):
    """We clear every scenario, launch and collect knob so each test starts from the documented defaults."""
    for name in SCENARIO_KNOBS:
        monkeypatch.delenv(name, raising=False)


def _plan(run_root: Path, monkeypatch, scenario: str) -> tuple[Path, dict]:
    """We plan one pair under RUN_ROOT through the command line on the configured base and return the attempt root and plan."""
    monkeypatch.setenv("R2P_RUN_ROOT", run_root.as_posix())
    assert cli.main(["plan", "--scenario", scenario, "--pairs", "1"]) == cli.EXIT_OK
    roots = [path for path in run_root.iterdir() if (path / cli.PLAN_FILE).is_file()]
    assert len(roots) == 1, roots
    return roots[0], cli.load_attempt(roots[0])


def _link_run(arm: dict, source_arm_root: Path) -> None:
    """We arrange a real arm run into the planned arm by linking its metrics folder and its image archive under the planned run id, so the output map finds both by basename."""
    source = records.find_run_dir(source_arm_root)
    run_dir = Path(arm["arm_root"]) / arms.RUN_DIR / arm["run_id"]
    run_dir.mkdir(parents=True)
    (run_dir / arms.METRICS_DIR).symlink_to(source["metrics"], target_is_directory=True)
    (run_dir / Path(source["storage_root"]).name).symlink_to(source["storage_root"], target_is_directory=True)


def _write_receipt(plan: dict, pair: dict, arm: dict, real_receipt) -> dict:
    """We judge a linked arm with the real verifier as run_arm does, holding it to the plan's survey pin, condition flags and run-config dimensions, and write its receipt, carrying the wall clock, exit status, pid and job of the real receipt when the job left one and naming who ended the launcher from its own status.json; a run that took no ECC snapshot gets none."""
    arm_root = Path(arm["arm_root"])
    verdict = arms.verify_arm(arm_root, plan["settings"], plan[pairs.BASE_KEY]["save_intervals"], plan[pairs.BASE_KEY][pairs.CONDITIONS_KEY], plan[pairs.BASE_KEY][pairs.DIMENSIONS_KEY])
    flight = arms.flight_state_at_exit(Path(verdict["paths"]["status_json"]))
    receipt = {
        "pair_id": pair["pair_id"], "arm": arm["arm"], "run_id": arm["run_id"],
        **{key: (real_receipt or {}).get(key) for key in RUN_RECEIPT_FIELDS},
        "accepted": verdict["accepted"], "reasons": verdict["reasons"], "paths": verdict["paths"], "counts": verdict["counts"],
        "conditions": verdict["conditions"], "control_ownership": verdict["control_ownership"],
        "lifecycle": arms.lifecycle_of(None, None, flight), "flight_at_exit": flight, "launched_by_harness": False,
    }
    arms.write_receipt(arm_root, receipt)
    return receipt


def _identity(root: Path, plan: dict, job_id: str) -> dict:
    """We build identity.json exactly as run does, on the base the plan recorded, and write it into the attempt root."""
    base_root = base.resolve_base_root(planned=plan[pairs.BASE_KEY]["root"])
    document = cli.identity_document(plan, job_id, arms.launch_mode(), base_root, cli.load_base_profile(root, plan), cli.harness_repo(), "")
    assert document["pin_mismatches"] == [] and document["base_tree_matches_plan"] is True
    identity.write_identity(root / cli.IDENTITY_FILE, document)
    return document


def _exports_leaks(exports: Path) -> dict:
    """We list every export file that names a private tree."""
    leaks = {}
    for path in sorted(exports.iterdir()):
        hits = [prefix for prefix in PRIVATE_PREFIXES if prefix in path.read_text(encoding="utf-8")]
        if hits:
            leaks[path.name] = hits
    return leaks


def _checks(root: Path) -> dict:
    """We read the written validation report indexed by check name."""
    report = json.loads((root / cli.EXPORTS_DIR / cli.VALIDATION_FILE).read_text(encoding="utf-8"))
    return {check["name"]: check for check in report["checks"]}


def _written_header(path: Path) -> list[str]:
    """We read the header row of one written export table."""
    return path.read_text(encoding="utf-8").splitlines()[0].split(",")


def _assert_pass_through_tables(root: Path, sources: dict, plan: dict) -> dict:
    """We require the step and episode tables to carry the harness prefix and then the source arm's launcher header verbatim, and every pair_manifest row to name that header's sha256."""
    exports = root / cli.EXPORTS_DIR
    run = records.find_run_dir(next(iter(sources.values())))
    headers = {}
    for table, source in (("step_records", run["telemetry"]), ("episode_records", run["episodes"])):
        launcher = _written_header(Path(source))
        assert _written_header(exports / f"{table}.csv") == schema.columns(table) + launcher
        headers[table] = launcher
    manifest_rows = records.read_csv_rows(exports / "pair_manifest.csv")
    assert len(manifest_rows) == len(pairs.ARMS)
    for row in manifest_rows:
        assert row["telemetry_header_sha256"] == base.header_sha256(headers["step_records"])
        assert row["episode_header_sha256"] == base.header_sha256(headers["episode_records"])
        assert row["base_tree_sha256"] == plan[pairs.BASE_KEY]["tree_sha256"] and row["base_root_source"] == plan[pairs.BASE_KEY]["root_source"]
        assert row["accepted"] == "true" and row["control_ownership"] in (base.CONTROL_AUTOMATIC, base.CONTROL_NOT_RECORDED)
    assert len({row[cli.CONDITIONS_COLUMN] for row in manifest_rows}) == 1 and manifest_rows[0][cli.CONDITIONS_COLUMN]
    return {"headers": headers, "manifest_rows": manifest_rows}


def test_public_result_relativizes_evidence_and_details(tmp_path):
    # paths under the root become relative, the root itself becomes a dot, and paths elsewhere are untouched
    root = tmp_path / "attempt"
    result = {"name": "schema_valid", "status": "pass", "details": f"inputs missing (1): {root}/job/sacct.json; root {root}", "evidence": [f"{root}/exports/a.csv", f"{root}", "/data/shared/x"]}
    public = validate.public_result(result, root)
    assert public["evidence"] == sorted({".", "/data/shared/x", "exports/a.csv"})
    assert public["details"] == "inputs missing (1): job/sacct.json; root ."
    assert result["evidence"][0].startswith(root.as_posix())


def test_public_identity_tokenizes_every_private_root():
    # the base root, the harness repo and home are replaced longest first, nested values included, while the Factory root, a team path, and relative text stay as they are
    home = Path.home().as_posix()
    factory = "/data/groups/autonomous/runs/g3_runtime_20261003/group2/src/generation"
    doc = {"base_root": f"{home}/clone/autonomous/src/jwst_code", "factory_root_effective": factory, "harness_repo": f"{home}/gittemu"}
    tokens = cli.public_path_tokens(doc)
    names = [name for _, name in tokens]
    assert set(names) == {cli.BASE_ROOT_TOKEN, cli.HARNESS_REPO_TOKEN, cli.HOME_TOKEN, cli.SCRATCH_TOKEN, cli.SCRATCH2_TOKEN}
    assert names.index(cli.HOME_TOKEN) > names.index(cli.BASE_ROOT_TOKEN) and names.index(cli.HOME_TOKEN) > names.index(cli.HARNESS_REPO_TOKEN)
    assert (f"/data/scratch/{getpass.getuser()}", cli.SCRATCH_TOKEN) in tokens
    assert (f"/data/scratch2/{getpass.getuser()}", cli.SCRATCH2_TOKEN) in tokens
    assert cli.tokenize_path(f"/data/scratch2/{getpass.getuser()}/a/b", tokens) == f"${{{cli.SCRATCH2_TOKEN}}}/a/b"
    block = {"repo_dir": doc["base_root"], "toplevel": f"{home}/clone", "nested": {"package_dir": f"{home}/gittemu/autonomous/src/r2p_harness"}, "items": [factory, "relative/path"], "status_porcelain": " M x\n", "dirty": True}
    public = cli.public_identity(block, tokens)
    assert public == {"repo_dir": "${R2P_BASE_ROOT}", "toplevel": "${HOME}/clone", "nested": {"package_dir": "${HARNESS_REPO}/autonomous/src/r2p_harness"}, "items": [factory, "relative/path"], "status_porcelain": " M x\n", "dirty": True}
    assert json.dumps(public).find(home) == -1


def test_identity_document_matches_run_shape(scratch_tmp_root, monkeypatch, base_root):
    # the shared builder yields the keys run writes, the pin mismatches it prints, the renderer digest it exports and the plan's base tree
    root, plan = _plan(scratch_tmp_root, monkeypatch, "identity_shape")
    doc = cli.identity_document(plan, "", "livestream", base_root, cli.load_base_profile(root, plan), cli.harness_repo(), "")
    assert set(doc) >= {"schema_version", "contract_version", "attempt_id", "recorded_utc", "slurm_job_id", "base_root", "base_root_source", "base_tree_sha256", "base_tree_matches_plan", "base_profile_digest", "factory_root_effective", "factory_root_requested", "harness_repo", "launch_mode", "base_identity", "harness_identity", "inputs", "renderer_settings", "renderer_settings_digest", "pin_mismatches"}
    assert doc["attempt_id"] == plan["attempt_id"] and doc["launch_mode"] == "livestream"
    assert doc["pin_mismatches"] == identity.pin_check(doc["inputs"])
    assert doc["renderer_settings_digest"] == identity.renderer_settings_digest(doc["renderer_settings"])
    assert doc["base_tree_sha256"] == plan[pairs.BASE_KEY]["tree_sha256"] and doc["base_profile_digest"] == plan[pairs.BASE_KEY]["profile_digest"]
    assert doc["factory_root_effective"] == plan[pairs.BASE_KEY][pairs.DRY_VALIDATION_KEY]["factory_root_effective"]
    assert doc["base_identity"] == doc["inputs"]["base_git"]
    assert cli.identity_summary(doc)["factory_replicator_sha256"] == doc["inputs"]["factory_replicator_sha256"]


def test_offline_v1_attempt_collects_and_passes_every_check(old_base_root, v1_arm_roots, scratch_tmp_root, monkeypatch, capsys, factory_pin_drift, old_base_factory_root):
    # change plan W10, kept as a historical lane: while Group 2's live Factory differs from the GitLab base's pin, plan refuses at identity naming each drifted file and writes nothing; otherwise the v1 proof pair (job 10451) arranged under a plan the GitLab base validated collects through the command line with pass-through tables, passes every check but clean_memory, which names the ECC snapshots that run never took, and publishes no private path
    monkeypatch.setenv("R2P_BASE_ROOT", old_base_root.path.as_posix())
    drifted = factory_pin_drift(base.run_probe(old_base_root, "profile"), old_base_factory_root)
    if drifted:
        monkeypatch.setenv("R2P_RUN_ROOT", scratch_tmp_root.as_posix())
        rc = cli.main(["plan", "--scenario", "v1_offline", "--pairs", "1"])
        out = capsys.readouterr().out
        assert rc == cli.EXIT_REFUSED and "plan refuses item=identity:pins" in out and all(f"{name}: " in out for name in drifted), out[-3000:]
        assert list(scratch_tmp_root.iterdir()) == []
        return
    v1_root = v1_arm_roots["rasterized"].parents[2]
    v1_plan = json.loads((v1_root / cli.PLAN_FILE).read_text(encoding="utf-8"))
    root, plan = _plan(scratch_tmp_root, monkeypatch, "v1_offline")
    pair = plan["pairs"][0]
    assert plan["scenario_digest"] == v1_plan["scenario_digest"]
    assert pair["pair_id"] == v1_plan["pairs"][0]["pair_id"] and pair["launcher_seed"] == v1_plan["pairs"][0]["launcher_seed"]
    for arm in pair["arms"]:
        _link_run(arm, v1_arm_roots[arm["arm"]])
        receipt = _write_receipt(plan, pair, arm, json.loads((v1_arm_roots[arm["arm"]] / arms.RECEIPT_NAME).read_text(encoding="utf-8")))
        assert receipt["accepted"] is True, receipt["reasons"]
        assert receipt["lifecycle"] == arms.LIFECYCLE_EXITED
    job_identity = json.loads((v1_root / cli.JOB_DIR / cli.JOB_IDENTITY_FILE).read_text(encoding="utf-8"))
    job_id = str(cli.first_present(job_identity, cli.JOB_ID_KEYS))
    _identity(root, plan, job_id)
    for name in (cli.JOB_IDENTITY_FILE, cli.SACCT_FILE, cli.SAMPLER_FILE):
        shutil.copyfile(v1_root / cli.JOB_DIR / name, root / cli.JOB_DIR / name)
    assert cli.main(["collect", "--attempt", root.as_posix()]) == cli.EXIT_VALIDATION_FAILED
    checks = _checks(root)
    for name, check in checks.items():
        expected = {"truth_firewall": validate.STATUS_NOT_APPLICABLE, "clean_memory": validate.STATUS_FAIL}.get(name, validate.STATUS_PASS)
        assert check["status"] == expected, f"{name}: {check['details']}"
    assert "carries no ECC snapshots before launch and after close" in checks["clean_memory"]["details"]
    assert "manifest_keys_differing=0" in checks["matching_start"]["details"]
    # the v1 arms flew from the GitLab clone while the identity hashes the GitLab base at another path, so the entry agrees relative to each base root and by content through the plan's tree
    assert "scene_entry_compared={'base_relative+content': 2}" in checks["inputs_pinned"]["details"] and f"base_tree={validate.BASE_TREE_FILE}" in checks["inputs_pinned"]["details"]
    found = _assert_pass_through_tables(root, v1_arm_roots, plan)
    assert len(found["headers"]["step_records"]) > len(base.TELEMETRY_ROLES)
    manifest_rows = found["manifest_rows"]
    assert {row["lifecycle"] for row in manifest_rows} == {arms.LIFECYCLE_EXITED} and {row["control_ownership"] for row in manifest_rows} == {base.CONTROL_NOT_RECORDED}
    assert {row["slurm_job_id"] for row in manifest_rows} == {job_id} and {row["base_root_source"] for row in manifest_rows} == {base.SOURCE_KNOB}
    # the GitLab base writes no survey field and offers no condition flag, so the rows record the inherent directional pin and the neutral values beside an empty recorded survey mode
    assert {(row["survey_mode"], row["survey_mode_planned"], row["observation_delay_steps"], row["relative_motion"], row["published_thrusters"]) for row in manifest_rows} == {("", "directional", "0", "none", "false")}
    exports = root / cli.EXPORTS_DIR
    assert _exports_leaks(exports) == {}
    receipt_doc = json.loads((exports / cli.RUN_RECEIPT_FILE).read_text(encoding="utf-8"))
    assert receipt_doc["base_identity"]["repo_dir"] == "${R2P_BASE_ROOT}" and receipt_doc["base"]["root"] == "${R2P_BASE_ROOT}"
    assert receipt_doc["harness_identity"]["package_dir"].startswith("${HARNESS_REPO}/") and "${HOME}" in receipt_doc["path_tokens"]
    for entry in receipt_doc["arms"]:
        real = json.loads((v1_arm_roots[entry["arm"]] / arms.RECEIPT_NAME).read_text(encoding="utf-8"))
        assert entry["wall_s"] == real["wall_s"] and entry["lifecycle"] == arms.LIFECYCLE_EXITED
        assert entry["gpu_peak_process_mib"] is not None and entry["max_rss_kib"] is not None and entry["ecc"] is None
    assert cli.main(["validate", "--attempt", root.as_posix()]) == cli.EXIT_VALIDATION_FAILED


def test_offline_v11_attempt_is_refused_for_the_survey_it_flew(v11_base_root, probe_arm_roots, scratch_tmp_root, monkeypatch):
    # the in-tree livestream arm (job 11103) stands for both arms of its own pair under a plan the GitTemu base it flew validated; the probe flew that base's default regional survey, so the receipts run_arm would write reject both arms by name, collect exits 1, and inputs_pinned names the survey of every arm from its own manifest
    monkeypatch.setenv("R2P_BASE_ROOT", v11_base_root.path.as_posix())
    source = probe_arm_roots["livestream"]
    source_root = source.parents[2]
    source_plan = json.loads((source_root / cli.PLAN_FILE).read_text(encoding="utf-8"))
    monkeypatch.setenv("R2P_MAX_STEPS", str(source_plan["settings"]["max_steps"]))
    root, plan = _plan(scratch_tmp_root, monkeypatch, "v11_offline")
    pair = plan["pairs"][0]
    # pinning regions instead would name survey_mode in the digest, so the plan could not reproduce the seeds the probe flew
    assert plan["settings"] == source_plan["settings"] and pair["pair_id"] == source_plan["pairs"][0]["pair_id"]
    field = ".".join(base.MANIFEST_FIELDS["survey_mode"])
    survey_reason = f"planned condition survey_mode: manifest {field} detected 'regions' expected the planned 'directional' (rule equal); the base flew another survey_mode than the plan pins"
    for arm in pair["arms"]:
        _link_run(arm, source)
        receipt = _write_receipt(plan, pair, arm, None)
        assert receipt["accepted"] is False and receipt["reasons"] == [survey_reason], receipt["reasons"]
    job_id = (source_root / PROBE_SACCT_FILE).read_text(encoding="utf-8").splitlines()[1].split(SACCT_SEPARATOR)[0]
    _identity(root, plan, job_id)
    export.atomic_write_json(root / cli.JOB_DIR / cli.JOB_IDENTITY_FILE, {"job_id": job_id})
    sacct_rows = slurm.sacct_rows(job_id)
    if sacct_rows:
        export.atomic_write_json(root / cli.JOB_DIR / cli.SACCT_FILE, sacct_rows)
    assert cli.main(["collect", "--attempt", root.as_posix()]) == cli.EXIT_VALIDATION_FAILED
    checks = _checks(root)
    export_check = checks["clean_headless_export"]
    assert export_check["status"] == validate.STATUS_FAIL and "accepted=0" in export_check["details"] and survey_reason in export_check["details"]
    pinned = checks["inputs_pinned"]
    assert pinned["status"] == validate.STATUS_FAIL and f"problems={len(pairs.ARMS)}" in pinned["details"]
    assert "scene_entry_compared={'same_path+content': 2}" in pinned["details"]
    for arm in pair["arms"]:
        assert f"pair {pair['pair_id']} arm {arm['arm']}: planned condition survey_mode: manifest {field} detected 'regions' expected the planned 'directional' (rule equal, {base.CONDITION_DIFFERS})" in pinned["details"]
    manifest_rows = records.read_csv_rows(root / cli.EXPORTS_DIR / "pair_manifest.csv")
    assert len(manifest_rows) == len(pairs.ARMS)
    for row in manifest_rows:
        assert row["accepted"] == "false" and survey_reason in row["acceptance_reasons"]
        assert (row["survey_mode"], row["survey_mode_planned"]) == ("regions", "directional")
    assert records.read_csv_rows(root / cli.EXPORTS_DIR / "step_records.csv") == []
    assert _exports_leaks(root / cli.EXPORTS_DIR) == {}
