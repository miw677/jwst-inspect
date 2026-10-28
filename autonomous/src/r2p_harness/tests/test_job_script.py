"""We test the job script's own helpers in bash against stored and live scheduler records and a plan built by the real CLI, and its refusals before any work, starting no job and touching no GPU."""

from __future__ import annotations

import getpass
import json
import os
import re
import shutil
import subprocess
from pathlib import Path

import pytest

from r2p_harness import arms, base, cli, pairs, slurm

SRC = Path(__file__).resolve().parents[2]
JOB_SCRIPT = SRC.parent / "sbatch" / "r2p_pairs.sbatch"
# every member job on this card holds gres/shard:user=<n>, and the node lists that type once (V1/job/sacct.json, the P sacct.txt files)
SHARD_TYPE_ENTRY = re.compile(r"^shard:user:\d+$")
ALLOC_SHARD_COUNT = re.compile(r"(?:^|,)gres/shard:user=(\d+)(?:,|$)")
# a CPU-only job of ours whose sacct row stayed empty for its first second while the controller already held its AllocTRES (W11 evidence)
CPU_JOB_ID = "11207"
W11_EVIDENCE = Path(os.environ.get("R2P_TEST_W11_EVIDENCE") or f"/data/scratch/{getpass.getuser()}/jwst_output/r2p_harness/_w11_evidence")
CPU_JOB_RECORD = "job_11207_accounting.txt"
CPU_JOB_SACCT_READS = "cpu_sacct_read.log"
# the knobs a plan resolves that are kept so the attempt is planned on the base under test with its interpreter; every other plan knob is cleared to its default
KEPT_KNOBS = ("R2P_BASE_ROOT", "R2P_ISAACLAB_ROOT", *base.BASE_READ_ENV)
PLAN_INPUT_LINES = 7
SELECT_LINES = 3
ALLOCATION_LINES = 5
EXIT_USAGE = 64
EXIT_REFUSED = 3
PRIVATE_PREFIXES = (f"/home/{getpass.getuser()}", f"/data/scratch/{getpass.getuser()}")
# select_gres_entry flattens the newlines of free text it quotes with this joiner
LINE_JOINER = ";"
# the job knob that leaves cli collect and cli receipt to a cpu-partition job; read only by the job script, documented default 1
COLLECT_KNOB = "R2P_COLLECT_IN_JOB"


def _bash(function: str, *args: str, env: dict | None = None, stdin: str | None = None) -> subprocess.CompletedProcess:
    """We source the job script without running main and call one of its functions with ARGS."""
    if shutil.which("bash") is None:
        pytest.fail("bash is not on PATH, so the job script cannot be exercised")
    command = ["bash", "-c", 'source "$1"; shift; fn="$1"; shift; "${fn}" "$@"', "_", JOB_SCRIPT.as_posix(), function, *args]
    result = subprocess.run(command, input=stdin, capture_output=True, text=True, check=False, env=env)
    print(f"job_script {function} exit={result.returncode} stdout_lines={len(result.stdout.splitlines())} stderr_tail={result.stderr.strip()[-300:]!r}", flush=True)
    return result


def _selected(node_gres: str, alloc_tres: str) -> tuple[str, str, str]:
    """We run select_gres_entry and return its entry, count and reason lines."""
    result = _bash("select_gres_entry", node_gres, alloc_tres)
    assert result.returncode == 0, result.stderr
    lines = result.stdout.split("\n")
    assert len(lines) == SELECT_LINES + 1 and lines[-1] == "", result.stdout
    return lines[0], lines[1], lines[2]


def _pipe_rows(text: str) -> list[dict]:
    """We read pipe-delimited sacct text with a header row into one dict per row."""
    lines = [line for line in text.splitlines() if line.strip()]
    header = lines[0].split("|")
    return [dict(zip(header, line.split("|"))) for line in lines[1:]]


def _v1_job(v1_arm_roots) -> Path:
    """We return the job folder of the v1 proof attempt, the parent of its pairs folder."""
    return v1_arm_roots["rasterized"].parents[2] / "job"


def _live_node_gres() -> str:
    """We read the live node GRES list the way the job script does, skipping when sinfo is unavailable."""
    if shutil.which("sinfo") is None:
        pytest.skip("sinfo is not on PATH on this host")
    result = subprocess.run(["sinfo", "-h", "-o", "%G"], capture_output=True, text=True, check=False)
    if result.returncode != 0 or not result.stdout.strip():
        pytest.skip(f"sinfo gave no node GRES list: exit={result.returncode} stderr={result.stderr.strip()!r}")
    return result.stdout.strip()


def _tree_listing(root: Path) -> list[str]:
    """We list every path under ROOT relative to it, the evidence that a refusal wrote nothing."""
    return sorted(path.relative_to(root).as_posix() for path in root.rglob("*"))


@pytest.fixture
def planned_attempt(base_root, scratch_tmp_root, monkeypatch, capsys) -> tuple[Path, dict]:
    """We plan one default attempt on the base under test through the CLI under private scratch and return its root and plan."""
    for name in cli.PLAN_KNOBS:
        if name not in KEPT_KNOBS:
            monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("R2P_RUN_ROOT", scratch_tmp_root.as_posix())
    rc = cli.main(["plan", "--scenario", "jwst_nominal", "--pairs", "1"])
    out = capsys.readouterr().out
    assert rc == cli.EXIT_OK, out[-3000:]
    roots = sorted(scratch_tmp_root.iterdir())
    assert len(roots) == 1, roots
    return roots[0], cli.load_attempt(roots[0])


def test_job_script_parses_and_reads_no_base_root_of_its_own():
    # change plan W11: bash -n passes, R2P_BASE_ROOT is neither defaulted nor exported, the retired roots are not consulted, frames come from expected_frame_pairs and the count from AllocTRES
    result = subprocess.run(["bash", "-n", JOB_SCRIPT.as_posix()], capture_output=True, text=True, check=False)
    assert result.returncode == 0, result.stderr
    script = JOB_SCRIPT.read_text(encoding="utf-8")
    assert not re.search(r"^\s*(?:local\s+|export\s+)?R2P_BASE_ROOT=", script, re.MULTILINE)
    assert not re.search(r"^\s*export\b[^\n]*\bR2P_BASE_ROOT\b", script, re.MULTILINE)
    assert "INSPECTION_ROOT" not in script and "/jwst_inspect/" not in script
    assert "arms.expected_frame_pairs(plan)" in script and "archived_steps" not in script
    assert 'allocation_gres "${SLURM_JOB_ID}"' in script and 'sacct -j "${job_id}" -X -n -P -o AllocTRES' in script
    assert '--identity "shards=${alloc_shards}"' in script and '"shards=${SLURM_SHARDS_ON_NODE' not in script
    # the sizing record's worker count comes from plan.json through plan_inputs, never from the job environment, sourced from a measured ladder or recorded as unmeasured, never as a protocol value, and every heartbeat carries the volatile ECC counts
    assert 'workers=${planned_workers}:prior_probe:${R2P_WORKERS_LADDER_RECORD}' in script and 'workers=${planned_workers}:derived:' in script and "unmeasured" in script
    assert 'workers=${planned_workers}:protocol:' not in script and "workers=${R2P_ARM_WORKERS" not in script
    assert 'echo "E $(nvidia-smi --query-gpu=ecc.errors.corrected.volatile.total,ecc.errors.uncorrected.volatile.total --format=csv,noheader)"' in script
    # the GitTemu gate refuses private path literals, and the project prose rules refuse tabs and em dashes
    assert not any(prefix in script for prefix in PRIVATE_PREFIXES)
    assert "\t" not in script and "\u2014" not in script


def test_select_gres_entry_names_the_allocated_type_from_the_v1_job_record(v1_arm_roots):
    # job 10451 recorded the whole node list as device.gres and its own AllocTRES in sacct.json; the helper picks the one shard:user entry and the recorded count
    job = _v1_job(v1_arm_roots)
    sizing = json.loads((job / "sizing.json").read_text(encoding="utf-8"))
    node_gres = sizing["device"]["gres"]
    rows = json.loads((job / "sacct.json").read_text(encoding="utf-8"))
    assert rows, job / "sacct.json"
    for row in rows:
        entry, count, reason = _selected(node_gres, row["AllocTRES"])
        assert SHARD_TYPE_ENTRY.match(entry) and entry in node_gres.split(",") and entry != node_gres, (entry, node_gres)
        assert count == ALLOC_SHARD_COUNT.search(row["AllocTRES"]).group(1) == sizing["identity"]["shards"], (row["JobID"], count)
        assert reason == ""


def test_select_gres_entry_matches_the_live_node_list_for_every_probe_job(probe_arm_roots):
    # the v1.1 probe jobs 11099, 11103 and 11109 kept their sacct rows beside the attempts; each row resolves against the live node list to one entry and its count
    node_gres = _live_node_gres()
    some_arm = next(iter(probe_arm_roots.values()))
    texts = [root.parents[2] / "sacct.txt" for root in probe_arm_roots.values()]
    texts.append(some_arm.parents[4] / "sacct_11099_harness.txt")
    checked = 0
    for path in texts:
        if not path.is_file():
            pytest.skip(f"real artifact absent: {path}")
        for row in _pipe_rows(path.read_text(encoding="utf-8")):
            entry, count, reason = _selected(node_gres, row["AllocTRES"])
            assert SHARD_TYPE_ENTRY.match(entry) and reason == "", (row["JobID"], entry, reason)
            assert count == ALLOC_SHARD_COUNT.search(row["AllocTRES"]).group(1), (row["JobID"], count)
            checked += 1
    assert checked >= len(texts), checked


def test_select_gres_entry_reports_unknown_with_its_reason_for_a_real_cpu_job(v1_arm_roots):
    # job 11207 held no shard: its accounting row and the empty row read at its start both give unknown for entry and count with a named reason
    node_gres = json.loads((_v1_job(v1_arm_roots) / "sizing.json").read_text(encoding="utf-8"))["device"]["gres"]
    rows = [row for row in slurm.sacct_rows(CPU_JOB_ID) if row["JobID"] == CPU_JOB_ID]
    if not rows:
        pytest.skip(f"sacct holds no allocation row for job {CPU_JOB_ID} on this host")
    entry, count, reason = _selected(node_gres, rows[0]["AllocTRES"])
    assert (entry, count) == ("unknown", "unknown")
    assert "holds 0 typed gres/shard:<type>=<n> items" in reason and rows[0]["AllocTRES"] in reason
    entry, count, reason = _selected(node_gres, "")
    assert (entry, count) == ("unknown", "unknown") and "AllocTRES '' holds 0" in reason


def test_select_gres_entry_keeps_three_lines_for_a_two_line_alloc_tres(v1_arm_roots):
    # sacct without -X prints job 10451's allocation and step rows as two lines with one typed item each; the refusal quotes both on one line, so no field after the reason moves
    job = _v1_job(v1_arm_roots)
    node_gres = json.loads((job / "sizing.json").read_text(encoding="utf-8"))["device"]["gres"]
    rows = json.loads((job / "sacct.json").read_text(encoding="utf-8"))
    typed = [row for row in rows if ALLOC_SHARD_COUNT.search(row["AllocTRES"])]
    assert len(typed) > 1, job / "sacct.json"
    entry, count, reason = _selected(node_gres, "\n".join(row["AllocTRES"] for row in rows))
    assert (entry, count) == ("unknown", "unknown")
    assert f"holds {len(typed)} typed gres/shard:<type>=<n> items" in reason and LINE_JOINER.join(row["AllocTRES"] for row in rows) in reason, reason


def test_allocation_gres_reads_the_v1_job_from_accounting(v1_arm_roots):
    # the scheduler still holds job 10451, so the job's own read path takes AllocTRES from sacct and names the shard:user entry and the recorded count
    if shutil.which("sacct") is None or shutil.which("sinfo") is None:
        pytest.skip("sacct or sinfo is not on PATH on this host")
    job = _v1_job(v1_arm_roots)
    sizing = json.loads((job / "sizing.json").read_text(encoding="utf-8"))
    allocation = [row for row in json.loads((job / "sacct.json").read_text(encoding="utf-8")) if row["JobID"] == sizing["identity"]["job_id"]]
    assert len(allocation) == 1, job / "sacct.json"
    result = _bash("allocation_gres", allocation[0]["JobID"], allocation[0]["NodeList"])
    assert result.returncode == 0, result.stderr
    lines = result.stdout.split("\n")
    assert len(lines) == ALLOCATION_LINES + 1 and lines[-1] == "", result.stdout
    entry, count, reason, alloc_tres, source = lines[:ALLOCATION_LINES]
    if not alloc_tres:
        pytest.skip(f"the scheduler no longer holds job {allocation[0]['JobID']}: {result.stderr.strip()!r}")
    assert (source, alloc_tres) == ("sacct", allocation[0]["AllocTRES"])
    assert SHARD_TYPE_ENTRY.match(entry) and count == sizing["identity"]["shards"] and reason == "", lines
    assert f"r2p_pairs gres read job_id={allocation[0]['JobID']}" in result.stderr and "alloc_source=sacct" in result.stderr


def test_allocation_gres_inside_this_allocation_agrees_with_the_controller():
    # inside a real allocation the helper's AllocTRES equals the controller's, whichever tool supplied it; on a login session there is no own job to read
    job_id = os.environ.get("SLURM_JOB_ID")
    if not job_id:
        pytest.skip("SLURM_JOB_ID is unset, so this session is not inside an allocation and has no own AllocTRES")
    result = _bash("allocation_gres", job_id, os.environ.get("SLURMD_NODENAME", ""))
    assert result.returncode == 0, result.stderr
    entry, count, reason, alloc_tres, source = result.stdout.split("\n")[:ALLOCATION_LINES]
    controller = subprocess.run(["bash", "-c", 'source "$1"; scontrol show job "$2" | parse_scontrol_alloc_tres', "_", JOB_SCRIPT.as_posix(), job_id], capture_output=True, text=True, check=False).stdout.strip()
    assert source in ("sacct", "scontrol") and set(alloc_tres.split(",")) == set(controller.split(",")), (source, alloc_tres, controller)
    assert (reason == "") == (entry != "unknown"), (entry, count, reason)


def test_scontrol_fallback_reads_the_controller_alloc_tres_of_a_real_job():
    # the stored controller view of job 11207 parses to the TRES its accounting row holds, and the reads inside that job at its start were empty, the case the fallback serves
    record = W11_EVIDENCE / CPU_JOB_RECORD
    reads = W11_EVIDENCE / CPU_JOB_SACCT_READS
    for path in (record, reads):
        if not path.is_file():
            pytest.skip(f"real artifact absent: {path}")
    sacct_text, _sep, scontrol_text = record.read_text(encoding="utf-8").partition("\n\n")
    allocation = [row for row in _pipe_rows(sacct_text) if row["JobID"] == CPU_JOB_ID]
    assert len(allocation) == 1, sacct_text
    result = _bash("parse_scontrol_alloc_tres", stdin=scontrol_text)
    assert result.returncode == 0, result.stderr
    parsed = result.stdout.strip()
    assert parsed and set(parsed.split(",")) == set(allocation[0]["AllocTRES"].split(",")), (parsed, allocation[0]["AllocTRES"])
    empty_reads = re.findall(r"sacct read \d+ at \S+: \[\] exit=0", reads.read_text(encoding="utf-8"))
    assert empty_reads, reads


def test_plan_inputs_reads_a_planned_attempt_as_the_harness_does(planned_attempt):
    # the job's plan helper, run by the Isaac Lab interpreter the job uses, returns the frame count of arms.expected_frame_pairs, the render settings, the planned base root and the launch mode and worker count the plan sealed, whatever the job environment defaults to, and refuses a job environment that sets another sealed value
    root, plan = planned_attempt
    expected_frames = arms.expected_frame_pairs(plan)
    block = plan["base"]
    env = {name: value for name, value in os.environ.items() if name not in arms.ARGV_KNOBS}
    result = _bash("plan_inputs", base.interpreter().as_posix(), SRC.as_posix(), (root / cli.PLAN_FILE).as_posix(), env=env)
    assert result.returncode == 0, result.stderr[-3000:]
    lines = result.stdout.splitlines()
    assert len(lines) == PLAN_INPUT_LINES, result.stdout
    settings = plan["settings"]
    snapshot = plan["knob_snapshot"]
    assert lines == [str(expected_frames), f"{settings['resolution_w']}x{settings['resolution_h']}", str(settings["pt_spp"]), block["root"], block["root_source"], snapshot["R2P_LAUNCH_MODE"], str(snapshot[arms.ARM_WORKERS_KNOB])]
    assert expected_frames > 0 and "r2p_pairs planned knobs" in result.stderr
    other = "livestream" if snapshot["R2P_LAUNCH_MODE"] != "livestream" else "viz_kit"
    refused = _bash("plan_inputs", base.interpreter().as_posix(), SRC.as_posix(), (root / cli.PLAN_FILE).as_posix(), env={**env, "R2P_LAUNCH_MODE": other})
    assert refused.returncode == EXIT_REFUSED and refused.stdout == ""
    assert f"R2P_LAUNCH_MODE: the environment sets {other!r} but plan.json sealed {snapshot['R2P_LAUNCH_MODE']!r}" in refused.stderr and "Traceback" not in refused.stderr
    # the helper's own evidence line goes to the job log on stderr, never among the values the script reads back
    assert f"frame_pairs={expected_frames}" in result.stderr and "expected_frame_pairs" not in result.stdout


def test_plan_inputs_refuses_a_v1_plan_in_one_line(v1_arm_roots):
    # a v1 plan carries no base block, so the helper exits 3 naming it and prints no values
    plan_path = v1_arm_roots["rasterized"].parents[2] / cli.PLAN_FILE
    result = _bash("plan_inputs", base.interpreter().as_posix(), SRC.as_posix(), plan_path.as_posix())
    assert result.returncode == EXIT_REFUSED and result.stdout == ""
    assert f"r2p_pairs plan inputs refused plan={plan_path}: ValueError:" in result.stderr and "has no base block" in result.stderr
    assert "Traceback" not in result.stderr


def test_main_refuses_outside_an_allocation_and_writes_nothing(planned_attempt):
    # a shell without SLURM_JOB_ID, the login session, is refused with exit 64 before the job folder is touched
    root, _plan = planned_attempt
    env = {name: value for name, value in os.environ.items() if name != "SLURM_JOB_ID"}
    before = _tree_listing(root)
    result = subprocess.run(["bash", JOB_SCRIPT.as_posix(), root.as_posix()], capture_output=True, text=True, check=False, env=env)
    print(f"job_script main exit={result.returncode} stdout={result.stdout.strip()!r}", flush=True)
    assert result.returncode == EXIT_USAGE
    assert "r2p_pairs refuses to run outside a Slurm allocation: SLURM_JOB_ID is unset" in result.stdout
    assert _tree_listing(root) == before


def test_main_refuses_an_attempt_without_a_plan_inside_an_allocation(scratch_tmp_root):
    # inside a real allocation, a root without plan.json is refused with exit 64 before anything is written; on a login session this branch is unreachable
    if not os.environ.get("SLURM_JOB_ID"):
        pytest.skip("SLURM_JOB_ID is unset, so this session is not inside an allocation and the plan check is never reached")
    result = subprocess.run(["bash", JOB_SCRIPT.as_posix(), scratch_tmp_root.as_posix()], capture_output=True, text=True, check=False)
    assert result.returncode == EXIT_USAGE
    assert f"r2p_pairs expects an attempt root with plan.json as its first argument, detected '{scratch_tmp_root}'" in result.stdout
    assert _tree_listing(scratch_tmp_root) == []


def test_collect_knob_defaults_to_the_in_job_collect_and_is_read_only_by_the_job_script():
    # README section 3: one documented default of 1, refused outside 0 and 1, never exported, and the in-job collect runs only under 1, so a job submitted without the knob runs the commands it ran before
    script = JOB_SCRIPT.read_text(encoding="utf-8")
    assert script.count(f'{COLLECT_KNOB}="${{{COLLECT_KNOB}:-1}}"') == 1
    assert not re.search(rf"^\s*export\b[^\n]*\b{COLLECT_KNOB}\b", script, re.MULTILINE)
    assert f'if [[ "${{{COLLECT_KNOB}}}" != 0 && "${{{COLLECT_KNOB}}}" != 1 ]]; then' in script and "exit 64" in script
    guarded = script.index(f'if [[ "${{{COLLECT_KNOB}}}" == 1 ]]; then')
    collect = script.index('exec "${py}" -m r2p_harness.cli collect --attempt "${attempt_root}"')
    deferred = script.index('collect_deferred_line "${SLURM_JOB_ID}" "${harness_src}" "${py}" "${attempt_root}"')
    assert guarded < collect < deferred
    assert script.count("r2p_harness.cli collect --attempt") == 2 and 'local collect_start collect_exit="deferred"' in script
    # the knob shapes no plan, digest, snapshot or arm record: no harness module reads it and no plan or base knob list names it
    package = Path(cli.__file__).resolve().parent
    assert not [path.name for path in package.glob("*.py") if COLLECT_KNOB in path.read_text(encoding="utf-8")]
    assert COLLECT_KNOB not in (*cli.PLAN_KNOBS, *cli.GATE_PLAN_KNOBS, *cli.SEED_GUARD_KNOBS, *base.BASE_READ_ENV, *arms.ARGV_KNOBS)


@pytest.mark.parametrize(("run_exit", "collect_exit", "expected"), [("0", "deferred", "0"), ("1", "deferred", "1"), ("0", "0", "0"), ("0", "1", "1"), ("2", "0", "2"), ("1", "3", "1")])
def test_job_exit_code_is_the_runs_own_when_the_collect_was_deferred(run_exit, collect_exit, expected):
    # a deferred collect never reports a collect exit it did not have; with the collect in the job the code is the collect's unless the run failed, as before the knob
    result = _bash("job_exit_code", run_exit, collect_exit)
    assert result.returncode == 0 and result.stdout == f"{expected}\n", result.stdout


def test_collect_deferred_line_names_the_exact_cpu_commands():
    # the deferred line names the job, the harness source, the interpreter and the attempt of the collect and receipt that follow on the cpu partition
    result = _bash("collect_deferred_line", "28200", "/clone/autonomous/src", "/env/bin/python", "/scratch/attempt")
    assert result.returncode == 0 and len(result.stdout.splitlines()) == 1
    line = result.stdout.strip()
    assert line.startswith(f"r2p_pairs collect deferred {COLLECT_KNOB}=0:")
    assert "cd /clone/autonomous/src && R2P_ATTEMPT_LOCK=1 /env/bin/python -m r2p_harness.cli collect --attempt /scratch/attempt; R2P_ATTEMPT_LOCK=1 /env/bin/python -m r2p_harness.cli receipt --attempt /scratch/attempt" in line
    assert "after job 28200 has ended" in line and "--dependency=afterany:28200" in line and "no --gres" in line
    # a submitter such as G01's step 7d may already have queued the collect, and the lock refuses a second one while the first holds the attempt
    assert "may already have queued that job" in line and "check squeue first" in line and "a second collect refuses" in line


@pytest.mark.parametrize(("collect_exit", "report", "expected"), [("deferred", "pass", "deferred"), ("deferred", "fail", "deferred"), ("deferred", None, "deferred"), ("0", "pass", "pass"), ("1", "fail", "fail"), ("0", None, "absent")])
def test_report_overall_never_reads_a_stale_report_when_the_collect_was_deferred(tmp_path, collect_exit, report, expected):
    # a report under exports/ left by an earlier collect belongs to other arms, so a deferred collect reports deferred whatever it says; an in-job collect reports its own report's overall, or absent without one, as before the knob
    path = tmp_path / "validation_report.json"
    if report is not None:
        path.write_text(json.dumps({"overall": report}), encoding="utf-8")
    result = _bash("report_overall", collect_exit, path.as_posix(), shutil.which("python3") or "python3")
    assert result.returncode == 0 and result.stdout == f"{expected}\n", (result.stdout, result.stderr)


def test_main_takes_the_done_lines_verdict_from_report_overall():
    # the done line's validation_overall is report_overall's output, and the provisional line is printed only for an in-job collect, so the in-job job log reads as before
    script = JOB_SCRIPT.read_text(encoding="utf-8")
    assert script.count('overall="$(report_overall "${collect_exit}" "${report}" "${py}")"') == 1
    assert 'if [[ "${collect_exit}" != deferred && ! -f "${job_dir}/sacct.json" ]]; then' in script
    assert script.index("report_overall \"${collect_exit}\"") < script.index('echo "r2p_pairs done job_id=${SLURM_JOB_ID}')


def test_main_refuses_a_malformed_collect_knob_inside_an_allocation_and_writes_nothing(planned_attempt):
    # inside a real allocation, a value other than 0 or 1 is refused with exit 64 before the job folder is touched; on a login session this branch is unreachable
    if not os.environ.get("SLURM_JOB_ID"):
        pytest.skip("SLURM_JOB_ID is unset, so this session is not inside an allocation and the knob check is never reached")
    root, _plan = planned_attempt
    before = _tree_listing(root)
    result = subprocess.run(["bash", JOB_SCRIPT.as_posix(), root.as_posix()], capture_output=True, text=True, check=False, env={**os.environ, COLLECT_KNOB: "no"})
    print(f"job_script main exit={result.returncode} stdout={result.stdout.strip()!r}", flush=True)
    assert result.returncode == EXIT_USAGE
    assert f"r2p_pairs refuses {COLLECT_KNOB}='no': expected 1" in result.stdout
    assert _tree_listing(root) == before


def test_a_plan_made_with_the_collect_knob_set_equals_one_made_without(base_root, scratch_tmp_root, monkeypatch, capsys):
    # cli plan never reads the knob: two plans of one scenario at one attempt root, the knob unset and then 0, agree in every field but the creation time, and neither snapshot names it
    for name in cli.PLAN_KNOBS:
        if name not in KEPT_KNOBS:
            monkeypatch.delenv(name, raising=False)
    run_root = scratch_tmp_root / "runs"
    monkeypatch.setenv("R2P_RUN_ROOT", run_root.as_posix())
    # every arm argv names the attempt root, so both plans are made at one attempt id, the first moved aside before the second is planned
    attempt_id = pairs.new_attempt_id()
    monkeypatch.setattr(pairs, "new_attempt_id", lambda now_utc=None: attempt_id)
    plans, trees = {}, {}
    for label, value in (("unset", None), ("deferred", "0")):
        if value is None:
            monkeypatch.delenv(COLLECT_KNOB, raising=False)
        else:
            monkeypatch.setenv(COLLECT_KNOB, value)
        rc = cli.main(["plan", "--scenario", "jwst_nominal", "--pairs", "1"])
        out = capsys.readouterr().out
        assert rc == cli.EXIT_OK, out[-3000:]
        root = run_root / attempt_id
        doc = json.loads((root / cli.PLAN_FILE).read_text(encoding="utf-8"))
        assert COLLECT_KNOB not in doc["knob_snapshot"] and doc["attempt_root"] == root.as_posix()
        doc.pop("created_utc")
        plans[label] = json.dumps(doc, sort_keys=True)
        trees[label] = (root / cli.BASE_TREE_FILE).read_bytes()
        shutil.move(root.as_posix(), (scratch_tmp_root / label).as_posix())
    assert plans["unset"] == plans["deferred"]
    assert trees["unset"] == trees["deferred"]
