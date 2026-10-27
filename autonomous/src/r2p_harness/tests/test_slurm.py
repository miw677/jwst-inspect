"""We test the scheduler helpers against a real sampler file, the driver's own device table and real accounting, never touching a GPU or starting a job."""

from __future__ import annotations

import os
import re
import shutil
from pathlib import Path

import pytest

from r2p_harness import arms, slurm

README_SACCT_FIELDS = (
    "JobID", "JobName", "Partition", "QOS", "State", "ExitCode", "DerivedExitCode", "Submit", "Start", "End", "Elapsed",
    "ElapsedRaw", "Timelimit", "AllocTRES", "ReqTRES", "NCPUS", "ReqMem", "NodeList", "WorkDir", "SubmitLine", "MaxRSS",
    "TotalCPU", "TRESUsageInMax",
)
# job 10038 is the latest-code capture run R2_factoryroot_20261004T022312Z (agent4.md, question set 1, section 1; agent2.md, question set 5, section 6)
R2_JOB_ID = "10038"
# the P1 sampler file's one compute process and its peaks (agent2.md, question set 5, section 6)
P1_PID = "2643056"
P1_PROCESS_PEAK_MIB = 4383
P1_DEVICE_PEAK_MIB = 5446
P1_UTIL_MAX_PCT = 21
DEVICE_ROW = re.compile(r"^(\d+)\s*%,\s*\d+\s*MiB\s*$")
STAMP_ROW = re.compile(r"^T\s+\d+\s*$")
# the site shard env names the team card's device node; its minor number must appear in the driver table (agent2.md, question set 5, section 4)
SHARD_ENV = Path("/data/shared/gpu-shard.env")
SHARD_DEVICE_LINE = re.compile(r"^GPU_SHARD_DEVICE=/dev/nvidia(\d+)\s*$")
# the row the ECC query printed inside Slurm job 26427 on one shard of the team card, run before the harness relied on the field names (standard section 17)
ECC_ROW_JOB_26427 = "GPU-0663d34b-8e26-1cbf-1839-95829593d38c, Enabled, 0, 0, 0, No, No"
UUID_FORM = re.compile(r"^GPU-[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}$")


@pytest.fixture
def driver_table() -> dict:
    """We read the real driver device table and skip when procfs does not expose it."""
    if not slurm.DRIVER_GPUS_PROC.is_dir():
        pytest.skip(f"driver table absent: {slurm.DRIVER_GPUS_PROC}")
    table = slurm.driver_gpus()
    if not table:
        pytest.skip(f"driver table empty under {slurm.DRIVER_GPUS_PROC}")
    return table


def _rows_from(table: dict) -> list[dict]:
    """We shape the driver table into the row dicts query_gpus returns, carrying the real uuids and models."""
    return [{"uuid": entry["uuid"], "name": entry["model"], "memory_total_mib": None, "driver_version": None} for _minor, entry in sorted(table.items())]


def test_sacct_fields_match_readme():
    # README section 6 fixes the sacct field list verbatim
    assert slurm.SACCT_FIELDS == README_SACCT_FIELDS


def test_sampler_queries_match_probe_scripts():
    # the probe scripts wrote their files with these two queries, so new sampler files parse the same way
    assert slurm.COMPUTE_APPS_QUERY == "pid,used_memory"
    assert slurm.DEVICE_QUERY == "utilization.gpu,memory.used"
    assert slurm.GPU_QUERY_FIELDS == ("uuid", "name", "memory.total", "driver_version")


def test_kill_grace_knob_default_override_and_refusal(monkeypatch):
    # the one grace definition reads R2P_KILL_GRACE_S with its documented default and refuses a negative window
    monkeypatch.delenv(slurm.KILL_GRACE_KNOB, raising=False)
    assert slurm.kill_grace_s() == slurm.KILL_GRACE_DEFAULT_S == 60.0
    monkeypatch.setenv(slurm.KILL_GRACE_KNOB, "2.5")
    assert slurm.kill_grace_s() == 2.5
    monkeypatch.setenv(slurm.KILL_GRACE_KNOB, "-3")
    with pytest.raises(ValueError, match="must be non-negative"):
        slurm.kill_grace_s()


def test_job_identity_outside_job(monkeypatch):
    # with no SLURM_JOB_ID the identity says inside_job False and leaves every other field None rather than probing devices
    monkeypatch.delenv("SLURM_JOB_ID", raising=False)
    identity = slurm.job_identity()
    assert set(identity) == set(slurm.IDENTITY_KEYS)
    assert identity["inside_job"] is False
    others = {key: value for key, value in identity.items() if key != "inside_job"}
    assert all(value is None for value in others.values()), others
    assert {"gpu_granted_via", "budget_source"} <= set(slurm.IDENTITY_KEYS)


def test_parse_cuda_visible_devices():
    # None and the empty string are no pin, tokens are stripped, and empty tokens vanish
    assert slurm.parse_cuda_visible_devices(None) == []
    assert slurm.parse_cuda_visible_devices("") == []
    assert slurm.parse_cuda_visible_devices("0") == ["0"]
    assert slurm.parse_cuda_visible_devices(" GPU-abc , 1,") == ["GPU-abc", "1"]


def test_driver_table_reads_real_procfs(driver_table):
    # every card in the driver table carries a well formed uuid and the team card's device node from the site shard env is one of its minors
    for minor, entry in driver_table.items():
        assert isinstance(minor, int) and UUID_FORM.match(entry["uuid"]), entry
        assert entry["model"] and entry["bus_id"]
    if not SHARD_ENV.is_file():
        pytest.skip(f"site shard env absent: {SHARD_ENV}")
    minors = [int(match.group(1)) for match in (SHARD_DEVICE_LINE.match(line.strip()) for line in SHARD_ENV.read_text(encoding="utf-8").splitlines()) if match]
    assert len(minors) == 1 and minors[0] in driver_table, (minors, sorted(driver_table))


def test_granted_gpu_pins_by_uuid_or_driver_minor(driver_table):
    # a uuid token pins that card, an ordinal with one visible card pins it, an ordinal among several cards resolves through the driver minor, and anything ambiguous is refused with the detected set
    rows = _rows_from(driver_table)
    first_minor = sorted(driver_table)[0]
    first = next(row for row in rows if row["uuid"] == driver_table[first_minor]["uuid"])
    assert slurm.granted_gpu(rows, first["uuid"]) == (first, "cuda_visible_devices_uuid")
    assert slurm.granted_gpu([first], str(first_minor)) == (first, "single_visible_device")
    assert slurm.granted_gpu([first], None) == (first, "single_visible_device_unpinned")
    if len(rows) > 1:
        assert slurm.granted_gpu(rows, str(first_minor)) == (first, "driver_minor")
        with pytest.raises(RuntimeError, match="is unset and .* devices are visible"):
            slurm.granted_gpu(rows, "")
        absent_minor = max(driver_table) + 1
        with pytest.raises(RuntimeError, match=f"has no minor {absent_minor}"):
            slurm.granted_gpu(rows, str(absent_minor))
    with pytest.raises(RuntimeError, match="names 2 devices"):
        slurm.granted_gpu(rows, f"{first['uuid']},{first_minor}")
    with pytest.raises(RuntimeError, match="but nvidia-smi lists"):
        slurm.granted_gpu(rows, "GPU-00000000-0000-0000-0000-000000000000")
    with pytest.raises(RuntimeError, match="neither a GPU- uuid nor an ordinal"):
        slurm.granted_gpu(rows, "MIG-not-here")
    with pytest.raises(RuntimeError, match="no visible device rows"):
        slurm.granted_gpu([], "0")


def test_gpu_budget_without_grant_is_refused(monkeypatch):
    # jwst-gpu-budget --export prints zeros with exit 0 when no shard or GPU grant is set, and the harness refuses that as an absent grant instead of recording budget 0
    if shutil.which("jwst-gpu-budget") is None:
        pytest.skip("jwst-gpu-budget not on PATH")
    for name in slurm.BUDGET_ENV:
        monkeypatch.delenv(name, raising=False)
    with pytest.raises(RuntimeError, match="reports no grant"):
        slurm.gpu_budget()


def test_summarize_real_sampler_file(gpu_sampler_txt):
    # the real P1 file holds one compute process peaking at 4383 MiB, a device peak of 5446 MiB, a utilization maximum of 21 percent and one device row per stamp
    summary = slurm.summarize_samples(gpu_sampler_txt)
    assert summary["per_process_peak_mib"] == {P1_PID: P1_PROCESS_PEAK_MIB}
    assert max(summary["per_process_peak_mib"].values()) == P1_PROCESS_PEAK_MIB
    assert summary["process_peak_mib"] == P1_PROCESS_PEAK_MIB
    assert summary["device_peak_mib"] == P1_DEVICE_PEAK_MIB
    assert summary["util_max_pct"] == P1_UTIL_MAX_PCT
    assert summary["device_rows_per_stamp_max"] == 1
    lines = gpu_sampler_txt.read_text(encoding="utf-8", errors="replace").splitlines()
    utils = [int(DEVICE_ROW.match(line.strip()).group(1)) for line in lines if DEVICE_ROW.match(line.strip())]
    assert summary["sample_count"] == len(utils) and len(utils) > 0
    assert summary["stamp_count"] == sum(1 for line in lines if STAMP_ROW.match(line.strip()))
    assert summary["idle_fraction"] == sum(1 for value in utils if value == 0) / len(utils)
    assert 0.0 <= summary["util_median_pct"] <= summary["util_p95_pct"] <= P1_UTIL_MAX_PCT
    assert summary["ignored_lines"] >= 1
    assert summary["span_s"] == summary["last_epoch"] - summary["first_epoch"] >= 0
    # the P1 file predates the ECC heartbeat rows, so it reads with none
    assert summary["ecc_heartbeat_rows"] == 0 and summary["ecc_uncorrected_max"] is None


def test_summarize_refuses_missing_sampleless_and_multi_device_files(tmp_path, gpu_sampler_txt):
    # a missing file, a file with no device row, and a file whose stamps carry two device rows (the real P1 file with every device row doubled) are refused with the detected counts, never summarized
    with pytest.raises(FileNotFoundError, match="no sampler file"):
        slurm.summarize_samples(tmp_path / "absent.gpu.txt")
    not_a_sampler = tmp_path / "notes.txt"
    not_a_sampler.write_text("srun: error: task 0: Terminated\n\n", encoding="utf-8")
    with pytest.raises(ValueError, match="no device samples"):
        slurm.summarize_samples(not_a_sampler)
    doubled = tmp_path / "two_cards.gpu.txt"
    lines = []
    for line in gpu_sampler_txt.read_text(encoding="utf-8", errors="replace").splitlines():
        lines.append(line)
        if DEVICE_ROW.match(line.strip()):
            lines.append(line)
    doubled.write_text("\n".join(lines) + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match="device row 2 under one stamp, expected 1 per stamp"):
        slurm.summarize_samples(doubled)


def test_start_gpu_sampler_refuses_forbidden_root_then_login_session(tmp_path, monkeypatch):
    # the forbidden-tree check runs first so a shared or records path is refused even outside a job, and a login session without a job id is refused before any file appears
    monkeypatch.delenv("SLURM_JOB_ID", raising=False)
    with pytest.raises(ValueError, match="start_gpu_sampler refuses .* published copy"):
        slurm.start_gpu_sampler(Path("/data/shared/assets/not_ours/gpu_samples.txt"))
    with pytest.raises(ValueError, match="records tree"):
        slurm.start_gpu_sampler(Path("/data/groups/autonomous/records/gpu_samples.txt"))
    with pytest.raises(RuntimeError, match="SLURM_JOB_ID is unset"):
        slurm.start_gpu_sampler(tmp_path / "gpu_samples.csv")
    assert not (tmp_path / "gpu_samples.csv").exists()


def test_scheduler_job_state_for_finished_job_and_no_id():
    # a finished job id yields state None with squeue's own answer in the detail, and a missing id is named as such without calling squeue
    assert slurm.scheduler_job_state(None) == {"job_id": None, "state": None, "detail": "no job id"}
    assert slurm.scheduler_job_state(" ")["detail"] == "no job id"
    if shutil.which("squeue") is None:
        pytest.skip("squeue not on PATH")
    result = slurm.scheduler_job_state(R2_JOB_ID)
    assert result["job_id"] == R2_JOB_ID and result["state"] is None
    assert result["detail"].startswith("exit=")


def test_gpu_probe_records_failure_or_sample_without_raising(driver_table):
    # the probe never raises: on a login session without NVML access it records the error text, inside a job it returns integer utilization and memory for the pinned card
    if shutil.which("nvidia-smi") is None:
        pytest.skip("nvidia-smi not on PATH")
    uuid = driver_table[sorted(driver_table)[0]]["uuid"]
    probe = slurm.gpu_probe(uuid)
    assert probe["uuid"] == uuid
    if probe["error"] is None:
        assert isinstance(probe["util_pct"], int) and isinstance(probe["memory_used_mib"], int) and isinstance(probe["compute_apps"], list)
    else:
        assert probe["util_pct"] is None and probe["memory_used_mib"] is None
        assert os.environ.get("SLURM_JOB_ID") is None or probe["compute_apps"] is None


def test_ecc_row_of_a_real_grant_parses_and_judges_clean_memory():
    # the row job 26427 printed reads as an enabled card with no error, two equal snapshots are clean, a rise of the uncorrected count or of the uncorrectable remapped rows is named, a corrected rise is not, and a missing, unreadable, disabled or foreign snapshot is named
    snapshot = slurm.parse_ecc_row(ECC_ROW_JOB_26427)
    assert snapshot == {"uuid": ECC_ROW_JOB_26427.split(",")[0], "mode": slurm.ECC_MODE_ENABLED, "corrected_volatile": 0, "uncorrected_volatile": 0, "remapped_uncorrectable": 0, "remapped_pending": "No", "remapped_failure": "No", "error": None}
    assert UUID_FORM.match(snapshot["uuid"])
    assert slurm.ecc_problems(snapshot, snapshot, "arm x") == [] and slurm.ecc_counts(snapshot, snapshot)["clean"] is True
    for key in slurm.ECC_RISING_KEYS:
        problems = slurm.ecc_problems(snapshot, {**snapshot, key: 1}, "arm x")
        assert problems == [f"arm x: ECC {key} rose from 0 to 1 on {snapshot['uuid']}; outputs written in that window may be corrupt, so discard them and report the card, the counters and the job id to the administrator"]
        assert slurm.ecc_counts(snapshot, {**snapshot, key: 1})["clean"] is False
    assert slurm.ecc_problems(snapshot, {**snapshot, "corrected_volatile": 3}, "arm x") == []
    assert slurm.ecc_problems(None, snapshot, "job 1") == ["job 1: no ECC snapshot at start (detected NoneType), so the run cannot claim clean memory"]
    assert slurm.ecc_problems(snapshot, {**snapshot, "mode": "Disabled"}, "job 1") == ["job 1: ECC mode at end detected 'Disabled' expected 'Enabled', so the counts prove nothing about memory"]
    assert slurm.ecc_problems(snapshot, {**snapshot, "uuid": "GPU-other"}, "job 1") == [f"job 1: the ECC snapshots name two cards, start {snapshot['uuid']} end GPU-other"]
    unreadable = slurm.parse_ecc_row(ECC_ROW_JOB_26427.replace(", 0, 0, 0,", ", [N/A], 0, 0,"))
    assert unreadable["corrected_volatile"] is None and "are not integers" in unreadable["error"]
    assert slurm.ecc_problems(unreadable, snapshot, "arm x")[0].startswith("arm x: the ECC snapshot at start is unreadable: counts ['corrected_volatile']")
    assert "has 2 cells" in slurm.parse_ecc_row("GPU-x, Enabled")["error"]


def test_ecc_remap_flags_rule_the_card_out_before_launch_and_after_the_run():
    # the remap flags of the job 26427 row read No; a pending or failed remap, read from the same row with the flag cell set to Yes, rules the card out before launch and fails the window, and a rejected arm's faults are named without its missing snapshots
    clean = slurm.parse_ecc_row(ECC_ROW_JOB_26427)
    assert slurm.ecc_snapshot_problems(clean, "job 1") == []
    head = ECC_ROW_JOB_26427.rsplit(",", 2)[0]
    for key, row in (("remapped_pending", f"{head}, Yes, No"), ("remapped_failure", f"{head}, No, Yes")):
        flagged = slurm.parse_ecc_row(row)
        assert flagged["error"] is None and flagged[key] == slurm.ECC_FLAG_SET
        expected = f"job 1: ECC {key} at start reads 'Yes' on {clean['uuid']} (expected not 'Yes'); a pending remap needs a GPU reset by the administrator and a failed remap leaves a bad row in use, so report the card, the counters and the job id to the administrator and do not run on this card"
        assert slurm.ecc_snapshot_problems(flagged, "job 1") == [expected]
        assert slurm.ecc_problems(flagged, clean, "job 1") == [expected]
        assert slurm.ecc_problems(clean, flagged, "job 1") == [expected.replace(" at start ", " at end ")]
        assert slurm.ecc_counts(clean, flagged)["clean"] is False
        assert slurm.ecc_faults(None, flagged, "arm x") == [expected.replace("job 1", "arm x").replace(" at start ", " at end ")]
    assert slurm.ecc_snapshot_problems(None, "job 1") == ["job 1: no ECC snapshot at start (detected NoneType), so the run cannot claim clean memory"]
    assert slurm.ecc_faults(None, clean, "arm x") == [] and slurm.ecc_faults(clean, {**clean, "uncorrected_volatile": 2}, "arm x")[0].startswith("arm x: ECC uncorrected_volatile rose from 0 to 2")


def test_an_arm_whose_ecc_window_shows_a_fault_is_not_accepted():
    # the arm acceptance rule reads the same ECC verdict the receipt records: a clean or corrected-only window keeps an arm whose outputs pass, an uncorrected rise or a remap flag at the end rejects it so a resume flies it again
    clean = slurm.parse_ecc_row(ECC_ROW_JOB_26427)
    head = ECC_ROW_JOB_26427.rsplit(",", 2)[0]
    corrected = {**clean, "corrected_volatile": clean["corrected_volatile"] + 1}
    assert arms.arm_accepted(True, None, 0, slurm.ecc_problems(clean, clean, "arm x")) is True
    assert arms.arm_accepted(True, None, 0, slurm.ecc_problems(clean, corrected, "arm x")) is True
    for end in ({**clean, "uncorrected_volatile": clean["uncorrected_volatile"] + 1}, slurm.parse_ecc_row(f"{head}, Yes, No"), None):
        problems = slurm.ecc_problems(clean, end, "arm x")
        assert problems and arms.arm_accepted(True, None, 0, problems) is False
    assert arms.arm_accepted(False, None, 0, []) is False and arms.arm_accepted(True, {"stall_s": 1.0}, 0, []) is False and arms.arm_accepted(True, None, 1, []) is False


def test_ecc_snapshot_records_a_failed_read_without_raising(driver_table):
    # a session without a GPU grant (a login shell, or a job on the cpu partition, which has a job id but no device) cannot open any card, so the snapshot names the failure instead of raising; inside a grant it reads every field of the granted card
    if shutil.which("nvidia-smi") is None:
        pytest.skip("nvidia-smi not on PATH")
    grant = {name: os.environ.get(name) for name in slurm.BUDGET_ENV if os.environ.get(name)}
    if grant:
        uuid = slurm.granted_gpu(slurm.query_gpus(), os.environ.get("CUDA_VISIBLE_DEVICES"))[0]["uuid"]
    else:
        uuid = driver_table[sorted(driver_table)[0]]["uuid"]
    snapshot = slurm.ecc_snapshot(uuid)
    assert snapshot["requested_uuid"] == uuid and snapshot["read_utc"]
    if grant:
        assert snapshot["error"] is None, (grant, snapshot["error"])
        assert snapshot["uuid"] == uuid and all(isinstance(snapshot[key], int) for key in slurm.ECC_COUNT_KEYS)
    else:
        assert snapshot["error"] is not None and all(snapshot[key] is None for key in slurm.ECC_COUNT_KEYS), (os.environ.get("SLURM_JOB_ID"), snapshot)
        assert slurm.ecc_problems(snapshot, snapshot, "login")[0].startswith("login: the ECC snapshot at start is unreadable: ")


def test_sacct_rows_real_job_with_multiline_submit_line():
    # job 10038's SubmitLine spans several lines; every row still carries exactly the README fields and the known allocation
    if shutil.which("sacct") is None:
        pytest.skip("sacct not on PATH")
    rows = slurm.sacct_rows(R2_JOB_ID)
    if not rows:
        pytest.skip(f"accounting returned no rows for job {R2_JOB_ID}")
    assert all(tuple(row) == README_SACCT_FIELDS for row in rows)
    by_id = {row["JobID"]: row for row in rows}
    assert R2_JOB_ID in by_id and f"{R2_JOB_ID}.0" in by_id
    job = by_id[R2_JOB_ID]
    assert job["State"] == "COMPLETED" and job["ExitCode"] == "0:0"
    assert job["Partition"] == "interactive" and "gres/shard=6" in job["AllocTRES"]
    assert job["Elapsed"] == "00:06:21" and job["ElapsedRaw"] == "381"
    assert job["SubmitLine"].startswith("salloc") and "\n" in job["SubmitLine"]
    assert "--group2-factory-root" in job["SubmitLine"] or "run_args" in job["SubmitLine"]
    step = by_id[f"{R2_JOB_ID}.0"]
    assert step["State"] == "COMPLETED" and step["MaxRSS"] == "7650592K"


def test_sacct_rows_refuses_empty_id_and_bad_header():
    # an empty job id is a caller error and a header that differs from the requested fields is refused
    with pytest.raises(ValueError, match="expects a job id"):
        slurm.sacct_rows("")
    with pytest.raises(ValueError, match="expects a job id"):
        slurm.sacct_rows(None)
    with pytest.raises(ValueError, match="differs from requested fields"):
        slurm.parse_sacct_output("JobID|State\n1|COMPLETED\n")
    assert slurm.parse_sacct_output("") == []
