"""Each launch is paired with the container step that holds it, and the host load beside it is the time-weighted CPUs and slices of the other jobs that overlapped the step."""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))

import optics_host_load_by_launch as host  # noqa: E402


def test_sacct_rows_parse_with_slices_and_unknown_times() -> None:
    text = "7249|apmc5|dt-branch-tests|cpu|16|2026-09-25T04:46:59|2026-09-25T04:47:28|billing=16,cpu=16,mem=24G\n7263|apmc5|sn-cycle4|admin|16|2026-09-25T05:02:21|2026-09-25T09:29:39|cpu=16,gres/shard:admin=32,gres/shard=32,mem=128G\n7279|apmc5|dt-material|interactive|8|2026-09-25T05:24:13|Unknown|cpu=8,gres/shard:user=3,gres/shard=3,mem=48G\n"
    rows = host.parse(text)
    assert rows[0]["cpus"] == 16 and rows[0]["team_shards"] == 0 and rows[0]["end"] - rows[0]["start"] == pytest.approx(29.0)
    assert rows[1]["admin_shards"] == 32 and rows[1]["team_shards"] == 0
    assert rows[2]["team_shards"] == 3 and rows[2]["admin_shards"] == 0 and rows[2]["end"] is None


def test_load_is_time_weighted_over_the_window() -> None:
    jobs = [{"job": "a", "name": "suite", "cpus": 16, "team_shards": 0, "admin_shards": 32, "start": 10.0, "end": 40.0}, {"job": "b", "name": "probe", "cpus": 8, "team_shards": 3, "admin_shards": 0, "start": 90.0, "end": 200.0},
            {"job": "c", "name": "later", "cpus": 32, "team_shards": 0, "admin_shards": 0, "start": 150.0, "end": 160.0}, {"job": "d", "name": "open", "cpus": 4, "team_shards": 0, "admin_shards": 0, "start": 0.0, "end": None}]
    result = host.load(0.0, 100.0, jobs)
    # the job with no end is still running, so it counts over the whole window
    assert result["other_cpus_mean"] == pytest.approx((16 * 30 + 8 * 10 + 4 * 100) / 100)
    assert result["other_team_shards_mean"] == pytest.approx(3 * 10 / 100)
    assert result["other_admin_shards_mean"] == pytest.approx(32 * 30 / 100)
    assert result["other_jobs"] == "a:suite:16cpu:0team:32admin;b:probe:8cpu:3team:0admin;d:open:4cpu:0team:0admin"
    assert result["running_jobs"] == "d"
    with pytest.raises(ValueError, match="window"):
        host.load(5.0, 5.0, jobs)


def test_launches_pair_with_their_steps_or_are_refused() -> None:
    steps = [{"job": "1.1", "start": 100.0, "end": 200.0}, {"job": "1.0", "start": 0.0, "end": 99.0}]
    launches = [{"arm": "v1_repeat", "preset": "a", "report_mtime": 199.0}, {"arm": "v1_reference", "preset": "a", "report_mtime": 98.0}]
    paired = host.pair(launches, steps)
    assert [(p["arm"], p["step"]) for p in paired] == [("v1_reference", "1.0"), ("v1_repeat", "1.1")]
    with pytest.raises(ValueError, match="launches against"):
        host.pair(launches[:1], steps)
    launches[0]["report_mtime"] = 400.0
    with pytest.raises(ValueError, match="outside step"):
        host.pair(launches, steps)
    overlapping = [{"job": "1.0", "start": 0.0, "end": 150.0}, {"job": "1.1", "start": 100.0, "end": 200.0}]
    with pytest.raises(ValueError, match="needs a one-owner run"):
        host.pair([{"arm": "a", "preset": "p", "report_mtime": 90.0}, {"arm": "b", "preset": "p", "report_mtime": 190.0}], overlapping)


def test_telemetry_windows_give_rates_and_refuse_a_misplaced_zero() -> None:
    samples = [{"elapsed_s": float(s), "phase": "capture" if 10 <= s <= 40 else "setup", "gpu_mem_mib": 5000.0 + s, "gpu_util_pct": 10.0, "disk_write_mib": 2.0 * s, "disk_read_mib": 3.0 * s} for s in range(0, 50, 5)]
    window = host.telemetry_window(samples, 1000.0, 1010.0, 1040.0)
    assert window["telemetry_samples"] == 7 and window["device_mem_mib_max"] == pytest.approx(5040.0)
    assert window["node_disk_write_mib_s"] == pytest.approx(2.0) and window["node_disk_read_mib_s"] == pytest.approx(3.0)
    with pytest.raises(ValueError, match="telemetry zero is misplaced"):
        host.telemetry_window(samples, 995.0, 1010.0, 1040.0)
    with pytest.raises(ValueError, match="a rate needs two"):
        host.telemetry_window(samples, 1000.0, 1011.0, 1014.0)
    assert host.run_zero(Path("/x/20260925T114141Z_measured_optics_v2_full")) == pytest.approx(1790336501.0)



def test_every_attempt_of_a_requeued_job_counts_where_it_overlapped() -> None:
    """Job 6795 ran three attempts; with sacct -D all three rows come back, and only the first overlapped step 6786.4."""
    text = ("6795|cseo|g2-shard|batch|8|2026-09-24T12:21:00|2026-09-24T12:23:12|billing=8,cpu=8,gres/shard:user=4,gres/shard=4,mem=64G,node=1\n"
            "6795|cseo|g2-shard|batch|8|2026-09-24T12:25:13|2026-09-24T12:28:30|billing=8,cpu=8,gres/shard:user=4,gres/shard=4,mem=64G,node=1\n"
            "6795|cseo|g2-shard|batch|8|2026-09-24T12:31:11|2026-09-24T12:35:28|billing=8,cpu=8,gres/shard:user=4,gres/shard=4,mem=64G,node=1\n")
    rows = host.parse(text)
    assert [row["job"] for row in rows] == ["6795"] * 3
    step = (host.stamp("2026-09-24T12:20:57"), host.stamp("2026-09-24T12:23:13"))
    assert host.load(*step, rows)["other_team_shards_mean"] == pytest.approx(4 * 132 / 136)
    assert host.load(*step, rows[-1:])["other_team_shards_mean"] == 0.0


SEALED_6786 = Path("/data/groups/digital_twin/records/runs/materials_radiometry/measured_optics_v2__20260924T191359Z__apmc5__1826ca/attempt/outputs/ladder/20260924T191446Z_owners1_refrep/launches")


# os.path.isdir returns False where the account cannot search a parent; Path.is_dir raises PermissionError there
@pytest.mark.skipif(not os.path.isdir(SEALED_6786), reason="the sealed 1826ca ladder is not readable from this account")  # noqa: PTH112
def test_census_names_the_co_tenant_beside_step_6786_4() -> None:
    """The sealed capture reports list a third compute process on every frame of the repeat's mirror_specular launch and on no other launch."""
    launches = sorted(p for p in SEALED_6786.iterdir() if p.is_dir())
    censuses = [host.census(json.loads((p / "capture_report.json").read_text(encoding="utf-8"))) for p in launches]
    strangers = dict(zip((p.name for p in launches), host.foreign(censuses), strict=True))
    assert strangers["v1_repeat__mirror_specular"] == [860243]
    assert all(not pids for name, pids in strangers.items() if name != "v1_repeat__mirror_specular")
    assert all(c["frames_read"] == 12 for c in censuses)
