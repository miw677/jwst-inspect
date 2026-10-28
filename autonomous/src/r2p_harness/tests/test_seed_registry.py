"""We test the seed registry scan on copies of a real flown attempt, the registry reader's refusals and the cli seed-registry command."""

from __future__ import annotations

import csv
import getpass
import json
import os
import shutil
from pathlib import Path

import pytest

from r2p_harness import arms, base, cli, export, pairs, seed_registry, streams

# the v3 ladder attempt (Slurm job 27323): three flown pairs with both arms' receipts and launcher argvs
LADDER = Path(os.environ.get("R2P_TEST_GATE_LADDER_ATTEMPT") or f"/data/scratch/{getpass.getuser()}/jwst_output/r2p_harness/_g309_v3_ladder/r2p_20261027T142010Z_f76e19c7")
# the retired-arm batch folder name cli.retire_unaccepted_arms writes, <utc>_job<job>
RETIRED_BATCH = "20261027T000000Z_job0"


def _ladder_plan() -> dict:
    """We read the ladder plan, skipping by name when the attempt is absent."""
    path = LADDER / seed_registry.PLAN_FILE
    if not path.is_file():
        pytest.skip(f"no flown attempt at {path}; set R2P_TEST_GATE_LADDER_ATTEMPT")
    return json.loads(path.read_text(encoding="utf-8"))


def _copied_attempt(root: Path) -> tuple[Path, dict]:
    """We copy the ladder plan under ROOT with three kinds of evidence: pair 0 a live receipt, pair 1 only a launcher argv, pair 2 a receipt moved under retired_arms, each a real file of that pair's rasterized arm."""
    plan = _ladder_plan()
    attempt = root / plan["attempt_id"]
    attempt.mkdir(parents=True)
    shutil.copy2(LADDER / seed_registry.PLAN_FILE, attempt / seed_registry.PLAN_FILE)
    arm = pairs.ARMS[0]
    first, second, third = plan["pairs"][:3]
    live = attempt / "pairs" / first["pair_id"] / arm
    live.mkdir(parents=True)
    shutil.copy2(LADDER / "pairs" / first["pair_id"] / arm / arms.RECEIPT_NAME, live / arms.RECEIPT_NAME)
    launched = attempt / "pairs" / second["pair_id"] / arm
    launched.mkdir(parents=True)
    shutil.copy2(LADDER / "pairs" / second["pair_id"] / arm / arms.ARGV_NAME, launched / arms.ARGV_NAME)
    retired = attempt / cli.RETIRED_ARMS_DIR / RETIRED_BATCH / f"{third['pair_id']}_{arm}"
    retired.mkdir(parents=True)
    shutil.copy2(LADDER / "pairs" / third["pair_id"] / arm / arms.RECEIPT_NAME, retired / arms.RECEIPT_NAME)
    return attempt, plan


def test_scan_lists_every_seed_of_each_flown_pair_from_the_copy_it_reads(scratch_tmp_root):
    # a live receipt, a launch without a receipt and a retired receipt each make a pair flown, read under the copied folder rather than the plan's recorded root, with every substream seed and every episode seed of its plan
    attempt, plan = _copied_attempt(scratch_tmp_root / "attempts")
    (scratch_tmp_root / "attempts" / "not_a_plan").mkdir()
    (scratch_tmp_root / "attempts" / "not_a_plan" / seed_registry.PLAN_FILE).write_text(json.dumps({"pairs": "none"}), encoding="utf-8")
    rows, summary = seed_registry.scan([scratch_tmp_root / "attempts"])
    episodes = plan["settings"]["episodes"]
    assert summary["plans_found"] == 2 and summary["plans_read"] == 1 and len(summary["plans_skipped"]) == 1
    assert summary["pairs_planned"] == len(plan["pairs"]) and summary["pairs_flown_receipt"] == 2 and summary["pairs_flown_launch_only"] == 1 and summary["attempts_flown"] == 1
    assert summary["rows"] == len(rows) == 3 * (len(streams.STREAMS) + episodes)
    by_pair = {}
    for row in rows:
        by_pair.setdefault(row["pair_id"], []).append(row)
        assert Path(row["evidence_path"]).is_relative_to(attempt) and row["plan_path"] == (attempt / seed_registry.PLAN_FILE).as_posix()
    evidence = {pid: {row["evidence"] for row in pair_rows} for pid, pair_rows in by_pair.items()}
    first, second, third = (pair["pair_id"] for pair in plan["pairs"][:3])
    assert evidence == {first: {seed_registry.EVIDENCE_RECEIPT}, second: {seed_registry.EVIDENCE_LAUNCH}, third: {seed_registry.EVIDENCE_RECEIPT}}
    assert cli.RETIRED_ARMS_DIR in by_pair[third][0]["evidence_path"]
    for pair in plan["pairs"][:3]:
        listed = {(row["stream"], row["episode"]): row["seed"] for row in by_pair[pair["pair_id"]]}
        expected = {(stream, ""): seed for stream, seed in pair["seeds"].items()}
        expected.update({(seed_registry.EPISODE_STREAM, episode): base.episode_seed(pair["launcher_seed"], episode) for episode in range(base.FIRST_EPISODE_ID, base.FIRST_EPISODE_ID + episodes)})
        assert listed == expected
    assert summary["distinct_seeds"] == len({row["seed"] for row in rows})


def test_registry_written_and_read_back_with_its_sidecar(scratch_tmp_root):
    # the CSV carries the registry columns and the sidecar its roots, counts and the CSV's sha256; the reader returns the same rows and seeds
    _copied_attempt(scratch_tmp_root / "attempts")
    rows, summary = seed_registry.scan([scratch_tmp_root / "attempts"])
    out = scratch_tmp_root / "registry" / "flown_seeds.csv"
    path, sidecar_path = seed_registry.write_registry(rows, summary, out, {"commit": "pytest"})
    assert sidecar_path == seed_registry.sidecar_path(path) == out.with_name("flown_seeds.sidecar.json")
    with open(path, newline="", encoding="utf-8") as stream:
        reader = csv.DictReader(stream)
        assert tuple(reader.fieldnames) == seed_registry.REGISTRY_COLUMNS
        assert len(list(reader)) == len(rows)
    sidecar = json.loads(sidecar_path.read_text(encoding="utf-8"))
    assert sidecar["schema"] == seed_registry.REGISTRY_SCHEMA and sidecar["csv_sha256"] == export.sha256_file(path) and sidecar["rows"] == len(rows)
    assert sidecar["roots"] == [(scratch_tmp_root / "attempts").as_posix()] and sidecar["harness"] == {"commit": "pytest"}
    found = seed_registry.read_exclusion(path)
    assert found["rows"] == len(rows) and set(found["seeds"]) == {row["seed"] for row in rows} and found["sha256"] == sidecar["csv_sha256"]


@pytest.mark.parametrize("text, message", [
    ("attempt_id,pair_id\nx,y\n", "expected a 'seed' column"),
    ("seed,attempt_id\n12a,x\n", "line 2: seed '12a' is not a non-negative integer"),
    ("seed,attempt_id\n-3,x\n", "line 2: seed '-3' is not a non-negative integer"),
    ("seed,attempt_id\n", "holds no seed row"),
])
def test_read_exclusion_refuses_malformed_registries(tmp_path, text, message):
    # a registry without a seed column, with a seed that is not a non-negative integer, or with no row would check nothing or the wrong thing
    path = tmp_path / "registry.csv"
    path.write_text(text, encoding="utf-8")
    with pytest.raises(ValueError, match=message):
        seed_registry.read_exclusion(path)
    with pytest.raises(ValueError, match="names no file"):
        seed_registry.read_exclusion(tmp_path / "absent.csv")


def test_cli_seed_registry_writes_the_registry_and_refuses_shared_targets(scratch_tmp_root, capsys):
    # the command scans, writes the CSV and its sidecar and prints the registry path last; a target under /data/shared is refused with nothing written
    _copied_attempt(scratch_tmp_root / "attempts")
    out = scratch_tmp_root / "registry" / "flown_seeds.csv"
    rc = cli.main(["seed-registry", "--scan", (scratch_tmp_root / "attempts").as_posix(), "--out", out.as_posix()])
    printed = capsys.readouterr().out
    assert rc == cli.EXIT_OK, printed[-2000:]
    assert printed.strip().splitlines()[-1] == f"SEED_REGISTRY={out}"
    sidecar = json.loads(seed_registry.sidecar_path(out).read_text(encoding="utf-8"))
    assert sidecar["pairs_flown_receipt"] == 2 and sidecar["pairs_flown_launch_only"] == 1 and sidecar["csv_sha256"] == export.sha256_file(out)
    assert sidecar["harness"]["commit"] not in (None, "", "none")
    rc = cli.main(["seed-registry", "--scan", (scratch_tmp_root / "attempts").as_posix(), "--out", "/data/shared/flown_seeds.csv"])
    printed = capsys.readouterr().out
    assert rc == cli.EXIT_REFUSED and "seed-registry refuses" in printed
    assert not Path("/data/shared/flown_seeds.csv").exists()
    rc = cli.main(["seed-registry", "--scan", (scratch_tmp_root / "absent").as_posix(), "--out", out.as_posix()])
    assert rc == cli.EXIT_REFUSED and "is not a directory" in capsys.readouterr().out
