"""We test the seed registry scan on copies of real flown attempts and real evidence set aside outside them, the registry reader's refusals and the cli seed-registry command."""

from __future__ import annotations

import csv
import getpass
import json
import os
import shutil
from pathlib import Path

import pytest

from r2p_harness import arms, base, cli, export, pairs, seed_registry, streams

RUN_ROOT = Path(f"/data/scratch/{getpass.getuser()}/jwst_output/r2p_harness")
# the v3 ladder attempt (Slurm job 27323): three flown pairs with both arms' receipts and launcher argvs
LADDER = Path(os.environ.get("R2P_TEST_GATE_LADDER_ATTEMPT") or RUN_ROOT / "_g309_v3_ladder/r2p_20261027T142010Z_f76e19c7")
# an offline check of 2026-10-04 whose receipts record the seed the arranged run flew, not the plan's launcher seed
OFFLINE_CHECK = Path(os.environ.get("R2P_TEST_OFFLINE_CHECK_ATTEMPT") or RUN_ROOT / "offline_checks/20261004T194853Z/r2p_20261004T194853Z_c86ff815")
# the worker-ladder attempt of job 26524 and the launcher argv of one of its arms set aside outside it after that job
SET_ASIDE_ATTEMPT = Path(os.environ.get("R2P_TEST_SET_ASIDE_ATTEMPT") or RUN_ROOT / "_g309_ladder/r2p_20261026T134818Z_9b61099f")
SET_ASIDE_ARGV = Path(os.environ.get("R2P_TEST_SET_ASIDE_ARGV") or RUN_ROOT / "_g309_ladder/_set_aside_job26524/6bdf9b8f0aaea965_path_traced/launcher.argv.json")
# the retired-arm batch folder name cli.retire_unaccepted_arms writes, <utc>_job<job>
RETIRED_BATCH = "20261027T000000Z_job0"


def _need(path: Path) -> None:
    """We skip by name when a real artifact a test copies was deleted."""
    if not path.exists():
        pytest.skip(f"no real artifact at {path}; set its R2P_TEST_* knob")


def _ladder_plan() -> dict:
    """We read the ladder plan, skipping by name when the attempt is absent."""
    path = LADDER / seed_registry.PLAN_FILE
    _need(path)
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


def _registry(root: Path, scan_root: Path) -> Path:
    """We scan SCAN_ROOT and write the registry and its sidecar under ROOT, returning the CSV path."""
    rows, summary = seed_registry.scan([scan_root])
    path, _sidecar = seed_registry.write_registry(rows, summary, root / "registry" / "flown_seeds.csv", {"commit": "pytest"})
    return path


def test_scan_lists_every_seed_of_each_flown_pair_from_the_copy_it_reads(scratch_tmp_root):
    # a live receipt, a launch without a receipt and a retired receipt each make a pair flown, read under the copied folder rather than the plan's recorded root, with every substream seed and every episode seed of its plan; a file named plan.json that is no harness plan is skipped and counted unread
    attempt, plan = _copied_attempt(scratch_tmp_root / "attempts")
    (scratch_tmp_root / "attempts" / "not_a_plan").mkdir()
    (scratch_tmp_root / "attempts" / "not_a_plan" / seed_registry.PLAN_FILE).write_text(json.dumps({"pairs": "none"}), encoding="utf-8")
    rows, summary = seed_registry.scan([scratch_tmp_root / "attempts"])
    episodes = plan["settings"]["episodes"]
    assert summary["plans_found"] == 2 and summary["plans_read"] == 1 and len(summary["plans_skipped"]) == 1 and summary["unread"] == 1 and summary["accept_unread"] is False
    assert summary["pairs_planned"] == len(plan["pairs"]) and summary["pairs_flown_receipt"] == 2 and summary["pairs_flown_launch_only"] == 1 and summary["attempts_flown"] == 1
    # the copied evidence records the plan's own launcher seeds, so nothing is listed beyond the plan's seeds
    assert summary["seed_mismatches"] == [] and summary["seed_unrecorded"] == [] and summary["orphans"] == []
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


def test_scan_lists_the_seed_the_evidence_records_when_it_differs_from_the_plan(scratch_tmp_root):
    # the 2026-10-04 offline check planned launcher seed 725631833 but arranged an earlier run whose receipts record the seed it flew; the registry keeps the plan's seeds and adds the recorded seed's episode seeds, naming each differing file in the sidecar
    _need(OFFLINE_CHECK / seed_registry.PLAN_FILE)
    plan = json.loads((OFFLINE_CHECK / seed_registry.PLAN_FILE).read_text(encoding="utf-8"))
    attempt = scratch_tmp_root / "attempts" / OFFLINE_CHECK.name
    attempt.mkdir(parents=True)
    shutil.copy2(OFFLINE_CHECK / seed_registry.PLAN_FILE, attempt / seed_registry.PLAN_FILE)
    receipts = sorted(OFFLINE_CHECK.glob(f"pairs/*/*/{arms.RECEIPT_NAME}"))
    assert receipts
    recorded = set()
    for receipt in receipts:
        target = attempt / receipt.relative_to(OFFLINE_CHECK)
        target.parent.mkdir(parents=True)
        shutil.copy2(receipt, target)
        recorded.add(json.loads(receipt.read_text(encoding="utf-8"))["seed"])
    pair = plan["pairs"][0]
    assert len(recorded) == 1 and pair["launcher_seed"] not in recorded
    seed = recorded.pop()
    rows, summary = seed_registry.scan([scratch_tmp_root / "attempts"])
    assert summary["unread"] == 0 and len(summary["seed_mismatches"]) == len(receipts)
    assert {(entry["plan_launcher_seed"], entry["evidence_seed"]) for entry in summary["seed_mismatches"]} == {(pair["launcher_seed"], seed)}
    extra = [row for row in rows if row["stream"] == seed_registry.EVIDENCE_EPISODE_STREAM]
    episodes = plan["settings"]["episodes"]
    assert [row["seed"] for row in extra] == [base.episode_seed(seed, episode) for episode in range(base.FIRST_EPISODE_ID, base.FIRST_EPISODE_ID + episodes)]
    assert {row["seed"] for row in rows if row["stream"] != seed_registry.EVIDENCE_EPISODE_STREAM} == {*pair["seeds"].values(), *(base.episode_seed(pair["launcher_seed"], e) for e in range(base.FIRST_EPISODE_ID, base.FIRST_EPISODE_ID + episodes))}


def test_scan_reads_evidence_set_aside_outside_its_attempt(scratch_tmp_root):
    # a launcher argv moved out of its attempt after a job still marks its pair flown when it names that pair under the plan's attempt root; one under a scan root with no plan holding its pair lists its own seed and episodes and is named unmatched; an unreadable one refuses the scan by default
    _need(SET_ASIDE_ATTEMPT / seed_registry.PLAN_FILE)
    _need(SET_ASIDE_ARGV)
    doc = json.loads(SET_ASIDE_ARGV.read_text(encoding="utf-8"))
    plan = json.loads((SET_ASIDE_ATTEMPT / seed_registry.PLAN_FILE).read_text(encoding="utf-8"))
    pair = next(entry for entry in plan["pairs"] if entry["pair_id"] == doc["pair_id"])
    assert doc["seed"] == pair["launcher_seed"] and plan["settings"]["episodes"] == 1
    attempts = scratch_tmp_root / "attempts"
    (attempts / plan["attempt_id"]).mkdir(parents=True)
    shutil.copy2(SET_ASIDE_ATTEMPT / seed_registry.PLAN_FILE, attempts / plan["attempt_id"] / seed_registry.PLAN_FILE)
    aside = attempts / SET_ASIDE_ARGV.parent.parent.name / SET_ASIDE_ARGV.parent.name
    aside.mkdir(parents=True)
    shutil.copy2(SET_ASIDE_ARGV, aside / arms.ARGV_NAME)
    rows, summary = seed_registry.scan([attempts])
    assert summary["unread"] == 0 and summary["pairs_flown_launch_only"] == 1 and summary["pairs_flown_outside_only"] == 1
    assert [entry["plans"] for entry in summary["orphans"]] == [[(attempts / plan["attempt_id"] / seed_registry.PLAN_FILE).as_posix()]] and summary["orphans_unmatched"] == []
    assert {row["seed"] for row in rows} == {*pair["seeds"].values(), pair["launcher_seed"]} and {row["evidence_path"] for row in rows} == {(aside / arms.ARGV_NAME).as_posix()}
    # without the plan the same file is unmatched and lists the --seed and --episodes of its own argv
    lone = scratch_tmp_root / "lone" / SET_ASIDE_ARGV.parent.name
    lone.mkdir(parents=True)
    shutil.copy2(SET_ASIDE_ARGV, lone / arms.ARGV_NAME)
    rows, summary = seed_registry.scan([scratch_tmp_root / "lone"])
    episodes = int(doc["argv"][doc["argv"].index("--episodes") + 1])
    assert summary["unread"] == 0 and len(summary["orphans_unmatched"]) == 1 and summary["plans_found"] == 0
    assert [(row["seed"], row["stream"], row["pair_id"]) for row in rows] == [(base.episode_seed(doc["seed"], e), seed_registry.EVIDENCE_EPISODE_STREAM, doc["pair_id"]) for e in range(base.FIRST_EPISODE_ID, base.FIRST_EPISODE_ID + episodes)]
    (lone.parent / "broken").mkdir()
    (lone.parent / "broken" / arms.RECEIPT_NAME).write_text("{", encoding="utf-8")
    _rows, summary = seed_registry.scan([scratch_tmp_root / "lone"])
    assert summary["unread"] == 1 and summary["evidence_unreadable"][0]["evidence_path"].endswith(f"broken/{arms.RECEIPT_NAME}")
    with pytest.raises(ValueError, match="could not read 1 items"):
        seed_registry.refuse_unread(summary)


def test_registry_written_and_read_back_with_its_sidecar(scratch_tmp_root):
    # the CSV carries the registry columns and the sidecar its roots, counts and the CSV's sha256; the reader returns the same rows and seeds and the sidecar's scan record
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
    assert found["sidecar_sha256"] == export.sha256_file(sidecar_path)
    assert found["scan"]["roots"] == sidecar["roots"] and found["scan"]["harness_commit"] == "pytest" and found["scan"]["written_utc"] == sidecar["written_utc"] and found["scan"]["unread"] == 0


@pytest.mark.parametrize("text, message", [
    ("attempt_id,pair_id\nx,y\n", "expected the registry columns"),
    ("seed\n123\n", "expected the registry columns"),
    (",".join(seed_registry.REGISTRY_COLUMNS) + "\n12a,x,,,,,,\n", "line 2: seed '12a' is not a non-negative integer"),
    (",".join(seed_registry.REGISTRY_COLUMNS) + "\n-3,x,,,,,,\n", "line 2: seed '-3' is not a non-negative integer"),
    (",".join(seed_registry.REGISTRY_COLUMNS) + "\n", "holds no seed row"),
    (",".join(seed_registry.REGISTRY_COLUMNS) + "\n123,x,,,,,,\n", "has no sidecar flown_seeds.sidecar.json beside it"),
])
def test_read_exclusion_refuses_malformed_registries(tmp_path, text, message):
    # a registry without the registry columns, with a seed that is not a non-negative integer, with no row, or without the sidecar cli seed-registry writes would check nothing or the wrong thing
    path = tmp_path / "flown_seeds.csv"
    path.write_text(text, encoding="utf-8")
    with pytest.raises(ValueError, match=message):
        seed_registry.read_exclusion(path)
    with pytest.raises(ValueError, match="names no file"):
        seed_registry.read_exclusion(tmp_path / "absent.csv")


def test_read_exclusion_holds_the_csv_to_its_sidecar(scratch_tmp_root):
    # the sidecar must be this harness's schema and describe the CSV's bytes, rows and seeds; a registry of the version 1 schema or a CSV edited after it was written is refused
    path = _registry(scratch_tmp_root, _copied_attempt(scratch_tmp_root / "attempts")[0].parent)
    side = seed_registry.sidecar_path(path)
    original = side.read_text(encoding="utf-8")
    doc = json.loads(original)
    side.write_text(json.dumps({**doc, "schema": "r2p-seed-registry-v1"}), encoding="utf-8")
    with pytest.raises(ValueError, match="records schema 'r2p-seed-registry-v1', expected 'r2p-seed-registry-v2'"):
        seed_registry.read_exclusion(path)
    side.write_text(json.dumps({key: value for key, value in doc.items() if key != "walk_errors"}), encoding="utf-8")
    with pytest.raises(ValueError, match=r"the registry sidecar lacks \['walk_errors'\]"):
        seed_registry.read_exclusion(path)
    side.write_text(original, encoding="utf-8")
    with open(path, "a", encoding="utf-8") as stream:
        stream.write("123,x,,,,,,\n")
    with pytest.raises(ValueError, match="does not describe flown_seeds.csv: csv_sha256 recorded"):
        seed_registry.read_exclusion(path)


def test_cli_seed_registry_writes_the_registry_and_refuses_shared_targets(scratch_tmp_root, capsys):
    # the command scans, writes the CSV and its sidecar and prints the registry path last; a target under /data/shared is refused with nothing written
    _copied_attempt(scratch_tmp_root / "attempts")
    out = scratch_tmp_root / "registry" / "flown_seeds.csv"
    rc = cli.main(["seed-registry", "--scan", (scratch_tmp_root / "attempts").as_posix(), "--out", out.as_posix()])
    printed = capsys.readouterr().out
    assert rc == cli.EXIT_OK, printed[-2000:]
    assert printed.strip().splitlines()[-1] == f"SEED_REGISTRY={out}"
    sidecar = json.loads(seed_registry.sidecar_path(out).read_text(encoding="utf-8"))
    assert sidecar["pairs_flown_receipt"] == 2 and sidecar["pairs_flown_launch_only"] == 1 and sidecar["csv_sha256"] == export.sha256_file(out) and sidecar["unread"] == 0
    assert sidecar["harness"]["commit"] not in (None, "", "none")
    rc = cli.main(["seed-registry", "--scan", (scratch_tmp_root / "attempts").as_posix(), "--out", "/data/shared/flown_seeds.csv"])
    printed = capsys.readouterr().out
    assert rc == cli.EXIT_REFUSED and "seed-registry refuses" in printed
    assert not Path("/data/shared/flown_seeds.csv").exists()
    rc = cli.main(["seed-registry", "--scan", (scratch_tmp_root / "absent").as_posix(), "--out", out.as_posix()])
    assert rc == cli.EXIT_REFUSED and "is not a directory" in capsys.readouterr().out


def test_cli_seed_registry_fails_closed_on_what_it_cannot_read(scratch_tmp_root, capsys, monkeypatch):
    # a copy of a flown attempt whose folder the walk cannot open, a plan it cannot use and a symlinked folder each refuse the command with nothing written; R2P_SEED_REGISTRY_ACCEPT_UNREAD=1 writes the registry with each named in the sidecar
    attempt, plan = _copied_attempt(scratch_tmp_root / "attempts" / "ok")
    locked = scratch_tmp_root / "attempts" / "locked"
    shutil.copytree(attempt.parent, locked)
    bad = scratch_tmp_root / "attempts" / "bad"
    shutil.copytree(attempt.parent, bad)
    doc = json.loads((bad / attempt.name / seed_registry.PLAN_FILE).read_text(encoding="utf-8"))
    del doc["settings"]["episodes"]
    (bad / attempt.name / seed_registry.PLAN_FILE).write_text(json.dumps(doc), encoding="utf-8")
    (scratch_tmp_root / "attempts" / "linked").symlink_to(attempt.parent, target_is_directory=True)
    out = scratch_tmp_root / "registry" / "flown_seeds.csv"
    monkeypatch.delenv(seed_registry.ACCEPT_UNREAD_KNOB, raising=False)
    locked.chmod(0)
    try:
        if os.access(locked, os.R_OK):
            pytest.skip("this account reads a mode 000 folder, so the walk cannot be refused one")
        rc = cli.main(["seed-registry", "--scan", (scratch_tmp_root / "attempts").as_posix(), "--out", out.as_posix()])
        printed = capsys.readouterr().out
        assert rc == cli.EXIT_REFUSED, printed[-2000:]
        assert "could not read 3 items" in printed and locked.as_posix() in printed and (bad / attempt.name / seed_registry.PLAN_FILE).as_posix() in printed and "linked" in printed
        assert not out.exists() and not seed_registry.sidecar_path(out).exists()
        monkeypatch.setenv(seed_registry.ACCEPT_UNREAD_KNOB, "1")
        rc = cli.main(["seed-registry", "--scan", (scratch_tmp_root / "attempts").as_posix(), "--out", out.as_posix()])
        printed = capsys.readouterr().out
        assert rc == cli.EXIT_OK, printed[-2000:]
    finally:
        locked.chmod(0o775)
    sidecar = json.loads(seed_registry.sidecar_path(out).read_text(encoding="utf-8"))
    assert sidecar["accept_unread"] is True and sidecar["unread"] == 3
    assert [entry["path"] for entry in sidecar["walk_errors"]] == [locked.as_posix()]
    assert [entry["plan_path"] for entry in sidecar["plans_skipped"]] == [(bad / attempt.name / seed_registry.PLAN_FILE).as_posix()]
    assert [entry["path"] for entry in sidecar["symlinks_not_followed"]] == [(scratch_tmp_root / "attempts" / "linked").as_posix()]
    found = seed_registry.read_exclusion(out)
    assert found["scan"]["accept_unread"] is True and found["scan"]["walk_errors"] == 1 and found["scan"]["plans_skipped"] == 1 and found["scan"]["symlinks_not_followed"] == 1
    episodes = range(base.FIRST_EPISODE_ID, base.FIRST_EPISODE_ID + plan["settings"]["episodes"])
    assert sidecar["pairs_flown_receipt"] == 2 and set(found["seeds"]) == {*(seed for pair in plan["pairs"][:3] for seed in pair["seeds"].values()), *(base.episode_seed(pair["launcher_seed"], e) for pair in plan["pairs"][:3] for e in episodes)}
