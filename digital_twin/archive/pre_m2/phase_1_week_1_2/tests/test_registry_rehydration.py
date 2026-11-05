"""Which registry row a resumed attempt keeps for a file that regenerates identically.

The registry file is an append log across attempts. A deliverable is validated against the row that names it,
and the row carries the parameter hash of the attempt that wrote it, so keeping the wrong row fails a file that
is on disk, correct, and freshly written. Keeping the first distinct (path, bytes) pair keeps the oldest row
for exactly the deterministic files, which is most of them.
"""
from __future__ import annotations

import nbsource

# The five deliverables that failed at step 60 of 65, and the two hashes involved.
FIRST_ATTEMPT_HASH = "b9a7194d7bc5"
CURRENT_HASH = "547ff3642009"
THE_FIVE = ["src/convert_textures.py", "src/contract_rules.py",
            "materials/textures_model_a/texture_dependency_manifest.csv",
            "outputs/reports/contract_rules_config.json", "usd_files/physics_model_a.usda"]


def rehydrate():
    return nbsource.load_functions(["rehydrate_registry"], {})["rehydrate_registry"]


def log_of_five_attempts():
    """What the run's own registry file held: the same bytes, five times, under five configurations."""
    rows = []
    for created, param in [("2026-08-09T00:07:29+00:00", FIRST_ATTEMPT_HASH),
                           ("2026-08-09T01:01:17+00:00", "0ecab5fb58b2"),
                           ("2026-08-09T02:22:07+00:00", "7f914138fdb9"),
                           ("2026-08-09T02:55:10+00:00", "9bcf6c5cfa47"),
                           ("2026-08-09T03:26:06+00:00", CURRENT_HASH)]:
        rows.append({"path": "src/convert_textures.py", "sha256": "identical-every-attempt",
                     "created_utc": created, "parameter_hash": param, "producer": "8.1 conversion close-out"})
    return rows


def test_the_row_kept_is_the_newest_and_not_the_first_identical_one():
    kept = rehydrate()(log_of_five_attempts(), set())
    assert len(kept) == 1, f"a path was rehydrated {len(kept)} times; the log holds five rows for one file"
    assert kept[0]["parameter_hash"] == CURRENT_HASH, (
        f"the rehydrated row is stamped {kept[0]['parameter_hash']}, the configuration of the attempt that ran "
        "first. Deliverable validation compares that stamp against this run's, and five deliverables failed on it")


def test_a_path_this_attempt_has_written_is_left_alone():
    """config.yaml and the plan baseline are re-registered every attempt; their fresh rows must stand."""
    kept = rehydrate()(log_of_five_attempts(), {"src/convert_textures.py"})
    assert kept == [], "a row from an earlier attempt was restored over one this attempt wrote"


def test_rows_are_ordered_by_time_and_not_by_position_in_the_file():
    """Two attempts append to one file, and the second to finish is not always the second to start."""
    out_of_order = [
        {"path": "usd_files/physics_model_a.usda", "sha256": "a", "created_utc": "2026-08-09T03:26:31+00:00", "parameter_hash": CURRENT_HASH},
        {"path": "usd_files/physics_model_a.usda", "sha256": "a", "created_utc": "2026-08-09T00:07:55+00:00", "parameter_hash": FIRST_ATTEMPT_HASH},
    ]
    kept = rehydrate()(out_of_order, set())
    assert kept[0]["parameter_hash"] == CURRENT_HASH, "the last line of the file won rather than the newest row"


def test_every_path_is_carried_over_exactly_once():
    log = [dict(row, path=path) for path in THE_FIVE for row in log_of_five_attempts()]
    kept = rehydrate()(log, set())
    assert sorted(r["path"] for r in kept) == sorted(THE_FIVE)
    assert {r["parameter_hash"] for r in kept} == {CURRENT_HASH}
    assert [r["path"] for r in kept] == sorted(THE_FIVE), "the rehydrated rows are not in a stable order"


def test_a_file_whose_bytes_did_change_still_rehydrates_its_newest():
    changed = [
        {"path": "src/contract_rules.py", "sha256": "old", "created_utc": "2026-08-09T00:08:58+00:00", "parameter_hash": FIRST_ATTEMPT_HASH},
        {"path": "src/contract_rules.py", "sha256": "new", "created_utc": "2026-08-09T03:27:25+00:00", "parameter_hash": CURRENT_HASH},
    ]
    kept = rehydrate()(changed, set())
    assert len(kept) == 1 and kept[0]["sha256"] == "new"


def test_the_notebook_rehydrates_through_this_function():
    _index, cell = nbsource.cell_containing("_ckpt_registry_restored = 0")
    assert "rehydrate_registry(" in cell, "the resume path inlines its own loop again"
    assert "_seen_rows" not in cell, "the dedupe by (path, sha256) that kept the oldest row is back"
