"""The fault pack reads a stage's render buffers from its own run when they are there, else from the sealed buffer snapshot, and refuses loudly when neither holds them; a sealed record keeps the render reports but not the npy buffers."""

from __future__ import annotations

from pathlib import Path

import pytest

from dtlib import fault_pack as fp
import readable  # missing and untraversable paths both read as not mounted

RECORDS = Path("/data/groups/digital_twin/records")
STUDY = "semantics_zones_anomalies"
RUN_ID = "c3_segment_figure_v1__20261004T231617Z__apmc5__15cc0f"
SNAPSHOT = "snapshots_20261008"

pytestmark = pytest.mark.skipif(not readable.is_file(RECORDS / "runs" / STUDY / SNAPSHOT / f"{RUN_ID}__buffers" / "seal.json"), reason="sealed buffer snapshot not mounted")


def sealed_run() -> dict:
    return fp.resolve_run(Path(RUN_ID), RECORDS, STUDY)


def test_a_sealed_run_without_its_renders_reads_the_buffer_snapshot() -> None:
    run = sealed_run()
    assert run["sealed"] and next((run["root"] / "outputs" / "renders").rglob("*.npy"), None) is None
    root = fp.buffer_root(run, "renders", RECORDS, STUDY, [SNAPSHOT])
    assert root == RECORDS / "runs" / STUDY / SNAPSHOT / f"{RUN_ID}__buffers" / "directory" / "outputs" / "renders"
    assert next(root.glob("*damage_mask.npy"), None) is not None


def test_no_snapshot_named_fails_loudly_with_every_place_it_looked() -> None:
    with pytest.raises(FileNotFoundError, match=f"{RUN_ID}__buffers"):
        fp.buffer_root(sealed_run(), "renders", RECORDS, STUDY, ["snapshots_19700101"])


def test_a_snapshot_wins_over_the_few_npy_files_a_sealed_record_keeps() -> None:
    run = fp.resolve_run(Path("anomaly_scene_combined_v1__20261005T064357Z__apmc5__35e4d9"), RECORDS, STUDY)
    assert next((run["root"] / "outputs" / "renders").rglob("*.npy"), None) is not None
    root = fp.buffer_root(run, "renders", RECORDS, STUDY, [SNAPSHOT])
    assert root.parent.parent.parent.name == f"{run['run_id']}__buffers"
    assert sum(1 for _ in root.rglob("*damage_mask.npy")) == 1260
