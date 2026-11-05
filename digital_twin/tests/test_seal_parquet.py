"""A sealed parquet table names its record and account-neutral tokens in its string cells, keeps every other column and its row count, and the manifest keeps the digest it had before the rewrite."""

import argparse
import csv
import getpass
import importlib.util
import json
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location("seal_attempts", ROOT / "tools" / "seal_attempts.py")
seal_attempts = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(seal_attempts)
from observatory.common import sha256  # noqa: E402


def attempt_with_table(base: Path, name: str) -> Path:
    """An allocated attempt whose search table names its renders by absolute path and one cell names the member's home."""
    attempt = base / name
    run = attempt / "outputs/runs/r1"
    (run / "renders").mkdir(parents=True)
    (run / "tables").mkdir(parents=True)
    paths = [str(run / "renders" / f"g00_c0{i}__rgb.npy") for i in range(3)]
    table = pa.table({
        "candidate": pa.array([0, 1, 2], type=pa.int64()),
        "cosine_distance": pa.array([0.21, 0.18, 0.16]),
        "rgb_path": pa.array(paths),
        "status": pa.array(["ok", None, f"/home/{getpass.getuser()}/photo.jpg"]).dictionary_encode(),
    })
    pq.write_table(table, run / "tables" / "search.parquet", compression="snappy")
    (attempt / "attempt.json").write_text(json.dumps({"experiment": "sim_to_real_gap_analysis"}))
    return attempt


def test_string_cells_name_the_record_and_the_rest_is_unchanged(tmp_path):
    attempt = attempt_with_table(tmp_path / "executions", "sim_to_real_gap_analysis__20260101T000000Z__someone__abc123")
    before = sha256(attempt / "outputs/runs/r1/tables/search.parquet")
    records = tmp_path / "records"
    result = seal_attempts.seal_attempt(argparse.Namespace(attempt=attempt, study="lighting_epochs", subtree=["attempt.json", "outputs"], package_root=[], workers=2, records=records))
    record = records / "lighting_epochs" / attempt.name
    sealed = pq.read_table(record / "attempt/outputs/runs/r1/tables/search.parquet")
    assert result["relocation"]["parquet_tables_rewritten"] == 1
    assert sealed.num_rows == 3
    assert sealed.column("candidate").to_pylist() == [0, 1, 2]
    assert sealed.column("cosine_distance").to_pylist() == [0.21, 0.18, 0.16]
    assert all(path.startswith(str(record / "attempt") + "/") for path in sealed.column("rgb_path").to_pylist())
    assert sealed.column("status").to_pylist() == ["ok", None, "${HOME}/photo.jpg"]
    assert pa.types.is_dictionary(sealed.schema.field("status").type)
    rows = {row["path"]: row for row in csv.DictReader((record / "manifest.csv").open())}
    row = rows["attempt/outputs/runs/r1/tables/search.parquet"]
    assert row["source_sha256"] == before
    assert row["sha256"] == sha256(record / "attempt/outputs/runs/r1/tables/search.parquet") != before
