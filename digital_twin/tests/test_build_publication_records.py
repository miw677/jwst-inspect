"""Publication records come from a load check that covers exactly the current versions, with each limitation the check measured."""

from __future__ import annotations

import csv
import importlib.util
import sys
from pathlib import Path

import pytest
import readable  # missing and untraversable paths both read as not mounted

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("build_publication_records", ROOT / "tools" / "build_publication_records.py")
tool = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = tool
spec.loader.exec_module(tool)

LOAD_CHECKS = readable.RECORDS / "runs" / "reuse_reproduction"
CURRENT = Path("/data/shared/assets/CURRENT.csv")
# the October 28 check ran before jwst_inspect_scene v4, solar_system_observatory v7_r2 and surface_thermal_states v2 became current
OCT28 = LOAD_CHECKS / "reproduce_shared_assets_v1__20261028T105429Z__sdaingade__56556c" / "attempt" / "outputs" / "load_check" / "reproduce_digital_twin_20261028T105909Z.csv"


# the October 29 check of request 275 covered the 35 versions current then
OCT29 = LOAD_CHECKS / "reproduce_shared_assets_v1__20261029T192317Z__apmc5__2c8b89" / "attempt" / "outputs" / "load_check" / "reproduce_digital_twin_20261029T192541Z.csv"
INDEX = Path("/data/shared/assets/INDEX.csv")


@readable.needs(OCT29, INDEX)
def test_each_record_carries_what_the_load_check_measured(tmp_path: Path) -> None:
    # the asset index rows of the checked versions stand in for the current list of that day, so later releases do not move the test
    with OCT29.open(encoding="utf-8") as handle:
        checked = {(r["deliverable"], r["version"]) for r in csv.DictReader(handle)}
    with INDEX.open(encoding="utf-8") as handle:
        rows = [r for r in csv.DictReader(handle) if r["group"] == "digital_twin" and (r["deliverable"], r["version"]) in checked]
    current = tmp_path / "current.csv"
    with current.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=["group", "deliverable", "current_version", "pin_path", "defects"])
        writer.writeheader()
        writer.writerows({"group": r["group"], "deliverable": r["deliverable"], "current_version": r["version"], "pin_path": r["path"], "defects": r["defects"]} for r in rows)
    out_csv, out_md = tmp_path / "records.csv", tmp_path / "records.md"
    assert tool.main(["--load-csv", str(OCT29), "--current-csv", str(current), "--out-csv", str(out_csv), "--out-md", str(out_md)]) == 0
    with out_csv.open(encoding="utf-8") as handle:
        records = {(r["deliverable"], r["version"]): r for r in csv.DictReader(handle)}
    assert set(records) == checked and len(checked) == 35
    frame = records[("frame_reference", "v1")]
    assert frame["load_verdict"] == "LOADS" and "/data/shared/raw/manifest.csv" in frame["known_limitations"] and "inspector_microsat/versions/v2/frame_graph.json" in frame["known_limitations"]
    assert records[("inspector_microsat", "v3")]["run_record_state"] == "sealed_subfolder_readable" and records[("inspector_microsat", "v3")]["load_verdict"] == "REPRODUCIBLE"
    observatory = records[("solar_system_observatory", "v7_r2")]
    assert observatory["load_verdict"] == "LOADS" and observatory["known_limitations"].startswith("run record slurm_cancelled")
    text = out_md.read_text(encoding="utf-8")
    assert all(text.count(f"- **{d} {v}:**") == 1 for d, v in checked)


@readable.needs(OCT28, CURRENT)
def test_a_load_check_older_than_the_current_versions_is_refused(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    out = tmp_path / "records.csv"
    assert tool.main(["--load-csv", str(OCT28), "--current-csv", str(CURRENT), "--out-csv", str(out)]) == 2
    message = capsys.readouterr().err
    assert not out.exists() and "('jwst_inspect_scene', 'v4')" in message and "('jwst_inspect_scene', 'v3')" in message
