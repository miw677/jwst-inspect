"""The evidence index covers every plan card, refuses an unexplained absent item or an escaping path, and digests directories by their own manifest when they carry one."""

from __future__ import annotations

import csv
import sys
from pathlib import Path

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
import build_evidence_index as index  # noqa: E402
import readable  # missing and untraversable paths both read as not mounted

PLAN = """# Plan

### G1-01 First Card (Baseline)

- **Status and dates:** completed base; original August.

### G1-02 Second Card

- **Dates:** September 14 to 18 draft; later.

### G1-03 Third Card

- **Dates:** September 14 to 25 specification.
- **Status on September 23:** accepted against new bar for the draft: detail follows.
"""


def layout(tmp_path: Path, cards: dict, **extra) -> tuple[Path, dict[str, Path]]:
    package = tmp_path / "package"
    (package / "plans").mkdir(parents=True)
    (package / "plans/plan.md").write_text(PLAN)
    (package / "config").mkdir()
    (package / "config/prov.yaml").write_text(yaml.safe_dump({"schema": "release_provenance_v1", "license_review_status": "pending", "license_review_owed_for": ["env"], "upstream": {"geo": {"license": "public domain"}, "env": {"license": "pending license review"}}}))
    (package / "docs").mkdir()
    (package / "docs/note.md").write_text("note\n")
    (package / "proof").mkdir()
    (package / "proof/manifest.json").write_text("{}\n")
    (package / "proof/a.html").write_text("a\n")
    (package / "bare").mkdir()
    (package / "bare/x.txt").write_text("x\n")
    payload = {"schema": index.MAP_SCHEMA, "plan": "package:plans/plan.md", "provenance": ["package:config/prov.yaml"], "cards": cards, **extra}
    map_path = package / "map.yaml"
    map_path.write_text(yaml.safe_dump(payload))
    return map_path, {"package": package, "group": tmp_path / "group", "shared": tmp_path / "shared"}


def test_every_card_and_state_resolves(tmp_path: Path) -> None:
    map_path, bases = layout(tmp_path, {
        "G1-01": {"evidence": [{"kind": "doc", "path": "package:docs/note.md"}, {"kind": "proof_set", "path": "package:proof"}, {"kind": "dir", "path": "package:bare"}]},
        "G1-02": {"evidence": [{"kind": "contract", "path": "package:interface/draft.yaml", "pending": "user/topic"}, {"kind": "run", "path": "package:runs/x", "absent_because": "not sealed yet"}]},
        "G1-03": {"reason": "planned"},
    }, reserved={"G1-20": "reserved"})
    built = index.build(map_path, bases=bases)
    states = {(r["card"], r["location"]): r for r in built["rows"]}
    assert built["cards"]["G1-01"] == {"title": "First Card (Baseline)", "status": "completed base"}
    assert built["cards"]["G1-02"]["status"] == "September 14 to 18 draft"
    assert built["cards"]["G1-03"]["status"] == "accepted against new bar for the draft (status on September 23)"
    assert states[("G1-01", "package:docs/note.md")]["digest_kind"] == "sha256"
    assert states[("G1-01", "package:proof")]["digest_kind"] == "manifest:manifest.json"
    assert states[("G1-01", "package:bare")]["digest_kind"] == "listing"
    assert states[("G1-02", "package:interface/draft.yaml")]["state"] == "pending_merge"
    assert states[("G1-02", "package:runs/x")]["state"] == "absent"
    assert {r["upstream"]: r["review"] for r in built["licences"]} == {"geo": "none owed", "env": "owed"}
    text = index.render_csv(built)
    assert list(csv.DictReader(text.splitlines()))[-1]["state"] == "reserved"


def test_an_unexplained_absent_item_fails(tmp_path: Path) -> None:
    map_path, bases = layout(tmp_path, {"G1-01": {"evidence": [{"kind": "doc", "path": "package:docs/missing.md"}]}, "G1-02": {"reason": "planned"}, "G1-03": {"reason": "planned"}})
    with pytest.raises(ValueError, match="neither a pending branch nor an absence reason"):
        index.build(map_path, bases=bases)


def test_an_unmapped_plan_card_fails(tmp_path: Path) -> None:
    map_path, bases = layout(tmp_path, {"G1-01": {"reason": "planned"}})
    with pytest.raises(ValueError, match="plan cards with no map entry"):
        index.build(map_path, bases=bases)


def test_a_path_escaping_its_root_is_refused(tmp_path: Path) -> None:
    map_path, bases = layout(tmp_path, {"G1-01": {"evidence": [{"kind": "doc", "path": "package:../outside"}]}, "G1-02": {"reason": "planned"}, "G1-03": {"reason": "planned"}})
    with pytest.raises(ValueError, match="escapes its root"):
        index.build(map_path, bases=bases)


def test_a_supplied_inputs_table_contributes_its_basis(tmp_path: Path) -> None:
    table = tmp_path / "supplied_inputs.csv"
    table.write_text("file,sha256,bytes,role,basis\nvehicle.usdz,ab,1,supplied_vehicle,licence remains with the owner\n")
    rows = index.licence_rows([("shared:supplied_inputs.csv", table)])
    assert rows == [{"provenance": "shared:supplied_inputs.csv", "upstream": "vehicle.usdz", "licence": "licence remains with the owner", "documented_in": "shared:supplied_inputs.csv", "review": "not recorded", "overall": ""}]


MAP = yaml.safe_load((ROOT / "config/evidence/task_card_map.yaml").read_text())


def test_every_package_location_exists_or_says_why() -> None:
    bases = {"package": ROOT, "group": Path("/unused"), "shared": Path("/unused")}
    missing = [(card, item["path"]) for card, entry in MAP["cards"].items() for item in (entry or {}).get("evidence", []) if item["path"].startswith("package:") and not index.resolve(item["path"], bases).exists() and not (item.get("pending") or item.get("absent_because"))]
    assert missing == []


def test_no_committed_row_is_still_pending_for_a_package_path_that_exists() -> None:
    rows = list(csv.DictReader((ROOT / "docs/handoffs/group1_evidence_index.csv").read_text().splitlines()))
    bases = {"package": ROOT, "group": Path("/unused"), "shared": Path("/unused")}
    stale = [(r["card"], r["location"]) for r in rows if r["state"] == "pending_merge" and r["location"].startswith("package:") and index.resolve(r["location"], bases).exists()]
    assert stale == [], "rebuild the index: these paths have merged"


@pytest.mark.skipif(not (readable.is_file("/data/groups/digital_twin/SOURCE_GENERATION.json") and readable.is_dir("/data/shared/assets")), reason="the group root and shared tree are not readable here")
def test_the_map_builds_against_the_live_roots() -> None:
    built = index.build(ROOT / "config/evidence/task_card_map.yaml")
    assert built["rows"] and built["licences"]


def test_the_committed_index_covers_every_plan_card_and_map_entry() -> None:
    cards = index.plan_cards(ROOT / "plans/active/group1_digital_twin_project_plan.md")
    mapped = yaml.safe_load((ROOT / "config/evidence/task_card_map.yaml").read_text())
    rows = list(csv.DictReader((ROOT / "docs/handoffs/group1_evidence_index.csv").read_text().splitlines()))
    assert {r["card"] for r in rows} == set(cards) | set(mapped["reserved"])
    listed = {(r["card"], r["location"]) for r in rows if r["location"]}
    expected = {(card, item["path"]) for card, entry in mapped["cards"].items() for item in (entry or {}).get("evidence", [])}
    assert listed == expected


def test_a_pending_item_whose_path_exists_is_refused(tmp_path: Path) -> None:
    cards = {"G1-01": {"evidence": [{"kind": "doc", "path": "package:docs/note.md", "pending": "someone/branch"}]}, "G1-02": {"reason": "none"}, "G1-03": {"reason": "none"}}
    map_path, bases = layout(tmp_path, cards)
    with pytest.raises(ValueError, match="the request merged, so remove the pending key"):
        index.build(map_path, bases=bases)


def test_every_committed_package_digest_matches_the_file() -> None:
    rows = list(csv.DictReader((ROOT / "docs/handoffs/group1_evidence_index.csv").read_text().splitlines()))
    bases = {"package": ROOT, "group": Path("/unused"), "shared": Path("/unused")}
    drifted = []
    for r in rows:
        if r["state"] != "present" or not r["location"].startswith("package:"):
            continue
        kind, value, _ = index.digest(index.resolve(r["location"], bases))
        if (kind, value) != (r["digest_kind"], r["digest"]):
            drifted.append((r["card"], r["location"], r["digest"][:16], value[:16]))
    assert drifted == [], "rebuild the index: these files changed since it was built"


def test_a_listing_digest_moves_with_a_same_length_content_change(tmp_path) -> None:
    folder = tmp_path / "receipts"
    folder.mkdir()
    (folder / "receipt.json").write_text('{"status": "accepted"}')
    kind, before, size = index.digest(folder)
    (folder / "receipt.json").write_text('{"status": "rejected"}')
    assert kind == "listing" and size == "1 files"
    assert index.digest(folder)[1] != before
