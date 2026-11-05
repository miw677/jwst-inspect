"""Weekly status reports stay generated from their items files: tables match, owners are members, open items carry steps."""

import importlib.util
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location("weekly_status", ROOT / "tools/weekly_status.py")
weekly_status = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(weekly_status)
WEEKS = sorted(p.parent.name for p in (ROOT / "docs/reports/weekly_status/assets").glob("*/items.yaml"))
REPORT_WEEKS = [w for w in WEEKS if not weekly_status.yaml.safe_load((ROOT / "docs/reports/weekly_status/assets" / w / "items.yaml").read_text(encoding="utf-8")).get("interim")]


@pytest.mark.parametrize("stamp", REPORT_WEEKS)
def test_report_tables_match_items(stamp):
    """Every generated table in the report equals what its items file renders."""
    items = weekly_status.load_items(stamp)
    text = weekly_status.report_md(items).read_text(encoding="utf-8")
    generated = weekly_status.render_blocks(items)
    found = {m.group("name"): m.group("body") for m in weekly_status.BLOCK.finditer(text)}
    assert set(generated) <= set(found), f"missing blocks {set(generated) - set(found)}"
    for name, body in generated.items():
        assert found[name] == body, f"{stamp} {name} drifted from items.yaml; run tools/weekly_status.py render {stamp}"


@pytest.mark.parametrize("stamp", WEEKS)
def test_items_owners_and_steps(stamp):
    """Assignees are group members and each open item gives every assignee steps."""
    items = weekly_status.load_items(stamp)
    members = set(items["members"])
    for section in weekly_status.SECTIONS:
        for row in items.get(section, []):
            assert row["assigned"], f"{row['id']} has no assignee"
            assert set(row["assigned"]) <= members, f"{row['id']} assigns {set(row['assigned']) - members}"
    for row in items.get("handoffs", []):
        assert row["handoff"] in weekly_status.HANDOFF_VALUES, f"{row['id']} handoff {row['handoff']!r} is not Yes, No or Partially"
        assert row["notes"] and row["due"], f"{row['id']} lacks notes or a due date"
        assert row.get("location"), f"{row['id']} names no published or planned location"
    for section in weekly_status.TABLE_SECTIONS:
        for row in items.get(section, []):
            assert row.get("cards"), f"{row['id']} names no task card"
            cell = weekly_status.task_cell(row if section != "risks" else {"cards": row["cards"]})
            assert any(card in cell for card in row["cards"]), f"{row['id']} Task cell hides its cards: {cell}"
    for row in items["open_items"]:
        if row.get("status", "open") == "open":
            assert set(row["assigned"]) <= set(row["steps"]), f"{row['id']} lacks steps for {set(row['assigned']) - set(row['steps'])}"
            assert row["files"] and row["done_when"], f"{row['id']} lacks files or a closing test"


@pytest.mark.parametrize("stamp", WEEKS)
def test_task_table_covers_the_plan_and_open_rows_say_what_is_missing(stamp):
    """A week with a task table lists every plan card with a valid status, and each open row states what is missing and the next step."""
    items = weekly_status.load_items(stamp)
    if not items.get("tasks"):
        pytest.skip(f"{stamp} predates the task table")
    assert weekly_status.task_coverage_problems(items) == []
    assert weekly_status.open_note_problems(items) == []


@pytest.mark.parametrize("stamp", WEEKS)
def test_no_open_row_waits_on_another_group(stamp):
    """A week that declares that publication completes a task has no open row or closing test waiting on another group's receipt or sign-off."""
    assert weekly_status.wait_problems(weekly_status.load_items(stamp)) == []


def test_wait_rule_names_rows_that_wait_on_another_group():
    """Receipts, signatures and another group's recorded result are refused on open rows and closing tests; our own acceptance record and a done row are not."""
    items = {
        "completion_rule": "publication",
        "this_week": [],
        "next_week": [],
        "tasks": [
            {"id": "TS-A", "status": "Partially", "notes": "**Missing:** the Oct 2 acceptance record and fixtures. **Next:** fixtures Oct 2."},
            {"id": "TS-B", "status": "Partially", "notes": "**Missing:** 4 signatures. **Next:** fixtures."},
        ],
        "handoffs": [
            {"id": "HO-A", "handoff": "Partially", "notes": "**Missing:** nothing of ours. **Next:** Group 3 runs the test and records it."},
            {"id": "HO-B", "handoff": "Yes", "notes": "Published; Group 2's receipt arrived."},
        ],
        "open_items": [{"id": "OI-A", "done_when": ["Every signer has approved."]}],
    }
    problems = weekly_status.wait_problems(items)
    assert [p.split(" waits")[0] for p in problems] == ["tasks TS-B", "handoffs HO-A", "open item OI-A closing test"]
    assert weekly_status.wait_problems({**items, "completion_rule": None}) == []


def test_open_note_rule_names_the_row():
    """An open row without Missing and Next is reported by section and id; a done task is not."""
    items = {"tasks": [{"id": "TS-A", "status": "Partially", "notes": "work continues"}, {"id": "TS-B", "status": "Done", "notes": "delivered"}], "this_week": [], "next_week": [], "handoffs": []}
    problems = weekly_status.open_note_problems(items)
    assert len(problems) == 1 and "tasks TS-A" in problems[0]


def test_notebook_tasks_use_plan_card_ids():
    """Every notebook's task cards are plan card ids, so the map groups by real tasks."""
    mapping = weekly_status.yaml.safe_load((ROOT / "docs/reports/notebook_tasks.yaml").read_text(encoding="utf-8"))["notebooks"]
    assert mapping, "notebook_tasks.yaml maps no notebooks"
    pattern = weekly_status.re.compile(r"^(G[1-3]-\d{2}S?|X-\d{2}S?)$")
    assert all(cards and all(pattern.match(c) for c in cards) for cards in mapping.values())


def test_task_cell_always_shows_cards():
    """A task text without a card id gets its cards appended; a risk row shows its cards alone."""
    assert weekly_status.task_cell({"task": "Physics findings", "cards": ["G1-22", "G1-23"]}) == "**Physics findings (G1-22, G1-23)**"
    assert weekly_status.task_cell({"task": "G1-18 Regression suite", "cards": ["G1-18"]}) == "**G1-18 Regression suite**"
    assert weekly_status.task_cell({"cards": ["G1-06", "G1-14"]}) == "**G1-06, G1-14**"


def test_unquoted_hash_is_refused(tmp_path, monkeypatch):
    """An unquoted ' #' inside a value would be read as a comment and truncate the text, so loading refuses it."""
    week = tmp_path / "assets" / "2099-01-01"
    week.mkdir(parents=True)
    (week / "items.yaml").write_text("schema: dt-weekly-items-v1\nnotes: approve #63 first\n", encoding="utf-8")
    monkeypatch.setattr(weekly_status, "REPORTS", tmp_path)
    with pytest.raises(SystemExit, match="unquoted"):
        weekly_status.load_items("2099-01-01")


def test_redaction_withholds_credential_sentences():
    """Collect withholds a sentence about a credential and keeps the rest of the excerpt."""
    text = "Request 70 merged. The Cursor API key no longer appears in process arguments. Agent credentials cannot approve or merge."
    scrubbed, withheld = weekly_status.redact_sentences(text, weekly_status.redaction_rule())
    assert withheld == 1
    assert "API key" not in scrubbed
    assert scrubbed.startswith("Request 70 merged.") and scrubbed.endswith("Agent credentials cannot approve or merge.")


def test_unfetched_request_ref_is_named():
    """A notebook request this clone has not fetched is named by its local ref, never read as an empty branch."""
    missing = weekly_status.missing_refs({"notebook_requests": [99999]})
    assert weekly_status.request_ref(99999) in missing


def test_redaction_leaves_ordinary_uses_alone():
    """Rotations, cache keys and exposed defects are not credential handling and stay in the sources."""
    text = "The film makes one full rotation around JWST. The launch key covers the stage inputs. The session exposed a defect. The token needs rotation."
    scrubbed, withheld = weekly_status.redact_sentences(text, weekly_status.redaction_rule())
    assert withheld == 1
    assert "rotation around JWST" in scrubbed and "launch key" in scrubbed and "exposed a defect" in scrubbed


def executive_items(**overrides):
    """A minimal executive week whose report text the style rules read."""
    items = {
        "report_style": "executive",
        "report_date": weekly_status.date(2026, 10, 8),
        "this_week": [{"id": "TW-A", "what": "Publish the damaged telescope scenes.", "notes": "Published."}],
        "next_week": [{"id": "NW-A", "what": "Publish scene v2.", "notes": "**Missing:** the gate run. **Next:** run it."}],
        "tasks": [{"id": "TS-A", "what": "Build the anomaly scenes.", "notes": "**Missing:** v2. **Next:** rerun."}],
        "risks": [{"id": "R-A", "open_item": "OI-1", "reviewed": weekly_status.date(2026, 10, 8)}],
    }
    return {**items, **overrides}


def test_executive_style_refuses_the_evidence_trail():
    """Decision ids, request, PR and job numbers, test and gate counts, run identifiers and presentation lighting are named; measured results pass."""
    text = "Merged with request 148 (D-apmc5-288), job 12457, passes 179 of 182 gates and 29 of 29 overlay checks, run 7a6ab9, under one display stretch, for Groups 2 and 3, closing OI-08 and H-03 at CP5b."
    problems = weekly_status.exec_style_problems(executive_items(), text)
    named = " ".join(problems)
    for family in ("decision id", "request number", "job number", "test or gate count", "run identifier", "presentation lighting", "group number", "internal id"):
        assert family in named, family
    clean = "The camera resolves the relief of 4 of the 7 craters at 5 m, where a pixel spans 1.08 mm; 55 damages in 26 scenes for the Benchmark team under G1-24 and X-05S."
    assert weekly_status.exec_style_problems(executive_items(), clean) == []
    assert weekly_status.exec_style_problems({**executive_items(), "report_style": None}, text) == []


def test_executive_style_requires_task_descriptions_reviewed_risks_and_one_risk_per_item():
    """A row without `what`, a risk not re-assessed this week, two open risks on one open item and an empty next week are each refused."""
    items = executive_items(
        tasks=[{"id": "TS-A", "notes": "**Missing:** v2. **Next:** rerun."}],
        risks=[{"id": "R-A", "open_item": "OI-1", "reviewed": weekly_status.date(2026, 10, 1)}, {"id": "R-B", "open_item": "OI-1", "reviewed": weekly_status.date(2026, 10, 8)}, {"id": "R-C", "open_item": "OI-1", "status": "closed"}],
        next_week=[],
    )
    problems = " ".join(weekly_status.exec_style_problems(items, ""))
    assert "tasks TS-A" in problems and "not re-assessed this week" in problems and "['R-A']" in problems
    assert "R-A and R-B repeat one open item OI-1" in problems and "R-C" not in problems
    assert "next_week has no rows" in problems


def test_executive_notes_lead_with_what_the_task_is():
    """The task table shows the plain description before the status notes in an executive week only."""
    row = {"id": "TS-A", "what": "Build the anomaly scenes.", "notes": "**Missing:** v2."}
    assert weekly_status.row_notes(executive_items(), row) == "Build the anomaly scenes. **Missing:** v2."
    assert weekly_status.row_notes({}, row) == "**Missing:** v2."


def test_init_starts_next_week_empty_and_reopens_every_risk_review(tmp_path, monkeypatch):
    """A new week carries next week into this week, leaves next week to be written, clears risk reviews and marks the week executive; a same-day revision keeps its rows."""
    monkeypatch.setattr(weekly_status, "REPORTS", tmp_path)
    monkeypatch.setattr(weekly_status, "PACKAGE", tmp_path)
    template = tmp_path / "template"
    template.mkdir()
    (template / "weekly_report_template.md").write_text("# Report\n", encoding="utf-8")
    monkeypatch.setattr(weekly_status, "TEMPLATE", template)
    previous = tmp_path / "assets" / "2099-01-01"
    previous.mkdir(parents=True)
    items = {"report_date": "2099-01-01", "report_stem": "2099-01-01_group1_weekly_status", "this_week": [{"id": "TW-A"}], "next_week": [{"id": "NX-A", "task": "Scene v2", "what": "Publish scene v2.", "cards": ["G1-09"], "due": "Jan 8", "assigned": ["A"]}], "handoffs": [{"id": "HO-A", "handoff": "Yes"}, {"id": "HO-B", "handoff": "No"}], "risks": [{"id": "R-A", "reviewed": "2099-01-01"}, {"id": "R-B", "status": "closed"}], "open_items": []}
    (previous / "items.yaml").write_text(weekly_status.yaml.safe_dump(items), encoding="utf-8")
    weekly_status.cmd_init(weekly_status.argparse.Namespace(stamp="2099-01-08", previous="2099-01-01"))
    week = weekly_status.yaml.safe_load((tmp_path / "assets" / "2099-01-08" / "items.yaml").read_text(encoding="utf-8"))
    assert [r["id"] for r in week["this_week"]] == ["NX-A"] and week["this_week"][0]["what"] == "Publish scene v2."
    assert week["next_week"] == [] and "reviewed" not in week["risks"][0] and week["report_style"] == "executive"
    assert [r["id"] for r in week["handoffs"]] == ["HO-B"] and [r["id"] for r in week["risks"]] == ["R-A"]
    week["handoffs"], week["risks"] = [{"id": "HO-A", "handoff": "Yes"}, {"id": "HO-B", "handoff": "No"}], [{"id": "R-A"}, {"id": "R-B", "status": "closed"}]
    (tmp_path / "assets" / "2099-01-08" / "items.yaml").write_text(weekly_status.yaml.safe_dump(week), encoding="utf-8")
    weekly_status.cmd_init(weekly_status.argparse.Namespace(stamp="2099-01-08_r2", previous="2099-01-08"))
    revision = weekly_status.yaml.safe_load((tmp_path / "assets" / "2099-01-08_r2" / "items.yaml").read_text(encoding="utf-8"))
    assert [r["id"] for r in revision["this_week"]] == ["NX-A"] and revision["next_week"] == []
    assert [r["id"] for r in revision["handoffs"]] == ["HO-A", "HO-B"] and [r["id"] for r in revision["risks"]] == ["R-A", "R-B"]


def test_media_rule_requires_a_caption_and_purpose_on_every_figure_and_video(tmp_path):
    """In a captioned week a figure or video with a short caption or purpose, or one naming the evidence trail, is refused; other weeks are untouched."""
    words = " ".join(["word"] * 20)
    figures = [{"file": "f01.png", "caption": "Drill result.", "purpose": "Shows the drill."}, {"file": "f02.png", "caption": words, "purpose": words}]
    (tmp_path / "figures_manifest.json").write_text(weekly_status.json.dumps({"figures": figures}), encoding="utf-8")
    items = {"media_rule": "captioned", "videos": [{"id": "v01", "caption": f"Rendered in job 12345 {words}", "purpose": words}]}
    problems = " ".join(weekly_status.media_problems(items, tmp_path))
    assert "figure f01.png has a caption of 2 words" in problems and "figure f01.png has a purpose of 3 words" in problems
    assert "f02.png" not in problems and "video v01 caption or purpose names the evidence trail" in problems
    assert weekly_status.media_problems({"videos": items["videos"]}, tmp_path) == []


def test_difference_panel_measures_where_two_frames_differ(tmp_path):
    """A difference panel reports the largest change in levels and the share of changed pixels, and refuses frames of different sizes."""
    import numpy as np
    from PIL import Image

    spec = importlib.util.spec_from_file_location("build_weekly_status_figures", ROOT / "tools/build_weekly_status_figures.py")
    figures = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(figures)
    a = np.zeros((4, 8, 3), dtype=np.uint8)
    b = a.copy()
    b[0, :2] = 3
    Image.fromarray(a).save(tmp_path / "a.png")
    Image.fromarray(b).save(tmp_path / "b.png")
    Image.fromarray(np.zeros((5, 8, 3), dtype=np.uint8)).save(tmp_path / "c.png")
    panel, stats = figures.difference_panel(tmp_path / "a.png", tmp_path / "b.png", 10.0, None, np)
    assert panel.size == (8, 4) and stats["max_levels"] == 3 and stats["changed_px_share"] == 0.0625 and stats["gain"] == 10.0
    with pytest.raises(ValueError, match="differ in size"):
        figures.difference_panel(tmp_path / "a.png", tmp_path / "c.png", 1.0, None, np)


def test_figure_allowance_raises_the_cap_only_with_a_stated_reason(monkeypatch):
    """Without an allowance the cap is the knob; an allowance raises it, and a reason too short to say what the extra figures answer is refused."""
    monkeypatch.setenv("DT_REPORT_MAX_FIGURES", "5")
    assert weekly_status.figure_limit({}) == (5, [])
    reason = "the faculty ethics review asked for evidence on four questions the weekly figures do not show"
    assert weekly_status.figure_limit({"figure_allowance": {"max": 8, "reason": reason}}) == (8, [])
    limit, problems = weekly_status.figure_limit({"figure_allowance": {"max": 8, "reason": "ethics"}})
    assert limit == 8 and "1 words against a minimum of 12" in problems[0]


def test_leak_check_chart_draws_every_render_and_refuses_an_unknown_family(tmp_path):
    """The leak chart counts every published row by damage family with its worst count, and a scene outside the known families stops it."""
    spec = importlib.util.spec_from_file_location("build_weekly_status_figures", ROOT / "tools/build_weekly_status_figures.py")
    figures = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(figures)
    table = tmp_path / "leak_check.csv"
    table.write_text("scene,worst_px,allowed_px,status\ntear_a,0,1000,PASS\ntear_b,2,1000,PASS\ncrater_c3_seg01,745,1000,PASS\n", encoding="utf-8")
    image, stats = figures.leak_check_chart({"source": str(table), "x_label": "pixels"})
    assert image.width > 0 and stats["renders"] == 3 and stats["families"] == {"Tears": 2, "Craters": 1} and stats["worst_px"]["Craters"] == 745
    table.write_text("scene,worst_px,allowed_px,status\nplume,0,1000,PASS\n", encoding="utf-8")
    with pytest.raises(ValueError, match="matches no damage family"):
        figures.leak_check_chart({"source": str(table), "x_label": "pixels"})


def test_detection_counts_chart_reads_found_and_present_per_range_and_refuses_a_missing_family(tmp_path):
    """The detection chart reports each camera set's found sites per range and family beside the sites present, and stops when a range lacks a family."""
    spec = importlib.util.spec_from_file_location("build_weekly_status_figures", ROOT / "tools/build_weekly_status_figures.py")
    figures = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(figures)
    table = tmp_path / "counts.csv"
    table.write_text("distance,family_class,preset_role,sites,v2_best,v3_visible_best\nsite,crater,family,5,0,5\nsite,crater,shadow,5,0,4\nsurvey,crater,family,5,0,0\n", encoding="utf-8")
    chart = {"source": str(table), "panels": {"site": "near", "survey": "far"}, "families": {"crater": "Craters"}, "bars": {"v2_best": "before", "v3_visible_best": "after"}, "y_label": "sites"}
    image, stats = figures.detection_counts_chart(chart)
    assert image.width > 0 and stats["site"]["v3_visible_best"] == {"crater": 5} and stats["site"]["sites"] == {"crater": 5} and stats["survey"]["v3_visible_best"] == {"crater": 0}
    table.write_text("distance,family_class,preset_role,sites,v2_best,v3_visible_best\nsite,crater,family,5,0,5\n", encoding="utf-8")
    with pytest.raises(ValueError, match="has no survey row"):
        figures.detection_counts_chart(chart)


def test_grid_tiles_share_tile_px_and_nearest_keeps_source_pixels_as_blocks(tmp_path):
    """A grid with tile_px brings every tile to that size, and nearest resampling keeps a two-pixel source as two flat blocks."""
    import numpy as np
    from PIL import Image, ImageFont

    spec = importlib.util.spec_from_file_location("build_weekly_status_figures", ROOT / "tools/build_weekly_status_figures.py")
    figures = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(figures)
    two = np.zeros((1, 2, 3), dtype=np.uint8)
    two[0, 1] = 255
    Image.fromarray(two).save(tmp_path / "two.png")
    Image.fromarray(np.full((8, 8, 3), 128, dtype=np.uint8)).save(tmp_path / "grey.png")
    grid = {"file": "g.png", "kind": "grid", "columns": 2, "tile_px": [40, 20], "tile_resample": "nearest", "caption": "c", "tiles": [{"path": str(tmp_path / "two.png")}, {"path": str(tmp_path / "grey.png")}]}
    row = figures.build_figure(grid, tmp_path, 1600, ImageFont.load_default(), {})
    sheet = np.asarray(Image.open(tmp_path / "g.png").convert("RGB"))
    assert row["px"] == [80, 20] and set(np.unique(sheet[:, :20, 0])) == {0} and set(np.unique(sheet[:, 20:40, 0])) == {255}


@pytest.mark.parametrize("stamp", WEEKS)
def test_every_items_week_has_its_report_or_is_marked_interim(stamp):
    """A week's items file either has its report beside it or declares itself an interim closure record."""
    items = weekly_status.load_items(stamp)
    assert items.get("interim") or weekly_status.report_md(items).is_file(), f"{stamp} has no report; mark an interim closure record with `interim: true`"
