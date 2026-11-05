"""The publication bar for figures, and the document structure the reports and the compute record navigate by.

Four things here are cheap to check statically and were all wrong in the reviewed revision: every figure states what
it decides with that metric's bar and sample count, the telemetry phase labels name the section they actually open,
the section numbers are unique and in order, and the contents list agrees with the headings it claims to index. The
fifth, `save_fig`'s own behaviour, is exercised by executing the notebook's definition against a real figure.
"""
from __future__ import annotations

import ast
import hashlib
import json
import re

import matplotlib
import pytest

matplotlib.use("Agg")
import matplotlib.pyplot as plt

import nbsource

HEADING_RE = re.compile(r"(#{1,4})\s+(\d+(?:\.\d+)*)\.?\s+(.*)")


def headings():
    """Every numbered heading as (cell index, level, number, title), in notebook order."""
    out = []
    for index, source in nbsource.markdown_cells():
        if index == 0:
            continue
        for line in source.split("\n"):
            match = HEADING_RE.match(line)
            if match:
                out.append((index, len(match.group(1)), match.group(2), match.group(3).strip()))
                break
    return out


def section_at(cell_index, heads):
    """The section number a cell belongs to: the last numbered heading at or before it."""
    prior = [number for index, _level, number, _title in heads if index <= cell_index]
    return prior[-1] if prior else None


# --------------------------------------------------------------------------------------------- figures

def test_every_figure_states_what_it_decides_its_bar_and_its_samples():
    """A figure whose caption a reader has to guess at is a picture; the three fields are arguments, not conventions."""
    problems = []
    calls = 0
    for index, source in nbsource.code_cells():
        for node in ast.walk(ast.parse(source)):
            if not (isinstance(node, ast.Call) and getattr(node.func, "id", None) == "save_fig"):
                continue
            calls += 1
            given = {keyword.arg for keyword in node.keywords}
            missing = sorted({"kind", "decides", "bar", "samples"} - given)
            name = ast.unparse(node.args[1]) if len(node.args) > 1 else "<positional>"
            if missing:
                problems.append(f"cell {index}: save_fig({name}) omits {missing}")
    assert calls >= 30, f"expected the notebook's full figure set at the call sites, found {calls}"
    assert not problems, "figures without a caption contract:\n  " + "\n  ".join(problems)


def test_no_figure_sets_its_own_type_size_or_layout():
    """One style module owns typography and layout; a figure that sets 7-point text by hand is how the review found it."""
    offenders = []
    for index, source in nbsource.code_cells():
        for pattern, what in ((r"fontsize=\d", "a literal font size"), (r'"fontsize":\s*\d', "a literal font size"),
                              (r"labelsize=\d", "a literal tick size"), (r"tight_layout\(", "its own layout pass")):
            for match in re.finditer(pattern, source):
                offenders.append(f"cell {index}: {what} at {source[max(0, match.start() - 40):match.end()]!r}")
    assert not offenders, "figures must take type and layout from the style module:\n  " + "\n  ".join(offenders)


def test_the_vector_kinds_are_the_kinds_a_reader_zooms_into():
    """Plots and tables are text and lines and ship as vector; a plate is rendered pixels and stays raster."""
    assert nbsource.knob_default("FIG_VECTOR_KINDS") == "plot,table"
    assert nbsource.knob_default("FIG_MAX_MPIX") == 3.0
    assert nbsource.knob_default("FIG_BASE_PT") >= 11, "the review could not read the previous 7 and 9 point figures"
    palette = nbsource.knob_default("FIG_PALETTE").split(",")
    assert len(palette) >= 8 and all(re.fullmatch(r"#[0-9a-fA-F]{6}", c) for c in palette)
    assert palette[0].lower() == "#76b900", "the subject series carries NVIDIA green"


@pytest.fixture(scope="module")
def figure_writer(tmp_path_factory):
    """The notebook's own save_fig, its style module, and a directory to write into."""
    style_source = nbsource.block("FIGURE_STYLE = {", "PALETTE = [c.strip()", "print(\"5.1.1")
    figures = tmp_path_factory.mktemp("figures")
    namespace = {
        "plt": plt, "re": re, "json": json, "hashlib": hashlib, "DIR_FIGS": figures,
        "FIG_PALETTE": nbsource.knob_default("FIG_PALETTE"), "FIG_DPI": nbsource.knob_default("FIG_DPI"),
        "FIG_BASE_PT": nbsource.knob_default("FIG_BASE_PT"), "FIG_MAX_MPIX": nbsource.knob_default("FIG_MAX_MPIX"),
        "FIG_TIGHT_BBOX_MAX": nbsource.knob_default("FIG_TIGHT_BBOX_MAX"),
        "FIG_VECTOR_KINDS": nbsource.knob_default("FIG_VECTOR_KINDS"),
        "REVIEW_REQUIRED_FIGS": nbsource.knob_default("REVIEW_REQUIRED_FIGS"),
        "RUN_ID": "test_run", "GLOBAL_SEED": 7, "STABLE_CONFIG_HASH": "0" * 16,
        "utc_now": lambda: "2026-08-08T00:00:00+00:00",
        "record_artifact": lambda *a, **k: None,
        "atomic_write_text": lambda path, text, **k: path.write_text(text),
        "logger": type("L", (), {"info": staticmethod(lambda *a, **k: None)})(),
    }
    exec(compile(style_source, "<notebook style>", "exec"), namespace)
    _, save_fig_source = nbsource.function_source("save_fig")
    exec(compile(save_fig_source, "<notebook save_fig>", "exec"), namespace)
    return namespace, figures


def test_a_plot_ships_a_vector_companion_and_a_plate_does_not(figure_writer):
    namespace, figures = figure_writer
    for kind, expect_vector in (("plot", True), ("plate", False), ("table", True)):
        fig, ax = plt.subplots(figsize=(4, 3))
        ax.plot([0, 1], [0, 1])
        namespace["save_fig"](fig, f"{kind}_case.png", kind=kind, decides="that the writer honours its kind.",
                              bar="the kind's own promise", samples="1 synthetic figure")
        plt.close(fig)
        assert (figures / f"{kind}_case.png").exists()
        assert (figures / f"{kind}_case.svg").exists() is expect_vector, f"{kind} vector companion should be {expect_vector}"
    row = namespace["figure_row"]("plot_case.png")
    assert row["vector"] == "plot_case.svg" and row["megapixels"] < 3.0
    caption = namespace["figure_caption"]("plot_case.png", "Figure 1")
    assert caption.startswith("Figure 1: that the writer honours its kind.") and "1 synthetic figure" in caption
    assert namespace["figure_ref"]("plot_case.png") == "![plot case](../figures/plot_case.svg)"
    assert namespace["figure_ref"]("plate_case.png") == "![plate case](../figures/plate_case.png)"


def test_a_figure_missing_a_caption_field_or_a_known_kind_fails_at_the_call_site(figure_writer):
    namespace, _ = figure_writer
    fig, ax = plt.subplots(figsize=(3, 2))
    ax.plot([0, 1], [1, 0])
    with pytest.raises(AssertionError, match="must state what it decides"):
        namespace["save_fig"](fig, "no_caption.png", kind="plot", decides="something", bar="", samples="1")
    with pytest.raises(AssertionError, match="is not one of"):
        namespace["save_fig"](fig, "bad_kind.png", kind="diagram", decides="x", bar="y", samples="z")
    plt.close(fig)


def test_the_raster_ceiling_is_enforced_by_lowering_the_dots_per_inch(figure_writer):
    """The reviewed run shipped a 5.4-megapixel screenshot of a line drawing; the writer now cannot."""
    namespace, figures = figure_writer
    fig, ax = plt.subplots(figsize=(16, 24))
    ax.plot([0, 1], [0, 1])
    namespace["save_fig"](fig, "huge.png", kind="plot", decides="that a large canvas cannot escape the ceiling.",
                          bar=f"{namespace['FIG_MAX_MPIX']} megapixels", samples="1 synthetic figure")
    plt.close(fig)
    row = namespace["figure_row"]("huge.png")
    assert row["megapixels"] <= namespace["FIG_MAX_MPIX"] + 1e-6, row
    assert row["raster_dpi"] < namespace["FIG_DPI"], "the ceiling is met by resolution, not by cropping"
    assert namespace["figure_audit"]()["state"] == "figure_publication_pass"
    assert namespace["figure_audit"](required=["never_written.png"])["missing_required"] == ["never_written.png"]


def test_the_figure_ledger_keys_by_name_so_a_resumed_step_cannot_double_count(figure_writer):
    namespace, _ = figure_writer
    before = len(namespace["FIGURE_LEDGER"])
    for _ in range(2):
        fig, ax = plt.subplots(figsize=(4, 3))
        ax.plot([0, 1], [0, 1])
        namespace["save_fig"](fig, "redrawn.png", kind="plot", decides="that a redraw replaces its row.",
                              bar="one row per figure", samples="2 draws")
        plt.close(fig)
    assert len(namespace["FIGURE_LEDGER"]) == before + 1


# --------------------------------------------------------------------------------------------- structure

def test_every_telemetry_phase_label_names_the_section_it_opens():
    """Section 13.3 keys the compute record and the artifact attribution by the phase label's leading number."""
    heads = headings()
    mismatches = []
    labels = 0
    for index, source in nbsource.code_cells():
        for match in re.finditer(r'TEL\.set_phase\("([^"]+)"\)', source):
            labels += 1
            label = match.group(1)
            number = label.split(" ")[0]
            section = section_at(index, heads)
            if not (section and (section == number or section.startswith(number + ".") or number.startswith(section + "."))):
                mismatches.append(f"cell {index}: phase {label!r} sits in section {section}")
    assert labels >= 40, f"expected the notebook's phase labels, found {labels}"
    assert not mismatches, "phase labels that name a section they are not in:\n  " + "\n  ".join(mismatches)


def test_section_numbers_are_unique_and_in_order():
    """A duplicated 3.2 and an out-of-sequence 4b are how the contents list and the phase labels drifted apart."""
    numbers = [number for _index, _level, number, _title in headings()]
    duplicates = sorted({n for n in numbers if numbers.count(n) > 1})
    assert not duplicates, f"section numbers used more than once: {duplicates}"
    keyed = [tuple(int(part) for part in number.split(".")) for number in numbers]
    out_of_order = [f"{numbers[i]} follows {numbers[i - 1]}" for i in range(1, len(keyed)) if keyed[i] < keyed[i - 1]]
    assert not out_of_order, "sections out of sequence:\n  " + "\n  ".join(out_of_order)


def test_the_contents_list_is_the_headings_it_claims_to_index():
    """The reviewed contents list named sections that had been renumbered and missed nine that exist."""
    _, contents = nbsource.cells()[0][0], nbsource.cells()[0][2]
    listed = re.findall(r"- \[(\d+(?:\.\d+)*)\.? ([^\]]+)\]\(#([^)]+)\)", contents)
    expected = [(number, title, "sec" + number.replace(".", "-"))
                for _index, level, number, title in headings() if level <= 3]
    assert listed == expected, ("the contents list must be generated from the headings:\n  listed but not a heading: "
                                f"{[e for e in listed if e not in expected]}\n  heading but not listed: {[e for e in expected if e not in listed]}")


def test_every_indexed_heading_carries_the_anchor_the_contents_list_links_to():
    anchors = {anchor for _index, _level, number, _title in headings() for anchor in ["sec" + number.replace(".", "-")]}
    present = set()
    for _index, source in nbsource.markdown_cells():
        present |= set(re.findall(r'<a id="(sec[^"]+)"></a>', source))
    assert not anchors - present, f"headings whose anchor is missing, so the contents link goes nowhere: {sorted(anchors - present)}"


# --------------------------------------------------------------------------------------------- media and bars

def test_the_media_set_is_built_in_every_run_mode_and_read_from_the_directory():
    """outputs/media was empty in the reviewed run while the step that fills it reported success."""
    index, source = nbsource.cell_containing("media_frame_specs = [")
    assert "TEL.set_phase(\"9.5 media set\")" in source
    assert "if EXTENDED_VISUALS:" in source and "media_expected = {" in source, \
        "the declared media set must depend on the run mode rather than on what happens to be on disk"
    assert 'for p in sorted(DIR_MEDIA.glob("*"))' in source, "the media bar reads the directory, not the step's own report"
    assert "MEDIA_MIN_FRAMES" in source and "assert media_delivery_state ==" in source
    for guard in ("if EXTENDED_VISUALS:", "hero_scene_check_model_a.png"):
        assert guard in source
    assert nbsource.knob_default("MEDIA_MIN_FRAMES") >= 6


def test_the_figure_bar_and_the_media_bar_are_release_required_states():
    _, states = nbsource.cell_containing('"figure_publication": figure_publication_state,')
    assert '"media_delivery": media_delivery_state,' in states
    required = nbsource.knob_default("RELEASE_REQUIRED_STATES")
    assert "figure_publication=figure_publication_pass;" in required and "media_delivery=media_delivery_pass;" in required


# --------------------------------------------------------------------------------------------- the checker itself

def _checker():
    """The notebook's own static checker, imported from assets/rework rather than re-implemented here."""
    import importlib.util

    path = nbsource.P1_ROOT / "assets" / "rework" / "check_order.py"
    spec = importlib.util.spec_from_file_location("check_order", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_the_static_checker_catches_a_global_no_cell_binds():
    """`step_done` read a `facts` that never existed and cost a submission to find; ordering alone missed it."""
    checker = _checker()
    cells = [{"cell_type": "code", "source": "import json\nSTEP_ORIGIN = {}\n"},
             {"cell_type": "code", "source": "def step_done(name, **metrics):\n"
                                             "    STEP_ORIGIN[name] = facts.get('resumed') and json.dumps(name)\n"}]
    assert checker.unbound_globals(cells) == [("facts", "step_done")]
    fixed = [cells[0], {"cell_type": "code", "source": "def step_done(name, **metrics):\n"
                                                       "    STEP_ORIGIN[name] = metrics.get('resumed') and json.dumps(name)\n"}]
    assert checker.unbound_globals(fixed) == []


def test_the_static_checker_accepts_an_import_as_a_binding():
    """Imported names bind as surely as assignments; symtable reports the two separately."""
    checker = _checker()
    cells = [{"cell_type": "code", "source": "import numpy as np\nfrom pathlib import Path\n"},
             {"cell_type": "code", "source": "def f(x):\n    return np.asarray(x), Path('.')\n"}]
    assert checker.unbound_globals(cells) == []


def test_the_notebook_binds_every_global_its_helpers_read():
    checker = _checker()
    import json as _json

    cells = _json.loads(nbsource.NB_PATH.read_text())["cells"]
    free = checker.unbound_globals(cells)
    assert not free, "helpers reading a global nothing binds:\n  " + "\n  ".join(f"{name} in {where}" for name, where in free)


def test_the_static_checker_catches_a_local_read_above_the_line_that_binds_it():
    """The optical-constants parser labelled each frame with a material it unpacked four lines further down.

    Neither of the other two passes can see it: the name is not a global and it is not missing from the notebook,
    it is a local of that function read before the body assigns it. The first call raised UnboundLocalError, in a
    cell eight minutes into a run.
    """
    checker = _checker()
    broken = [{"cell_type": "code", "source": 'def parse(path):\n'
                                             '    frames = []\n'
                                             '    for block in path:\n'
                                             '        frames.append(f"{material}")\n'
                                             '    material, source = path.stem.split("_", 1)\n'
                                             '    return frames, material, source\n'}]
    assert checker.local_use_before_assignment(broken) == [("cell 0", "parse", "material", 4, 5)]
    fixed = [{"cell_type": "code", "source": 'def parse(path):\n'
                                            '    material, source = path.stem.split("_", 1)\n'
                                            '    frames = []\n'
                                            '    for block in path:\n'
                                            '        frames.append(f"{material}")\n'
                                            '    return frames, material, source\n'}]
    assert checker.local_use_before_assignment(fixed) == []


def test_the_local_pass_does_not_flag_a_nested_definition_closing_over_a_later_local():
    """A nested body runs when it is called, so reading a local bound further down is correct and common.

    A comprehension is the opposite case: it runs where it is written, so a read inside one is a read at that
    line and stays in scope for the pass. Both have to be right or the pass is either blind or unusable.
    """
    checker = _checker()
    closure = [{"cell_type": "code", "source": 'def outer():\n'
                                              '    def inner():\n'
                                              '        return later\n'
                                              '    later = 5\n'
                                              '    return inner()\n'}]
    assert checker.local_use_before_assignment(closure) == []
    comprehension = [{"cell_type": "code", "source": 'def f(rows):\n'
                                                    '    out = [scale * row for row in rows]\n'
                                                    '    scale = 2\n'
                                                    '    return out, scale\n'}]
    assert checker.local_use_before_assignment(comprehension) == [("cell 0", "f", "scale", 2, 3)]


def test_the_local_pass_leaves_parameters_globals_and_augmented_counters_alone():
    """A parameter is bound at the def, a declared global is not a local, and `total += 1` before any binding is."""
    checker = _checker()
    fine = [{"cell_type": "code", "source": 'TOTAL = 0\n'
                                           'def f(rows, scale=2):\n'
                                           '    global TOTAL\n'
                                           '    for row in rows:\n'
                                           '        TOTAL = TOTAL + row * scale\n'
                                           '    return TOTAL\n'}]
    assert checker.local_use_before_assignment(fine) == []
    counter = [{"cell_type": "code", "source": 'def f(rows):\n'
                                              '    for row in rows:\n'
                                              '        total += row\n'
                                              '    total = 0\n'
                                              '    return total\n'}]
    assert checker.local_use_before_assignment(counter) == [("cell 0", "f", "total", 3, 4)]
    initialised = [{"cell_type": "code", "source": 'def f(rows):\n'
                                                  '    total = 0\n'
                                                  '    for row in rows:\n'
                                                  '        total += row\n'
                                                  '    return total\n'}]
    assert checker.local_use_before_assignment(initialised) == [], \
        "a counter initialised above its loop is the correct shape and must not be flagged"
    never = [{"cell_type": "code", "source": 'def f(rows):\n'
                                            '    for row in rows:\n'
                                            '        total += row\n'
                                            '    return total\n'}]
    assert checker.local_use_before_assignment(never) == [("cell 0", "f", "total", 3, 3)], \
        "a counter with no plain initialiser at all never has a line that makes it safe to read"


def test_the_notebook_and_every_generated_script_bind_their_locals_before_reading_them():
    """The generated scripts run in a container minutes in, which is the most expensive place to find this."""
    checker = _checker()
    import json as _json

    cells = _json.loads(nbsource.NB_PATH.read_text())["cells"]
    assert [label for label, _ in checker.embedded_sources(cells)], "the generated scripts are checked, not skipped"
    late = checker.local_use_before_assignment(cells)
    assert not late, "locals read before assignment:\n  " + "\n  ".join(
        f"{where} {function}: {name} read at {load} bound at {store}" for where, function, name, load, store in late)
