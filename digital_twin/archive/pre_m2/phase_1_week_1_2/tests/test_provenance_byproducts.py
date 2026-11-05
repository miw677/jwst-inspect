"""What the provenance bar counts, and what it exempts as a byproduct of reading a deliverable.

Packaging stopped at the last bar of the run on src/__pycache__/kit_app.cpython-312.pyc, written by the
container's interpreter when it imported the module the run does register, and on a diagnostic script an
out-of-band investigation had copied into src/ and left there.
"""
from __future__ import annotations

import fnmatch
import pathlib
import re

import nbsource

P1 = pathlib.Path(__file__).resolve().parents[1]


def globs_from(text):
    return [g.strip() for g in text.split(",") if g.strip()]


def knob_globs():
    _index, cell = nbsource.cell_containing('REGISTRY_VOLATILE_GLOBS = knob(')
    match = re.search(r'REGISTRY_VOLATILE_GLOBS = knob\("REGISTRY_VOLATILE_GLOBS", "([^"]+)"', cell)
    assert match, "the volatile list is no longer a literal in the knob"
    return globs_from(match.group(1))


def packaging_globs():
    _index, cell = nbsource.cell_containing('DT_P1_REGISTRY_VOLATILE_GLOBS')
    match = re.search(r'DT_P1_REGISTRY_VOLATILE_GLOBS\\?", \\?"([^"\\]+)', cell)
    assert match, "the packaging script's fallback list is no longer a literal"
    return globs_from(match.group(1))


def exempt(path, patterns):
    return any(fnmatch.fnmatch(path, pattern) for pattern in patterns)


def test_the_cache_the_container_wrote_is_exempt_in_both_places():
    written_by_the_import = "src/__pycache__/kit_app.cpython-312.pyc"
    for where, patterns in (("the notebook's knob", knob_globs()), ("the packaging script", packaging_globs())):
        assert exempt(written_by_the_import, patterns), \
            f"{where} still counts the bytecode cache of a registered module as a path needing provenance"


def test_the_module_that_cache_came_from_is_not_exempt():
    """The exemption is for the byproduct, not for anything under src/."""
    for patterns in (knob_globs(), packaging_globs()):
        assert not exempt("src/kit_app.py", patterns), "the source the cache derives from must still carry provenance"
        assert not exempt("src/capture_suite.py", patterns), "an emitted script must still carry provenance"
        assert not exempt("outputs/reports/results.json", patterns), "a report must still carry provenance"


def test_the_two_lists_agree():
    assert knob_globs() == packaging_globs(), (
        "the notebook's coverage bar and the packaging script's coverage bar exempt different paths, so a run "
        "can pass one and stop on the other after every measurement is made")


def test_the_diagnostic_puts_back_the_tree_it_borrowed():
    script = (P1 / "assets/render_aov_diag.sh").read_text()
    assert 'cp assets/render_aov_diag.py "$SRC/render_aov_diag.py"' in script, "the copy this cleanup is for is gone"
    trap = [line for line in script.splitlines() if line.startswith("trap ")]
    assert len(trap) == 1, "the diagnostic no longer removes its copy on exit"
    assert 'rm -f "$SRC/render_aov_diag.py"' in trap[0], "the copy is left in a run's src/, where it has no provenance row"
    assert "__pycache__/render_aov_diag" in trap[0], "the bytecode of the copy is left behind"


def test_no_run_tree_carries_that_visitor_now():
    strays = sorted(str(p.relative_to(P1)) for p in P1.glob("runs/*/src/render_aov_diag.py"))
    assert not strays, f"a diagnostic copy is still sitting in a run tree and will stop its packaging: {strays}"
