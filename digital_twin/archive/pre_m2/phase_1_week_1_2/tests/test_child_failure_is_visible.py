"""A container child that crashed is reported as having crashed.

The blocked benchmark's child raised `NameError` at module scope, Kit shut the application down, and the process
exited zero. The launch summary read `15 error and 0 fatal record(s) and 0 traceback(s)`; a minute later the step
failed on three requested blocks having produced no records, which says a child produced nothing and not why.
Two things had to be true at once for that: the sweep script called a helper thirteen lines above its `def`, and
the scanner that counts tracebacks could not see one that Kit had wrapped in its own log record.

The lines below are the ones that run actually emitted.
"""
from __future__ import annotations

import ast
import json
import sys

import nbsource

sys.path.insert(0, str(nbsource.P1_ROOT / "assets/rework"))
from check_order import module_use_before_definition

# Verbatim from runs/20260810T172037Z_full_scientific, the launch that exited zero having rendered nothing.
KIT_WRAPPED_TRACEBACK = [
    "2026-08-10T18:38:07Z [24,863ms] [Error] [omni.kit.app._impl] [py stderr]: Traceback (most recent call last):",
    '2026-08-10T18:38:07Z [24,863ms] [Error] [omni.kit.app._impl] [py stderr]:   File "/data/.../sweep.py", line 226, in <module>',
    '2026-08-10T18:38:07Z [24,863ms] [Error] [omni.kit.app._impl] [py stderr]:     apply_denoiser(int(spec["denoiser"]))',
    "2026-08-10T18:38:07Z [24,863ms] [Error] [omni.kit.app._impl] [py stderr]:     ^^^^^^^^^^^^^^",
    "2026-08-10T18:38:07Z [24,863ms] [Error] [omni.kit.app._impl] [py stderr]: NameError: name 'apply_denoiser' is not defined",
]


def scanner():
    """The notebook's own line scanner and the empty ledger it fills."""
    environment = {"json": __import__("json"), "re": __import__("re")}
    exec(compile(nbsource.function_source("kit_scan_line")[1], "<kit_scan_line>", "exec"), environment)
    exec("KIT_REPORT_PREFIX = 'kit_app_report: '\n"
         "KIT_ERROR_SAMPLES = 4\n"
         "_KIT_RECORD_RE = __import__('re').compile(r'\\[(Error|Fatal|Warning)\\]\\s+\\[([^\\]]+)\\]')", environment)
    ledger = {"error_records": 0, "fatal_records": 0, "warning_records": 0, "tracebacks": 0,
              "sources": {}, "samples": [], "reports": [], "unparsed_reports": 0}
    return environment["kit_scan_line"], ledger


def test_a_traceback_kit_wrapped_in_its_own_records_is_counted():
    scan, ledger = scanner()
    for line in KIT_WRAPPED_TRACEBACK:
        scan(ledger, line)
    assert ledger["tracebacks"] == 1, (
        "the crash that produced these five lines was summarised as zero tracebacks, so the ceiling of zero "
        "tracebacks passed a launch that had died before rendering anything")


def test_a_traceback_printed_straight_to_the_pipe_is_still_counted():
    scan, ledger = scanner()
    scan(ledger, "Traceback (most recent call last):")
    scan(ledger, '  File "probe.py", line 1, in <module>')
    assert ledger["tracebacks"] == 1, "the unwrapped form regressed while the wrapped one was being fixed"


def test_the_ceiling_that_would_have_failed_this_launch_is_still_zero():
    assert int(nbsource.knob_default("KIT_TRACEBACKS_MAX")) == 0, \
        "a nonzero ceiling would let a crashed child pass, which is what the miscount did by accident"


def test_no_embedded_script_calls_a_helper_above_its_definition():
    findings = module_use_before_definition(json.loads(nbsource.NB_PATH.read_text())["cells"])
    assert not findings, (
        "an embedded script reads a name at module scope above the line that binds it, which is a NameError "
        f"the moment the container runs it: {findings}")


def test_the_declared_denoiser_is_applied_after_every_sample_count():
    """`apply_spp` rewrites the pathtracing branch, so a denoiser set before it is the build default by frame time."""
    source = nbsource.embedded_script("SWEEP_SCRIPT")[1]
    lines = source.split("\n")
    applies = [n for n, line in enumerate(lines) if line.strip().startswith("apply_spp(")]
    assert applies, "the sweep no longer sets a sample count"
    for line_number in applies:
        following = "\n".join(lines[line_number + 1:line_number + 4])
        assert "apply_denoiser(" in following, (
            f"apply_spp on line {line_number + 1} is not followed by the declared denoiser condition, so those "
            "frames are rendered under whatever the path-traced recipe restored")


def test_no_call_to_the_denoiser_helper_precedes_the_helper():
    tree = ast.parse(nbsource.embedded_script("SWEEP_SCRIPT")[1])
    defined = next(node.lineno for node in ast.walk(tree)
                   if isinstance(node, ast.FunctionDef) and node.name == "apply_denoiser")
    early = [node.lineno for node in ast.walk(tree)
             if isinstance(node, ast.Call) and getattr(node.func, "id", None) == "apply_denoiser"
             and node.lineno < defined]
    assert not early, (
        f"apply_denoiser is defined on line {defined} and called on line(s) {early}; the container reaches the "
        "call first and raises NameError before it has rendered anything")
