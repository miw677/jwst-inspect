"""The shape gate: every week script is scored against the MORTAL rules, and the checker itself is tested."""

from __future__ import annotations

from pathlib import Path

import pytest
from nbshape import inspect, split_cells

TEAM_ROOT = Path(__file__).resolve().parent.parent
WEEK_SCRIPTS = sorted(TEAM_ROOT.glob("archive/m2_weeks_01_06/notebooks/week_*.py")) + sorted(TEAM_ROOT.glob("notebooks/experiments/*/*.py"))

# Budgets are reported rather than enforced, because MOD-006 forbids meeting a line budget by hiding analysis.
SOFT_LINE_BUDGET = 1200
SOFT_CELL_BUDGET = 50


def write(tmp_path: Path, body: str) -> Path:
    path = tmp_path / "probe.py"
    path.write_text(body, encoding="utf-8")
    return path


GOOD = '''# %% [markdown]
# # 1. Title
# Narrative for the stage.

# %%
# resolve the parameters this stage runs under
import dtlib
stage = dtlib.report.start("DEMO", inputs=3)
stage.step(item=1, of=3)
stage.done("MEASURED", rows=3)
'''


class TestCellSplitting:
    def test_markers_are_recognised_only_at_column_zero(self, tmp_path: Path) -> None:
        path = write(tmp_path, "# %% [markdown]\n# # T\n\n# %%\nprint(1)\n    # %%\nprint(2)\n")
        cells = split_cells(path)
        assert [c.kind for c in cells] == ["markdown", "code"]

    def test_a_prose_line_beginning_with_the_marker_text_does_not_split(self, tmp_path: Path) -> None:
        path = write(tmp_path, "# %% [markdown]\n# # T\n\n# %%\nprint(1)\n# %%step_checkpoint is prose, not a marker\nprint(2)\n")
        assert len([c for c in split_cells(path) if c.kind == "code"]) == 1


class TestCheckerCatchesDefects:
    def test_a_clean_script_has_no_findings(self, tmp_path: Path) -> None:
        assert inspect(write(tmp_path, GOOD)).findings == []

    def test_a_silent_cell_is_caught(self, tmp_path: Path) -> None:
        path = write(tmp_path, "# %% [markdown]\n# # T\n\n# %%\nvalue = 1 + 1\n")
        assert any(f.rule == "OUT-011" for f in inspect(path).findings)

    def test_a_missing_title_cell_is_caught(self, tmp_path: Path) -> None:
        path = write(tmp_path, "import os\nprint(os.name)\n\n# %%\nprint(1)\n")
        assert any(f.rule == "NB-007" for f in inspect(path).findings)

    def test_a_long_comment_block_is_caught(self, tmp_path: Path) -> None:
        body = "# %% [markdown]\n# # T\n\n# %%\n" + "".join(f"# narration line {n}\n" for n in range(5)) + "print(1)\n"
        assert any(f.rule == "COM-012" for f in inspect(write(tmp_path, body)).findings)

    @pytest.mark.parametrize(
        ("snippet", "rule"),
        [
            ("exec(source)", "NB-006"),
            ("eval(expression)", "NB-006"),
            ("subprocess.run(['python', '-c', code])", "PROC-003"),
            ("subprocess.run(cmd, shell=True)", "PROC-006"),
            ("sys.path.insert(0, 'x')", "PY-004"),
            ("subprocess.run(['sbatch', 'job.sbatch'])", "D-026"),
            ("subprocess.run(['salloc', '-n1'])", "D-026"),
            ("cmd = 'srun --gres=shard:4 true'", "D-026"),
            ("elapsed = time.time() - started", "TIME-001"),
            ("warnings.filterwarnings('ignore')", "ENV-004"),
        ],
    )
    def test_forbidden_constructs_are_caught(self, tmp_path: Path, snippet: str, rule: str) -> None:
        body = f'# %% [markdown]\n# # T\n\n# %%\n# probe\nprint("before")\n{snippet}\nprint("after")\n'
        assert rule in {f.rule for f in inspect(write(tmp_path, body)).findings}

    def test_an_embedded_program_string_is_caught(self, tmp_path: Path) -> None:
        program = "\n".join(f"line_{n} = {n}" for n in range(30))
        body = f'# %% [markdown]\n# # T\n\n# %%\n# probe\nSCRIPT = """\n{program}\n"""\nprint(len(SCRIPT))\n'
        assert any(f.rule == "PROC-003" for f in inspect(write(tmp_path, body)).findings)

    def test_an_oversized_docstring_on_a_small_function_is_caught(self, tmp_path: Path) -> None:
        doc = "\n".join(f"    narration {n}" for n in range(7))
        body = f'# %% [markdown]\n# # T\n\n# %%\n# probe\ndef small(x):\n    """Summary.\n\n{doc}\n    """\n    return x\nprint(small(1))\n'
        assert any(f.rule == "DOC-002" for f in inspect(write(tmp_path, body)).findings)

    def test_a_swallowed_exception_is_caught(self, tmp_path: Path) -> None:
        body = '# %% [markdown]\n# # T\n\n# %%\n# probe\nprint("go")\ntry:\n    risky()\nexcept Exception:\n    pass\nprint("done")\n'
        assert any(f.rule == "ERR-004" for f in inspect(write(tmp_path, body)).findings)

    def test_a_syntax_error_is_reported_rather_than_raised(self, tmp_path: Path) -> None:
        findings = inspect(write(tmp_path, "# %% [markdown]\n# # T\n\n# %%\ndef broken(\n")).findings
        assert any(f.rule == "PY-000" for f in findings)

    def test_a_clean_clone_recipe_naming_the_scheduler_submits_nothing(self, tmp_path: Path) -> None:
        body = ('# %% [markdown]\n# # T\n\n# %%\n# write the reproduction record\nprint("before")\n'
                'publication.write_reproduce(root, entry_point=(f"git-temu clone && cd x && "\n'
                '                                               f"sbatch --comment=plan sbatch/run.sbatch"), run_record=record)\nprint("after")\n')
        assert "D-026" not in {f.rule for f in inspect(write(tmp_path, body)).findings}

    def test_a_submission_beside_a_recipe_is_still_caught(self, tmp_path: Path) -> None:
        body = ('# %% [markdown]\n# # T\n\n# %%\n# write the record, then submit\nprint("before")\n'
                'publication.write_reproduce(root, entry_point="sbatch run.sbatch")\n'
                'subprocess.run(["sbatch", "run.sbatch"])\nprint("after")\n')
        assert {f.where for f in inspect(write(tmp_path, body)).findings if f.rule == "D-026"} == {"line 8"}

    def test_a_loop_that_only_registers_artifacts_is_bookkeeping(self, tmp_path: Path) -> None:
        lines = "".join(f"value_{n} = {n}\n" for n in range(10))
        body = f'# %% [markdown]\n# # T\n\n# %%\n# register the outputs\nprint("before")\n{lines}for path in paths:\n    RUN.register(path, role="usd")\nprint("after")\n'
        assert "OUT-020" not in {f.rule for f in inspect(write(tmp_path, body)).findings}

    def test_a_working_loop_that_also_registers_still_needs_progress(self, tmp_path: Path) -> None:
        lines = "".join(f"value_{n} = {n}\n" for n in range(10))
        body = f'# %% [markdown]\n# # T\n\n# %%\n# render and register\nprint("before")\n{lines}for path in paths:\n    render(path)\n    RUN.register(path, role="usd")\nprint("after")\n'
        assert "OUT-020" in {f.rule for f in inspect(write(tmp_path, body)).findings}


@pytest.mark.skipif(not WEEK_SCRIPTS, reason="no week scripts authored yet")
class TestWeekScripts:
    @pytest.mark.parametrize("script", WEEK_SCRIPTS, ids=lambda p: p.stem)
    def test_the_week_script_passes_the_shape_gate(self, script: Path) -> None:
        shape = inspect(script)
        assert shape.findings == [], "\n".join(str(f) for f in shape.findings)

    @pytest.mark.parametrize("script", WEEK_SCRIPTS, ids=lambda p: p.stem)
    def test_the_week_script_reports_its_budget(self, script: Path) -> None:
        counts = inspect(script).counts()
        print(f"[BUDGET] script={script.name} " + " ".join(f"{k}={v}" for k, v in counts.items()))
        assert counts["code_cells"] > 0
        assert counts["markdown_cells"] >= counts["code_cells"], "every code cell is preceded by narrative"
        if counts["source_lines"] > SOFT_LINE_BUDGET or counts["code_cells"] > SOFT_CELL_BUDGET:
            print(f"[BUDGET note] script={script.name} exceeds the soft budget, which is reported and not failed")
