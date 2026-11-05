"""Parse a jupytext percent script into cells and score it against the MORTAL shape rules.

Used by test_notebook_shape.py and runnable directly for a report on any week script.
"""

from __future__ import annotations

import argparse
import ast
import re
import sys
from dataclasses import dataclass, field
from pathlib import Path

CODE_MARKER = "# %%"
MARKDOWN_MARKER = "# %% [markdown]"

# Constructs that are defects rather than style, each with the rule that forbids it.
FORBIDDEN_PATTERNS: tuple[tuple[str, str, str], ...] = (
    (r"\bexec\s*\(", "NB-006", "generated Python executed in a notebook stage"),
    (r"\beval\s*\(", "NB-006", "generated Python evaluated in a notebook stage"),
    (r"\brunpy\b", "NB-006", "module executed through runpy"),
    (r"python[0-9.]*\s+-c\b", "PROC-003", "inline Python passed to a child interpreter"),
    (r"[\"']python[0-9.]*[\"']\s*,\s*[\"']-c[\"']", "PROC-003", "inline Python passed to a child interpreter as an argument list"),
    (r"shell\s*=\s*True", "PROC-006", "constructed command run through a shell"),
    (r"sys\.path\.insert", "PY-004", "sys.path mutated instead of installing the package"),
    (r"\bsbatch\b", "D-026", "a job submitted from the notebook"),
    (r"\bsalloc\b", "D-026", "an allocation requested from the notebook"),
    (r"srun[^\n]*--gres", "D-026", "an srun requesting new resources"),
    (r"srun[^\n]*--qos", "D-026", "an srun requesting a QoS"),
    (r"time\.time\(\)\s*-", "TIME-001", "a duration measured on the wall clock"),
    (r"warnings\.filterwarnings\(\s*[\"']ignore[\"']\s*\)", "ENV-004", "warnings suppressed at category scope"),
    (r"except\s+Exception\s*:\s*(#[^\n]*)?\n\s*(pass|continue)\b", "ERR-004", "an exception swallowed to continue"),
)

FIGURE_CALLS = ("publish(", "plt.show(", "imshow(", ".plot(", ".bar(", ".hist(", ".scatter(")
# The reporters print, so a cell that closes a stage through them is not a silent cell.
OUTPUT_CALLS = ("print(", "display(", "publish(", ".done(", ".step(", ".note(", "report.start(", "report.defined(", "report.blocked(")
# Method-call forms rather than bare words, so a string join or a module named convert is not a false positive.
TRANSFORM_HINTS = (".groupby(", ".merge(", ".pivot", ".dropna(", ".value_counts(", ".agg(", ".resample(", "train_test_split(", "convert_one(", "np.trapezoid(")


# Matplotlib handles are conventionally named ax, axis, axes, ax3d, ax2 and so on, plus fig and plt.
PLOT_OWNERS = frozenset({"fig", "plt"})


def _is_plot_owner(name: str) -> bool:
    return name in PLOT_OWNERS or name.startswith(("ax", "fig"))


def _draws_a_figure(loop: ast.For | ast.While) -> bool:
    """True when the loop body draws into a figure, which is construction rather than a phase of data work."""
    for statement in loop.body:
        for node in ast.walk(statement):
            if not isinstance(node, ast.Attribute):
                continue
            owner = node.value
            if isinstance(owner, ast.Subscript):
                owner = owner.value
            if isinstance(owner, ast.Name) and _is_plot_owner(owner.id):
                return True
    return False


def _registers_artifacts(loop: ast.For | ast.While) -> bool:
    """True when the loop body only registers already written artifacts with the run, which is bookkeeping rather than work."""
    return bool(loop.body) and all(
        isinstance(statement, ast.Expr) and isinstance(statement.value, ast.Call)
        and isinstance(statement.value.func, ast.Attribute) and statement.value.func.attr == "register"
        for statement in loop.body
    )


def _recipe_spans(tree: ast.AST) -> list[tuple[int, int]]:
    """Line spans of the clean-clone recipe strings passed as entry_point, which a member runs by hand and the notebook never submits."""
    spans = []
    for node in ast.walk(tree):
        if isinstance(node, ast.keyword) and node.arg == "entry_point" and isinstance(node.value, ast.Constant | ast.JoinedStr):
            spans.append((node.value.lineno, node.value.end_lineno or node.value.lineno))
    return spans


def _guards_a_precondition(loop: ast.For | ast.While) -> bool:
    """True when the loop body only raises on a failed condition, which is validation rather than work."""
    for statement in loop.body:
        if not isinstance(statement, ast.If):
            return False
        if not all(isinstance(inner, ast.Raise) for inner in statement.body):
            return False
    return bool(loop.body)


@dataclass
class Cell:
    """One notebook cell recovered from the percent script."""

    kind: str
    index: int
    start_line: int
    source: str

    @property
    def lines(self) -> list[str]:
        return self.source.splitlines()

    @property
    def code_lines(self) -> int:
        return sum(1 for line in self.lines if line.strip() and not line.strip().startswith("#"))

    @property
    def comment_lines(self) -> int:
        return sum(1 for line in self.lines if line.strip().startswith("#"))

    @property
    def has_output(self) -> bool:
        return any(call in self.source for call in OUTPUT_CALLS)

    @property
    def has_figure(self) -> bool:
        return any(call in self.source for call in FIGURE_CALLS)

    @property
    def report_lines(self) -> int:
        return len(re.findall(r"report\.(start|defined|blocked)\(|\.step\(|\.done\(|\.note\(|print\(|display\(", self.source))

    @property
    def defines_only(self) -> bool:
        """True when the cell reports through the definition reporter, whose single line is the correct report."""
        return "report.defined(" in self.source and "report.start(" not in self.source

    @property
    def has_loop(self) -> bool:
        """True when the cell has a real work loop, judged from the syntax tree rather than from indentation.

        A comprehension is not a work loop and a loop whose body only draws into axes is figure construction.
        """
        try:
            tree = ast.parse(self.source)
        except SyntaxError:
            return False
        for node in ast.walk(tree):
            if not isinstance(node, ast.For | ast.While):
                continue
            if _draws_a_figure(node) or _guards_a_precondition(node) or _registers_artifacts(node):
                continue
            return True
        return False

    @property
    def has_progress(self) -> bool:
        return ".step(" in self.source or "track(" in self.source or "tqdm" in self.source

    @property
    def max_comment_block(self) -> int:
        longest = 0
        current = 0
        for line in self.lines:
            if line.strip().startswith("#"):
                current += 1
                longest = max(longest, current)
            else:
                current = 0
        return longest


@dataclass
class Finding:
    """One shape violation with the rule it breaks."""

    rule: str
    where: str
    detail: str

    def __str__(self) -> str:
        return f"[{self.rule}] {self.where}: {self.detail}"


@dataclass
class Shape:
    """The measured shape of one week script."""

    path: Path
    cells: list[Cell] = field(default_factory=list)
    findings: list[Finding] = field(default_factory=list)

    @property
    def code_cells(self) -> list[Cell]:
        return [c for c in self.cells if c.kind == "code"]

    @property
    def markdown_cells(self) -> list[Cell]:
        return [c for c in self.cells if c.kind == "markdown"]

    @property
    def total_code_lines(self) -> int:
        return sum(c.code_lines for c in self.code_cells)

    @property
    def total_comment_lines(self) -> int:
        return sum(c.comment_lines for c in self.code_cells)

    def counts(self) -> dict[str, int]:
        return {
            "source_lines": len(self.path.read_text(encoding="utf-8").splitlines()),
            "code_cells": len(self.code_cells),
            "markdown_cells": len(self.markdown_cells),
            "code_lines": self.total_code_lines,
            "comment_lines": self.total_comment_lines,
            "findings": len(self.findings),
        }


def split_cells(path: Path) -> list[Cell]:
    """Recover the cell structure from a percent script, keying only on markers at column zero."""
    lines = path.read_text(encoding="utf-8").splitlines()
    cells: list[Cell] = []
    kind: str | None = None
    buffer: list[str] = []
    start = 0

    def flush() -> None:
        if kind is not None:
            cells.append(Cell(kind=kind, index=len(cells), start_line=start, source="\n".join(buffer)))

    for number, line in enumerate(lines, start=1):
        if line in (MARKDOWN_MARKER, CODE_MARKER):
            flush()
            kind = "markdown" if line == MARKDOWN_MARKER else "code"
            buffer = []
            start = number
            continue
        if kind is not None:
            buffer.append(line)
    flush()
    return cells


def stages(cells: list[Cell]) -> dict[str, list[Cell]]:
    """Group code cells under the nearest preceding heading, because a stage may span a compute cell and a figure cell."""
    grouped: dict[str, list[Cell]] = {}
    current = "(preamble)"
    for cell in cells:
        if cell.kind == "markdown":
            # A markdown cell often carries a section heading and its first subheading; the code that follows
            # belongs to the last heading in the cell, not the first.
            found = re.findall(r"^#\s+#{2,5}\s+(.*)$", cell.source, flags=re.MULTILINE)
            if found:
                current = found[-1].strip()
                grouped.setdefault(current, [])
            continue
        grouped.setdefault(current, []).append(cell)
    return grouped


def inspect(path: Path, *, require_figures: bool = True) -> Shape:
    """Score a percent script against the shape rules and return what was measured."""
    shape = Shape(path=path, cells=split_cells(path))
    text = path.read_text(encoding="utf-8")

    try:
        tree = ast.parse(text)
    except SyntaxError as exc:
        shape.findings.append(Finding("PY-000", f"line {exc.lineno}", f"the script does not parse: {exc.msg}"))
        return shape

    if not shape.cells or shape.cells[0].kind != "markdown":
        shape.findings.append(Finding("NB-007", "file head", "the script must open with a markdown title cell so no preamble becomes a silent code cell"))

    recipes = _recipe_spans(tree)
    for pattern, rule, detail in FORBIDDEN_PATTERNS:
        for match in re.finditer(pattern, text, flags=re.MULTILINE):
            line_number = text[: match.start()].count("\n") + 1
            # the custody gate requires the clean-clone command in REPRODUCE.json; naming the scheduler there submits nothing
            if rule == "D-026" and any(first <= line_number <= last for first, last in recipes):
                continue
            shape.findings.append(Finding(rule, f"line {line_number}", detail))

    for cell in shape.code_cells:
        where = f"code cell {cell.index} at line {cell.start_line}"
        if not cell.has_output:
            shape.findings.append(Finding("OUT-011", where, "produces no output"))
        if cell.max_comment_block > 3:
            shape.findings.append(Finding("COM-012", where, f"a comment block of {cell.max_comment_block} lines"))
        # A definition cell reports what it defined in one line, per OUT-013. A working cell needs its phases.
        if not cell.defines_only and cell.code_lines >= 6 and cell.report_lines < 2:
            shape.findings.append(Finding("OUT-021", where, f"{cell.code_lines} code lines carry only {cell.report_lines} report line(s)"))
        # A cell that iterates has a during phase, and a during phase needs a progress surface.
        if cell.has_loop and not cell.has_progress and not cell.defines_only and cell.code_lines >= 10:
            shape.findings.append(Finding("OUT-020", where, "iterates without a progress line or bar"))
        for node in ast.walk(ast.parse(cell.source) if cell.source.strip() else ast.Module(body=[], type_ignores=[])):
            if isinstance(node, ast.FunctionDef):
                doc = ast.get_docstring(node)
                body = [n for n in node.body if not (isinstance(n, ast.Expr) and isinstance(n.value, ast.Constant))]
                if doc and len(doc.splitlines()) > 5 and len(body) < 20:
                    shape.findings.append(Finding("DOC-002", f"{where} function {node.name}", f"a {len(doc.splitlines())}-line docstring on a {len(body)}-statement function"))

    if require_figures:
        for heading, members in stages(shape.cells).items():
            transforms = any(hint in cell.source for cell in members for hint in TRANSFORM_HINTS)
            # NB-013 wants a plot when the result has shape, distribution or a time course, and a displayed
            # table when it does not. Either is a visual; neither is the finding.
            shown = any(cell.has_figure or "display(" in cell.source for cell in members)
            excused = any("nothing to show" in cell.source for cell in members)
            if transforms and not shown and not excused:
                shape.findings.append(Finding("VIS-027", f"stage {heading!r}", "transforms data and shows neither a figure nor a table, and states no reason"))

    for string in re.finditer(r'"""(.*?)"""', text, flags=re.DOTALL):
        if len(string.group(1).splitlines()) > 25:
            line_number = text[: string.start()].count("\n") + 1
            shape.findings.append(Finding("PROC-003", f"line {line_number}", f"a {len(string.group(1).splitlines())}-line string literal, which is the embedded-program signature"))

    return shape


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("scripts", nargs="+", type=Path)
    args = parser.parse_args(argv)
    worst = 0
    for path in args.scripts:
        shape = inspect(path)
        counts = shape.counts()
        print(f"[SHAPE] script={path.name} " + " ".join(f"{k}={v}" for k, v in counts.items()), flush=True)
        for finding in shape.findings:
            print(f"  {finding}")
        worst = max(worst, 1 if shape.findings else 0)
    return worst


if __name__ == "__main__":
    sys.exit(main())
