#!/usr/bin/env python3
"""Exact-match notebook edit primitives shared by every release-grade rework module."""
import ast
import datetime as dt
import shutil
from pathlib import Path

import nbformat

P1 = Path("/data/groups/digital_twin/phase_1_week_1_2")
NB_PATH = P1 / "phase1_weeks1_2.ipynb"


class Notebook:
    """Loads the pipeline notebook once and applies exact-match edits that must all hit."""

    def __init__(self, path=NB_PATH, backup_tag="rework"):
        self.path = Path(path)
        self.nb = nbformat.read(self.path, as_version=4)
        self.backup = P1 / "backup" / f"{self.path.stem}.pre_{backup_tag}_{dt.datetime.now(dt.timezone.utc):%Y%m%dT%H%M%SZ}.ipynb"
        self.backup.parent.mkdir(exist_ok=True)
        shutil.copy2(self.path, self.backup)
        self.edits = 0

    # ---------------------------------------------------------------- locating
    def find(self, marker):
        hits = [i for i, c in enumerate(self.nb.cells) if marker in c.source]
        assert len(hits) == 1, f"marker matches {len(hits)} cells, need exactly 1: {marker[:110]!r}"
        return hits[0]

    def find_all(self, marker):
        return [i for i, c in enumerate(self.nb.cells) if marker in c.source]

    # ---------------------------------------------------------------- mutating
    def edit(self, marker, old, new, count=1):
        i = self.find(marker)
        found = self.nb.cells[i].source.count(old)
        assert found == count, f"cell {i}: expected {count} occurrence(s) of {old[:110]!r}, found {found}"
        self.nb.cells[i].source = self.nb.cells[i].source.replace(old, new)
        self.edits += 1
        return i

    def sub(self, old, new, count=1, cell=None):
        """Replace `old` with `new` in the single cell that contains it; the text is its own marker.

        Pass `cell` to name that cell by a different marker instead, for text that legitimately appears in
        more than one cell and must be changed in exactly one of them."""
        i = self.find(cell) if cell is not None else self.find(old)
        found = self.nb.cells[i].source.count(old)
        assert found == count, f"cell {i}: expected {count} occurrence(s) of {old[:110]!r}, found {found}"
        self.nb.cells[i].source = self.nb.cells[i].source.replace(old, new)
        self.edits += 1
        return i

    def edit_at(self, index, old, new, count=1):
        found = self.nb.cells[index].source.count(old)
        assert found == count, f"cell {index}: expected {count} occurrence(s) of {old[:110]!r}, found {found}"
        self.nb.cells[index].source = self.nb.cells[index].source.replace(old, new)
        self.edits += 1
        return index

    def replace_cell(self, marker, new_source, cell_type=None):
        i = self.find(marker)
        if cell_type:
            assert self.nb.cells[i].cell_type == cell_type, f"cell {i} is {self.nb.cells[i].cell_type}, expected {cell_type}"
        self.nb.cells[i].source = new_source
        self._clear(i)
        self.edits += 1
        return i

    def insert_after(self, marker, cells):
        """Insert (cell_type, source) pairs directly after the cell holding the marker."""
        i = self.find(marker)
        for offset, (kind, source) in enumerate(cells, start=1):
            new = nbformat.v4.new_markdown_cell(source) if kind == "markdown" else nbformat.v4.new_code_cell(source)
            self.nb.cells.insert(i + offset, new)
        self.edits += 1
        return i + len(cells)

    def insert_before(self, marker, cells):
        i = self.find(marker)
        for offset, (kind, source) in enumerate(cells):
            new = nbformat.v4.new_markdown_cell(source) if kind == "markdown" else nbformat.v4.new_code_cell(source)
            self.nb.cells.insert(i + offset, new)
        self.edits += 1
        return i

    def _clear(self, i):
        cell = self.nb.cells[i]
        if cell.cell_type == "code":
            cell["outputs"] = []
            cell["execution_count"] = None

    # ---------------------------------------------------------------- checking
    def validate(self):
        """Parse-check every code cell and every embedded generated script, then validate the notebook."""
        for i, cell in enumerate(self.nb.cells):
            if cell.cell_type != "code":
                continue
            body = cell.source
            if body.lstrip().startswith("%%"):
                body = body.split("\n", 1)[1] if "\n" in body else ""
            try:
                ast.parse(body)
            except SyntaxError as exc:
                raise AssertionError(f"cell {i} does not parse: {exc}") from exc
        nbformat.validate(self.nb)

    def save(self):
        self.validate()
        nbformat.write(self.nb, self.path)
        code = sum(1 for c in self.nb.cells if c.cell_type == "code")
        print(f"notebook written: {len(self.nb.cells)} cells ({code} code, {len(self.nb.cells) - code} markdown), {self.edits} edit operations")
        print(f"backup: {self.backup.name}")


def check_embedded_scripts(nb, names):
    """Compile-check the value of each named embedded script string so a generated file cannot ship broken."""
    wanted = set(names)
    namespace = {}
    for cell in nb.cells:
        if cell.cell_type != "code":
            continue
        body = cell.source
        if body.lstrip().startswith("%%"):
            body = body.split("\n", 1)[1] if "\n" in body else ""
        for node in ast.walk(ast.parse(body)):
            if not isinstance(node, ast.Assign) or not isinstance(node.value, ast.Constant):
                continue
            if not isinstance(node.value.value, str):
                continue
            for target in node.targets:
                if getattr(target, "id", None) in wanted:
                    namespace[target.id] = node.value.value
    for name in names:
        assert name in namespace, f"embedded script {name} not found as a literal assignment"
        try:
            compile(namespace[name], f"<{name}>", "exec")
        except SyntaxError as exc:
            raise AssertionError(f"embedded script {name} does not compile: {exc}") from exc
    print(f"embedded scripts compile-checked at value level: {', '.join(sorted(namespace))}")
