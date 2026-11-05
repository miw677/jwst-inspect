#!/usr/bin/env python3
"""Apply one batch of exact-match prose edits to the pipeline notebook as a single atomic pass.

Every edit names its cell and must hit exactly once, so a stale expectation stops the batch instead of
silently editing the wrong text. Nothing is written until every edit has landed and every code cell still
parses; assets/rework/prose_only_gate.py then proves the pass changed no executable content.
"""
from __future__ import annotations

import ast
import io
import re
import textwrap
import tokenize
from pathlib import Path

import nbformat

P1 = Path(__file__).resolve().parents[2]
NB_PATH = P1 / "phase1_weeks1_2.ipynb"


def set_docstrings(replacements, path=NB_PATH):
    """Replace whole function docstrings by name, located through the syntax tree rather than by copying them."""
    notebook = nbformat.read(path, as_version=4)
    for index, name, new, *at_line in replacements:
        source = notebook.cells[index].source
        magic, body = ("", source)
        if source.lstrip().startswith("%%"):
            magic, body = source.split("\n", 1)[0] + "\n", source.split("\n", 1)[1]
        found = [node for node in ast.walk(ast.parse(body))
                 if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.name == name
                 and (not at_line or node.lineno == at_line[0])]
        assert len(found) == 1, (f"cell {index}: expected one def {name}"
                                 + (f" at line {at_line[0]}" if at_line else "") + f", found {len(found)}")
        first = found[0].body[0]
        assert isinstance(first, ast.Expr) and isinstance(first.value, ast.Constant) and isinstance(first.value.value, str), \
            f"cell {index}: {name} has no docstring to replace"
        old = ast.get_source_segment(body, first.value)
        assert body.count(old) == 1, f"cell {index}: the docstring of {name} is not unique in the cell"
        notebook.cells[index].source = magic + body.replace(old, f'"""{new}"""')
    for cell in notebook.cells:
        if cell.cell_type != "code":
            continue
        body = cell.source.split("\n", 1)[1] if cell.source.lstrip().startswith("%%") else cell.source
        if body.strip():
            ast.parse(body)
    nbformat.validate(notebook)
    nbformat.write(notebook, path)
    print(f"{len(replacements)} docstring(s) rewritten in {path.name}")


def reflow_markdown(cells, path=NB_PATH, dry=False):
    """Join every hard-wrapped markdown paragraph and bullet onto one line, so text reflows with the viewer."""
    notebook = nbformat.read(path, as_version=4)
    changed = []
    starts = ("-", "*", "+", ">", "|", "#", "<")
    for index in cells:
        cell = notebook.cells[index]
        if cell.cell_type != "markdown":
            continue
        out, buffer, fenced = [], [], False
        for line in cell.source.split("\n"):
            stripped = line.strip()
            if stripped.startswith("```"):
                if buffer:
                    out.append(" ".join(buffer))
                    buffer = []
                fenced = not fenced
                out.append(line)
                continue
            if fenced:
                out.append(line)
                continue
            new_block = (not stripped or stripped.startswith(starts)
                         or re.match(r"\d+\.\s", stripped) or re.match(r"!\[", stripped))
            if new_block:
                if buffer:
                    out.append(" ".join(buffer))
                    buffer = []
                if not stripped:
                    out.append("")
                else:
                    # A list item keeps its own indentation, which is what carries the nesting of a contents list.
                    indent = line[:len(line) - len(line.lstrip())]
                    buffer = [indent + stripped] if stripped.startswith(("-", "*", "+", ">")) else None
                    if buffer is None:
                        out.append(line)
                        buffer = []
                continue
            buffer.append(stripped)
        if buffer:
            out.append(" ".join(buffer))
        source = "\n".join(out)
        if source != cell.source:
            changed.append(index)
        if not dry:
            notebook.cells[index].source = source
    print(f"{len(changed)} markdown cell(s) reflowed: {changed}" + (" (dry run)" if dry else ""))
    if not dry:
        nbformat.validate(notebook)
        nbformat.write(notebook, path)


def trim_comments(cells, width=118, max_lines=3, path=NB_PATH, dry=False, skip_cells=()):
    """Cut every over-long comment paragraph to the leading sentences that fit in max_lines, reporting the tail."""
    notebook = nbformat.read(path, as_version=4)
    kept, dropped, byhand = 0, [], []
    for index in cells:
        cell = notebook.cells[index]
        if cell.cell_type != "code" or index in skip_cells:
            continue
        magic, body = ("", cell.source)
        if cell.source.lstrip().startswith("%%"):
            magic, body = cell.source.split("\n", 1)[0] + "\n", cell.source.split("\n", 1)[1]
        lines = body.split("\n")
        # Real comment tokens only: a `#` line inside an embedded script literal is that script's text, not a comment.
        real = set()
        try:
            for token in tokenize.generate_tokens(io.StringIO(body).readline):
                if token.type == tokenize.COMMENT and token.line.lstrip().startswith("#"):
                    real.add(token.start[0])
        except (tokenize.TokenError, IndentationError, SyntaxError):
            pass
        out, position = [], 0
        while position < len(lines):
            line = lines[position]
            standalone = (position + 1) in real and line.strip() != "#"
            if not standalone:
                out.append(line)
                position += 1
                continue
            indent = line[:len(line) - len(line.lstrip())]
            paragraph = []
            while (position < len(lines) and (position + 1) in real
                   and lines[position][:len(lines[position]) - len(lines[position].lstrip())] == indent
                   and lines[position].strip() != "#"):
                paragraph.append(lines[position].lstrip()[1:].strip())
                position += 1
            text = " ".join(part for part in paragraph if part)
            budget = max_lines * (width - len(indent) - 2)
            if len(paragraph) <= max_lines and all(len(indent) + 2 + len(part) <= width for part in paragraph):
                out += [indent + "# " + part if part else indent + "#" for part in paragraph]
                continue
            sentences = re.split(r"(?<=[.:]) +(?=[A-Z`(])", text)
            # Keep the leading sentences that fit, dropping one at a time until the wrapped form is short enough.
            head = [sentence for sentence in sentences
                    if sum(len(part) + 1 for part in sentences[:sentences.index(sentence)]) < budget]
            head = head or sentences[:1]
            wrapped = textwrap.wrap(" ".join(head), width=width - len(indent) - 2) or [""]
            while len(wrapped) > max_lines and len(head) > 1:
                head = head[:-1]
                wrapped = textwrap.wrap(" ".join(head), width=width - len(indent) - 2)
            tail = " ".join(sentences[len(head):])
            if len(wrapped) > max_lines:
                # One sentence too long to wrap into the limit: leave it alone and report it for a hand rewrite.
                byhand.append((index, wrapped[0][:90]))
                out += [indent + "# " + part if part else indent + "#" for part in paragraph]
                continue
            out += [indent + "# " + part for part in wrapped]
            kept += 1
            if tail:
                dropped.append((index, tail))
        body = "\n".join(out)
        ast.parse(body)
        notebook.cells[index].source = magic + body
    print(f"{kept} comment paragraph(s) trimmed" + (" (dry run, nothing written)" if dry else ""))
    for index, tail in dropped:
        print(f"  cell {index} dropped: {tail}")
    for index, opening in byhand:
        print(f"  cell {index} needs a hand rewrite, one sentence too long: {opening}")
    if not dry:
        nbformat.validate(notebook)
        nbformat.write(notebook, path)


def first_sentences(cells, limit=120, path=NB_PATH, skip=()):
    """Cut every over-long docstring in these cells down to its own first sentence, reporting what will not fit."""
    notebook = nbformat.read(path, as_version=4)
    done, refused = [], []
    for index in cells:
        cell = notebook.cells[index]
        if cell.cell_type != "code":
            continue
        magic, body = ("", cell.source)
        if cell.source.lstrip().startswith("%%"):
            magic, body = cell.source.split("\n", 1)[0] + "\n", cell.source.split("\n", 1)[1]
        # Bottom up, so replacing one docstring cannot move the ones still to be found.
        functions = sorted((node for node in ast.walk(ast.parse(body))
                            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))),
                           key=lambda node: node.lineno, reverse=True)
        for node in functions:
            if node.name in skip:
                continue
            text = ast.get_docstring(node, clean=False)
            if text is None:
                continue
            stripped = text.strip()
            if "\n" not in stripped and len(stripped) <= limit:
                continue
            head = stripped.split("\n", 1)[0].strip()
            sentence = head.split(". ")[0].rstrip(".") + "."
            if len(sentence) > limit:
                refused.append((index, node.name, len(sentence), sentence))
                continue
            old = ast.get_source_segment(body, node.body[0].value)
            assert body.count(old) == 1, f"cell {index}: the docstring of {node.name} is not unique"
            body = body.replace(old, f'"""{sentence}"""')
            done.append((index, node.name))
        notebook.cells[index].source = magic + body
        ast.parse(body)
    nbformat.validate(notebook)
    nbformat.write(notebook, path)
    print(f"{len(done)} docstring(s) cut to their first sentence")
    for index, name, size, sentence in refused:
        print(f"  cell {index}: {name} needs a hand-written line, its first sentence is {size} characters: {sentence[:110]}")


def apply(edits, path=NB_PATH):
    """Replace each (cell index, old text, new text) triple, refusing any that does not match exactly once."""
    notebook = nbformat.read(path, as_version=4)
    for index, old, new in edits:
        cell = notebook.cells[index]
        found = cell.source.count(old)
        assert found == 1, f"cell {index}: expected 1 occurrence of {old[:90]!r}, found {found}"
        cell.source = cell.source.replace(old, new)
    for index, cell in enumerate(notebook.cells):
        if cell.cell_type != "code":
            continue
        body = cell.source.split("\n", 1)[1] if cell.source.lstrip().startswith("%%") else cell.source
        if not body.strip():
            continue
        try:
            ast.parse(body)
        except SyntaxError as failure:
            raise AssertionError(f"cell {index} no longer parses: {failure}") from failure
    nbformat.validate(notebook)
    nbformat.write(notebook, path)
    print(f"{len(edits)} prose edit(s) applied to {path.name}")
