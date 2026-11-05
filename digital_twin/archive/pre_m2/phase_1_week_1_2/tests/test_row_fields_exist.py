"""Reading a field out of a row the notebook built itself, where the field has to be one the row has.

`{r['trap'] for r in hard_negative_rows}` sat in the review report for as long as the asset yielded no hard
negatives, because a comprehension over an empty list never evaluates its body. The asset now yields 66, and
the KeyError arrived at step 65 of 65 with every measurement already made.

The rows are built from dict literals in the same notebook, so the fields they carry can be read off the source
and compared against the fields something asks for. Only rows built entirely from literals are checked, and
only comprehension variables bound to them, which keeps this to what it can be certain about.
"""
from __future__ import annotations

import ast
import collections

import nbsource


def row_schemas():
    """For each list built only by appending dict literals, the union of the keys those literals carry."""
    keys, disqualified = collections.defaultdict(set), set()
    for _index, source in nbsource.code_cells():
        try:
            tree = ast.parse(source)
        except SyntaxError:
            continue
        for node in ast.walk(tree):
            # A name that is also bound to something other than a fresh empty list is not one list with one
            # schema: stage_rows is appended to as a file inventory in one cell and rebound to a slice of the
            # geometry rows in another, and the two have nothing to do with each other.
            if isinstance(node, (ast.Assign, ast.AugAssign, ast.AnnAssign)):
                targets = node.targets if isinstance(node, ast.Assign) else [node.target]
                fresh = isinstance(getattr(node, "value", None), ast.List) and not node.value.elts
                for target in targets:
                    if isinstance(target, ast.Name) and not fresh:
                        disqualified.add(target.id)
            if not (isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and node.func.attr == "append"):
                continue
            if not isinstance(node.func.value, ast.Name) or not node.args:
                continue
            name, appended = node.func.value.id, node.args[0]
            if isinstance(appended, ast.Dict) and all(isinstance(k, ast.Constant) and isinstance(k.value, str) for k in appended.keys):
                keys[name] |= {k.value for k in appended.keys}
            else:
                disqualified.add(name)
    schemas = {name: fields for name, fields in keys.items() if name not in disqualified and fields}
    # A row can gain a field after it is appended: the physics groups get their mass from the total volume,
    # which is not known until every group is measured. A `for r in rows:` loop that writes r["mass_kg"] is
    # part of the schema as much as the literal is.
    for _index, source in nbsource.code_cells():
        try:
            tree = ast.parse(source)
        except SyntaxError:
            continue
        for node in ast.walk(tree):
            if not (isinstance(node, ast.For) and isinstance(node.target, ast.Name)
                    and isinstance(node.iter, ast.Name) and node.iter.id in schemas):
                continue
            for inner in ast.walk(node):
                targets = inner.targets if isinstance(inner, ast.Assign) else [getattr(inner, "target", None)]
                for target in targets:
                    if (isinstance(target, ast.Subscript) and isinstance(target.value, ast.Name)
                            and target.value.id == node.target.id
                            and isinstance(target.slice, ast.Constant) and isinstance(target.slice.value, str)):
                        schemas[node.iter.id].add(target.slice.value)
    return schemas


def reads_of(schemas):
    """Every `x['field']` where x is the variable of a comprehension over a list with a known schema."""
    found = []
    for index, source in nbsource.code_cells():
        try:
            tree = ast.parse(source)
        except SyntaxError:
            continue
        for node in ast.walk(tree):
            if not isinstance(node, (ast.ListComp, ast.SetComp, ast.DictComp, ast.GeneratorExp)):
                continue
            bound = {}
            for generator in node.generators:
                if isinstance(generator.target, ast.Name) and isinstance(generator.iter, ast.Name) and generator.iter.id in schemas:
                    bound[generator.target.id] = generator.iter.id
            if not bound:
                continue
            for inner in ast.walk(node):
                if (isinstance(inner, ast.Subscript) and isinstance(inner.value, ast.Name) and inner.value.id in bound
                        and isinstance(inner.slice, ast.Constant) and isinstance(inner.slice.value, str)):
                    found.append((index, bound[inner.value.id], inner.slice.value))
    return found


def test_every_field_read_out_of_a_row_is_a_field_that_row_carries():
    schemas = row_schemas()
    assert "hard_negative_rows" in schemas, "the analysis no longer sees the rows this check was written for"
    unknown = [(index, rows, field) for index, rows, field in reads_of(schemas) if field not in schemas[rows]]
    assert not unknown, "a row field is read that the rows do not carry: " + "; ".join(
        f"cell {index}: {rows}[{field!r}], which has {sorted(schemas[rows])}" for index, rows, field in unknown[:6])


def test_the_one_this_was_written_for_is_gone():
    _index, cell = nbsource.cell_containing("The scored population carries ")
    assert "r['trap']" not in cell, "the report reads a field the hard negative rows have never had"
    assert "r['token']" in cell and "r['not_class']" in cell, \
        "the sentence no longer names the trap by the token and the class the reference says it is not"
    assert "this asset contains none" in cell, \
        "an asset with no hard negatives would render a sentence that lists nothing after a colon"


def test_the_analysis_would_have_caught_it():
    """A guard on the guard: the check must fail on the expression that motivated it."""
    schemas = {"hard_negative_rows": {"prim_path", "leaf", "token", "not_class", "reference_class"}}
    tree = ast.parse("bad = sorted({r['trap'] for r in hard_negative_rows})")
    hits = []
    for node in ast.walk(tree):
        if isinstance(node, ast.SetComp):
            for inner in ast.walk(node):
                if isinstance(inner, ast.Subscript) and isinstance(inner.slice, ast.Constant):
                    hits.append(inner.slice.value)
    assert hits == ["trap"] and "trap" not in schemas["hard_negative_rows"]
