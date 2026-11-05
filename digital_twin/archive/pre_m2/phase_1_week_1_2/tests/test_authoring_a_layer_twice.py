"""Authoring a USD layer twice in one kernel replaces it, because running the notebook twice in one kernel is normal.

A continuation stopped on `SdfLayer::_CreateNew ... A layer already exists with identifier
.../usd_files/semantics_model_a.usda`. That message names a file and describes a memory condition:
`Usd.Stage.CreateNew` overwrites an existing file without complaint, and refuses only an identifier this process's
own layer registry already holds. The registry held it because the first pass's stage was still alive in the kernel.

Thirteen steps cannot carry a checkpoint and re-execute on every continuation, so any of them that authors a layer
meets one it authored on the previous pass. The semantics layer was simply the first that a run reached.
"""
from __future__ import annotations

import re

import pytest

import nbsource

pytest.importorskip("pxr")


@pytest.fixture
def author(tmp_path):
    """The notebook's own layer-authoring helper."""
    from pxr import Usd, Sdf
    return nbsource.load_function("author_new_layer", {"Usd": Usd, "Sdf": Sdf})


def test_the_first_pass_creates_the_layer(author, tmp_path):
    from pxr import UsdGeom
    path = tmp_path / "sem.usda"
    stage = author(str(path))
    UsdGeom.Xform.Define(stage, "/root")
    stage.GetRootLayer().Save()
    assert path.exists() and "root" in path.read_text()


def test_a_second_pass_in_one_process_replaces_it(author, tmp_path):
    """The failure this exists for: the first pass's stage still holds the layer open."""
    from pxr import UsdGeom
    path = tmp_path / "sem.usda"
    first = author(str(path))
    UsdGeom.Xform.Define(first, "/root")
    UsdGeom.Xform.Define(first, "/root/from_the_first_pass")
    first.GetRootLayer().Save()

    second = author(str(path))
    assert [p.GetPath().pathString for p in second.Traverse()] == [], \
        "the second pass has to start from an empty layer, the way CreateNew would have given it one"
    UsdGeom.Xform.Define(second, "/root")
    second.GetRootLayer().Save()
    text = path.read_text()
    assert "from_the_first_pass" not in text, "the layer is replaced, not appended to"
    assert second.GetRootLayer().identifier == str(path), "the identifier has to survive, or nothing else can find the layer"


def test_the_bare_call_still_fails_which_is_why_the_helper_exists(tmp_path):
    """If a future USD stops refusing this, the helper becomes redundant rather than wrong, and this says so."""
    from pxr import Usd
    path = tmp_path / "sem.usda"
    held = Usd.Stage.CreateNew(str(path))
    held.GetRootLayer().Save()
    with pytest.raises(Exception, match="already exists with identifier"):
        Usd.Stage.CreateNew(str(path))


def test_a_layer_this_process_does_not_hold_is_created_normally(author, tmp_path):
    """An existing file is not the condition: CreateNew overwrites one, and the helper must not change that."""
    from pxr import UsdGeom
    path = tmp_path / "sem.usda"
    path.write_text("#usda 1.0\n")
    stage = author(str(path))
    UsdGeom.Xform.Define(stage, "/root")
    stage.GetRootLayer().Save()
    assert "root" in path.read_text()


def test_no_step_still_authors_a_layer_with_a_bare_creation():
    """Nine call sites raised on a second pass; the four that reopen an existing file are a different thing."""
    helper, _ = nbsource.cell_containing("def author_new_layer(path):")
    offenders = []
    for index, source in nbsource.code_cells():
        if index == helper:
            continue  # the one bare creation that belongs: the helper's own, for a layer nothing holds
        for match in re.finditer(r".*Usd\.Stage\.CreateNew\(.*", source):
            line = match.group(0).strip()
            # Reopening a layer this run already wrote is what these are for, and they do not raise.
            if "if not" in line and "exists()" in line and "Usd.Stage.Open" in line:
                continue
            offenders.append(f"cell {index}: {line[:110]}")
    assert not offenders, (
        "these author a layer with a bare creation and stop the second time the notebook is run in one kernel:\n  "
        + "\n  ".join(offenders))


def test_the_helper_is_defined_before_anything_authors_a_layer():
    """It lives in an unguarded cell, or a checkpoint hit would skip the definition and every caller would raise."""
    where, _ = nbsource.cell_containing("def author_new_layer(path):")
    first_use = min(index for index, source in nbsource.code_cells() if "author_new_layer(" in source and index != where)
    assert where < first_use, f"the helper is defined in cell {where} and first used in cell {first_use}"
    raw = nbsource.cells()[where][2]
    assert not raw.startswith("%%step_checkpoint"), \
        "a helper defined inside a guarded region disappears on a checkpoint hit, and every caller then raises NameError"
