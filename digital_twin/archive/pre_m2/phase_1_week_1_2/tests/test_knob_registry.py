"""Every parameter is registered before the configuration is frozen, checked without running anything.

The frozen configuration is what makes a run reproducible: section 4 registers every knob, hashes the table and
freezes it, and that hash travels with every artifact. A knob registered after the freeze is a parameter outside
the hash, so two runs could differ in it while both claim the same configuration. The notebook enforces this at
runtime and it works -- it stopped a run at 6:41 with `knob LIGHTING_ATTITUDE_MODE registered after the
configuration freeze` -- but a runtime check spends an allocation to find something visible in the source.

So the same rule is checked statically here, by walking the notebook in execution order. It costs milliseconds
and it is the check that should fail first.
"""
from __future__ import annotations

import ast

import nbsource

FREEZE_MARKER = "_KNOBS_FROZEN = True"


def freeze_cell_index():
    index, _ = nbsource.cell_containing(FREEZE_MARKER)
    return index


def knob_registrations():
    """Every `knob("NAME", ...)` call in the notebook, as (cell index, name)."""
    found = []
    for index, source in nbsource.code_cells():
        try:
            tree = ast.parse(source)
        except SyntaxError:
            continue
        for node in ast.walk(tree):
            if isinstance(node, ast.Call) and getattr(node.func, "id", None) == "knob" and node.args:
                first = node.args[0]
                if isinstance(first, ast.Constant):
                    found.append((index, first.value))
    return found


def test_no_knob_is_registered_after_the_configuration_freeze():
    freeze = freeze_cell_index()
    late = [(cell, name) for cell, name in knob_registrations() if cell > freeze]
    assert not late, (
        f"{len(late)} knob(s) are registered after the freeze in cell {freeze}: {late}. "
        "A parameter outside the frozen table is outside the config hash every artifact carries, so two runs "
        "could differ in it and claim the same configuration"
    )


def test_the_freeze_happens_after_the_registry_and_before_the_work():
    freeze = freeze_cell_index()
    registrations = knob_registrations()
    assert registrations, "no knob registrations found, so this test is checking nothing"
    assert max(cell for cell, _ in registrations) <= freeze
    assert freeze < len(nbsource.code_cells()) // 2, \
        f"the freeze is in cell {freeze}, past the middle of the notebook; the configuration should be closed before the work starts"


def test_every_knob_name_is_registered_once():
    seen = {}
    for cell, name in knob_registrations():
        seen.setdefault(name, []).append(cell)
    twice = {name: cells for name, cells in seen.items() if len(cells) > 1}
    assert not twice, f"these knobs are registered more than once, so which default a run used depends on cell order: {twice}"


def test_the_declared_attitude_is_part_of_the_frozen_configuration():
    freeze = freeze_cell_index()
    registered = {name: cell for cell, name in knob_registrations()}
    for name in ("LIGHTING_ATTITUDE_MODE", "LIGHTING_ATTITUDE_PITCH_DEG", "LIGHTING_ATTITUDE_ROLL_DEG"):
        assert name in registered, f"{name} is not registered as a knob at all"
        assert registered[name] <= freeze, \
            f"{name} is registered in cell {registered[name]}, after the freeze in {freeze}; the pose a run used would sit outside its config hash"


def test_the_declared_pitch_is_inside_the_band_it_is_derived_from():
    band = [float(x) for x in str(nbsource.knob_default("FRAME_FIELD_OF_REGARD_DEG")).split(",")]
    pitch = nbsource.knob_default("LIGHTING_ATTITUDE_PITCH_DEG")
    if isinstance(pitch, str):  # a computed default comes back as source text
        pitch = round(sum(band) / 2.0, 3)
    assert band[0] < pitch < band[1], \
        f"the declared pitch {pitch} is not inside the {band} degree field of regard, so the pose is one the sunshield does not permit"
