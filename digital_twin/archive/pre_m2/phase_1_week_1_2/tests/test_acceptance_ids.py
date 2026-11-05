"""Acceptance row ids, checked here rather than at step 58 of 65.

Two pairs of rows shared two ids for as long as it took anyone to run the whole notebook: the doctor preflight
with the observatory-to-stage rotation under W2-F, and the figure and media bar with the sunshield finding
under W2-S. The run has an assertion for it and the assertion is where it should be, but it fires an hour in.
Ids are text in a list, so the collision is visible without running anything.
"""
from __future__ import annotations

import ast
import re

import nbsource


def acceptance_cell():
    return nbsource.cell_containing("acceptance row ids must be unique")[1]


def row_ids():
    return re.findall(r'\{"id": "([A-Z0-9\-]+)"', acceptance_cell())


def mapped_ids():
    """Every acceptance id the state matrix claims to feed, by state."""
    cell = nbsource.cell_containing("acceptance row ids must be unique")[1]
    start = cell.index("STATE_ROWS")
    literal = cell[cell.index("{", start):]
    depth, end = 0, None
    for position, character in enumerate(literal):
        depth += (character == "{") - (character == "}")
        if depth == 0:
            end = position + 1
            break
    return ast.literal_eval(literal[:end])


def test_no_two_rows_share_an_id():
    ids = row_ids()
    duplicated = sorted({row for row in ids if ids.count(row) > 1})
    assert not duplicated, (
        "acceptance rows share ids: " + ", ".join(duplicated) + ". The state matrix reaches a row by its id, so "
        "one of each pair is unreachable and the other is reported under two states")


def test_every_state_points_at_a_row_that_exists():
    ids = set(row_ids())
    dangling = {state: [row for row in rows if row not in ids] for state, rows in mapped_ids().items()}
    dangling = {state: rows for state, rows in dangling.items() if rows}
    assert not dangling, f"states point at acceptance rows that are not in the table: {dangling}"


def test_the_two_families_kept_their_letters():
    """W2-F/W2-F2 and W2-S/W2-S2 are read as pairs, so the newcomers moved and these did not."""
    cell = acceptance_cell()
    assert '{"id": "W2-F", "tier": "release", "criterion": f"the observatory-to-stage V1/V2/V3 rotation' in cell
    assert '{"id": "W2-S", "tier": "evidence_only", "criterion": f"the sunshield\'s dimensional disagreement' in cell
    assert mapped_ids()["frame_mapping"] == ["W2-F"] and mapped_ids()["frame_attitude"] == ["W2-F2"]
    assert mapped_ids()["sunshield_geometry"] == ["W2-S"] and mapped_ids()["scale_anisotropy"] == ["W2-S2"]


def test_the_two_newcomers_took_free_letters_and_took_their_references_with_them():
    cell = acceptance_cell()
    assert '{"id": "W2-T", "tier": "evidence_only", "criterion": "doctor preflight green' in cell
    assert '{"id": "W2-U", "tier": "release", "criterion": f"every figure in the deliverable' in cell
    assert mapped_ids()["figure_publication"] == ["W2-U"] and mapped_ids()["media_delivery"] == ["W2-U"], \
        "the figure and media states still point at the sunshield's letter"
    _index, checklist = nbsource.cell_containing("W2-T Doctor preflight green for the render lane")
    assert "W2-F Doctor preflight" not in checklist, "the published checklist still lists the doctor row under its old id"


def test_the_ids_are_the_shape_the_table_uses():
    for row in row_ids():
        assert re.fullmatch(r"W[12]-[A-Z]\d?", row), f"acceptance id {row} is not week-letter or week-letter-number"
