"""A front-lit render that changes the film beyond its damage patch more than identical-geometry renders do is a leak; light through a real opening repeats and passes."""

from __future__ import annotations

import pytest

cs = pytest.importorskip("dtlib.cut_shading")


def rows(run: str, beyond: dict[tuple[str, str], int]) -> list[dict]:
    return [{"run": run, "state": s, "stem": f"{p}__closeup", "preset": p, "view": "closeup", "rgb_leak_beyond_patch_px": n} for (s, p), n in beyond.items()]


def test_a_repeat_that_departs_from_the_median_leaks_and_a_repeated_opening_passes() -> None:
    a = rows("r1", {("combined", "grazing_relief"): 400_000, ("combined", "mirror_specular"): 10})
    b = rows("r2", {("combined", "grazing_relief"): 401_000, ("combined", "mirror_specular"): 12})
    c = rows("r3", {("combined", "grazing_relief"): 480_000, ("combined", "mirror_specular"): 11})
    assert cs.leak_verdicts(a, {"grazing_relief", "mirror_specular"}, 1000, [b, c], 0.05)[0]["status"] == "PASS"
    assert cs.leak_verdicts(c, {"grazing_relief", "mirror_specular"}, 1000, [a, b], 0.05)[0]["status"] == "LEAK"


def test_without_references_a_count_above_the_cap_leaks() -> None:
    verdicts = {v["state"]: v["status"] for v in cs.leak_verdicts(rows("t", {("arrested", "grazing_relief"): 78_719, ("recorded", "grazing_relief"): 5}), {"grazing_relief"}, 1000)}
    assert verdicts == {"arrested": "LEAK", "recorded": "PASS"}


def test_a_reference_missing_a_view_is_refused() -> None:
    with pytest.raises(ValueError, match="missing from a reference"):
        cs.leak_verdicts(rows("a", {("s", "grazing_relief"): 1}), {"grazing_relief"}, 1000, [rows("b", {})], 0.05)
