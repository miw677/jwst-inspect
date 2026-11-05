"""The discrepancy cards are generated, never hand-edited: each committed card equals a fresh render of its target's reference dimensions."""

from __future__ import annotations

import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
import build_discrepancy_card as card  # noqa: E402
import pytest  # noqa: E402

TARGETS = ("jwst", "roman")
PINNED_RELEASE = re.compile(r"^/data/shared/assets/digital_twin/[a-z_]+/versions/[A-Za-z0-9_.]+$")


def committed_release(target: str) -> str:
    """The pinned release path a committed card states it qualifies."""
    text = (ROOT / f"docs/findings/{target}_source_discrepancy_card.md").read_text(encoding="utf-8")
    found = re.search(r"The release this card qualifies is `([^`]+)`", text)
    assert found, f"{target} card names no release"
    return found.group(1)


@pytest.mark.parametrize("target", TARGETS)
def test_committed_card_matches_a_fresh_render(target: str) -> None:
    release = committed_release(target)
    assert PINNED_RELEASE.match(release), f"{target} card cites {release}, not a pinned version path"
    reference = ROOT / "config/targets" / target / "reference_dimensions.yaml"
    fresh = card.render(target, reference, release)
    assert (ROOT / f"docs/findings/{target}_source_discrepancy_card.md").read_text(encoding="utf-8") == fresh
    assert fresh.startswith(f"# {card.display_name(target)} Source Discrepancy Card")


def test_every_recorded_deviation_carries_its_gap_and_explanation() -> None:
    for target in TARGETS:
        rows = card.rows(ROOT / "config/targets" / target / "reference_dimensions.yaml")
        deviations = [row for row in rows if row["model_measured"] is not None]
        assert all(row["gap_fraction"] is not None and row["explanation"] for row in deviations)


def test_a_reference_the_rebuild_corrects_is_listed_as_corrected_not_direct(tmp_path) -> None:
    import yaml
    document = yaml.safe_load((ROOT / "config/targets/roman/reference_dimensions.yaml").read_text(encoding="utf-8"))
    name, entry = next(iter(document["references"].items()))
    entry.pop("model_deviation", None)
    entry["note_flight"] = "parametric_parts.yaml rescales the component to this published value about its mount"
    document["references"] = {name: entry}
    reference = tmp_path / "reference_dimensions.yaml"
    reference.write_text(yaml.safe_dump(document), encoding="utf-8")
    text = card.render("roman", reference, committed_release("roman"))
    corrected = text.split("## 3. References Corrected In The Rebuild")[1].split("## 4.")[0]
    direct = text.split("## 4. References Scored Directly")[1]
    assert f"**{name}:**" in corrected and "rescales the component" in corrected
    assert direct.strip() == "None."
    assert "flight geometry fitted to the published figure on 1." in text


def test_a_sentence_keeps_a_leading_file_name_as_spelled() -> None:
    assert card.sentence("parametric_parts.yaml rescales it") == "parametric_parts.yaml rescales it."
    assert card.sentence("the outreach model deviates") == "The outreach model deviates."
