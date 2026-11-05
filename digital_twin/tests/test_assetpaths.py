"""A shared-asset path written before the custody layout resolves to the pinned version the custodian's mapping names, and nothing else moves."""

from __future__ import annotations

from pathlib import Path

import pytest

from dtlib import assetpaths


@pytest.fixture()
def custody(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    root = tmp_path / "assets"
    (root / "digital_twin" / "thing" / "versions" / "v1_r3" / "run").mkdir(parents=True)
    (root / "digital_twin" / "thing" / "versions" / "v1_r3" / "run" / "acceptance.csv").write_text("id\n", encoding="utf-8")
    (root / "LEGACY_PATHS.csv").write_text(
        "old_path,new_path,kind,alias_kept,reason,review_by\n"
        f"digital_twin/thing_v1,{root}/digital_twin/thing/versions/v1,version,no,,\n"
        f"digital_twin/thing_v1_r3,{root}/digital_twin/thing/versions/v1_r3,version,no,,\n"
        f"digital_twin/thing_notes,{root}/digital_twin/thing/notes,file,no,,\n", encoding="utf-8")
    monkeypatch.setenv("DT_ASSETS_ROOT", str(root))
    monkeypatch.delenv("DT_ASSET_LEGACY_PATHS", raising=False)
    assetpaths._pairs.cache_clear()
    return root


def test_a_legacy_alias_resolves_to_its_pinned_version(custody: Path) -> None:
    resolved = assetpaths.resolve(custody / "digital_twin" / "thing_v1_r3" / "run" / "acceptance.csv")
    assert resolved == custody / "digital_twin" / "thing" / "versions" / "v1_r3" / "run" / "acceptance.csv"
    assert resolved.is_file()


def test_the_longer_alias_wins_over_its_prefix(custody: Path) -> None:
    assert assetpaths.resolve(custody / "digital_twin" / "thing_v1_r3") == custody / "digital_twin" / "thing" / "versions" / "v1_r3"
    assert assetpaths.resolve(custody / "digital_twin" / "thing_v1") == custody / "digital_twin" / "thing" / "versions" / "v1"


def test_an_existing_path_and_an_unmapped_path_stay_as_given(custody: Path, tmp_path: Path) -> None:
    here = tmp_path / "exists.txt"
    here.write_text("x", encoding="utf-8")
    assert assetpaths.resolve(here) == here
    assert assetpaths.resolve(custody / "digital_twin" / "unmapped") == custody / "digital_twin" / "unmapped"
    assert assetpaths.resolve(custody / "digital_twin" / "thing_notes") == custody / "digital_twin" / "thing_notes"
