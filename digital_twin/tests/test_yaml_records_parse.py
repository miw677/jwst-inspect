"""Every experiment config layer and experiment record is valid YAML, so a stage never fails to load its knobs on a note that reads as a mapping."""

from __future__ import annotations

from pathlib import Path

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[1]
FILES = sorted([*ROOT.glob("config/**/*.yaml"), *ROOT.glob("research/studies/*/experiments/*.yaml")])


def test_the_tree_has_yaml_to_check() -> None:
    assert len(FILES) > 10


@pytest.mark.parametrize("path", FILES, ids=lambda p: str(p.relative_to(ROOT)))
def test_yaml_parses(path: Path) -> None:
    assert yaml.safe_load(path.read_text(encoding="utf-8")) is not None
