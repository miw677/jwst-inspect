"""The rebuild comparison passes a package against itself, reads a provenance rewrite as one differing line, and separates missing, deterministic, record and rendered differences."""

from __future__ import annotations

import csv
import importlib.util
from pathlib import Path

import pytest
import readable  # missing and untraversable paths both read as not mounted

ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location("compare_rebuilt_package", ROOT / "tools" / "compare_rebuilt_package.py")
tool = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(tool)

PUBLISHED = Path("/data/shared/assets/digital_twin/jwst_inspect_scene/versions/v2")
# the package as the gate run left it before staging rewrote provenance and added the reproduction record
BEFORE_STAGING = Path("/data/groups/digital_twin/records/runs/reuse_reproduction/target_build_v1__20260928T192814Z__apmc5__26d016/attempt/outputs/runs/20260928T204040Z_release_gate_v1_full/package/jwst_inspect_scene_v2")

needs_published = pytest.mark.skipif(not (PUBLISHED / tool.MANIFEST_NAME).is_file(), reason="published scene v2 not mounted")


def listed(kind: str) -> list[str]:
    """Published manifest paths of one kind."""
    table = csv.DictReader((PUBLISHED / tool.MANIFEST_NAME).read_text(encoding="utf-8").splitlines())
    return [row["path"] for row in table if tool.kind_of(row["path"]) == kind]


def rebuilt_like_published(destination: Path, *, drop: str | None = None, change: str | None = None, extra: str | None = None) -> Path:
    """A directory of links to the published files, with one file left out, one changed copy or one extra file."""
    for source in PUBLISHED.rglob("*"):
        relative = source.relative_to(PUBLISHED)
        if source.is_dir() or str(relative) == drop:
            continue
        target = destination / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        if str(relative) == change:
            target.write_bytes(source.read_bytes() + b"\n")
        else:
            target.symlink_to(source)
    if extra:
        (destination / extra).write_text("not in the manifest\n", encoding="utf-8")
    return destination


@needs_published
def test_a_package_compared_with_itself_is_reproduced_with_every_file_identical() -> None:
    result = tool.compare(PUBLISHED, PUBLISHED)
    assert result["reproduced"] and result["missing"] == [] and result["extra_in_rebuild"] == []
    assert sum(result["counts"][kind]["identical"] for kind in tool.KINDS) == result["files"]


@needs_published
@pytest.mark.skipif(not readable.is_dir(BEFORE_STAGING), reason="sealed gate run not readable")
def test_the_package_before_staging_differs_by_the_provenance_rewrite_and_the_staging_record() -> None:
    result = tool.compare(PUBLISHED, BEFORE_STAGING)
    assert result["reproduced"] and result["missing"] == [] and result["deterministic_differing"] == []
    assert result["counts"]["custody"]["missing"] == 1
    assert [(d["path"].rsplit(".", 1)[-1], d["lines_differing"]) for d in result["provenance_differing"]] == [("usda", 1)]
    assert "physics:massBudgetPath" in result["provenance_differing"][0]["first_published"]


@needs_published
def test_a_file_missing_from_the_rebuild_is_named_and_fails(tmp_path: Path) -> None:
    gone = listed("rendered")[0]
    result = tool.compare(PUBLISHED, rebuilt_like_published(tmp_path / "rebuilt", drop=gone))
    assert result["missing"] == [gone] and not result["reproduced"]


@needs_published
def test_a_changed_deterministic_file_fails_and_names_it(tmp_path: Path) -> None:
    changed = listed("deterministic")[0]
    result = tool.compare(PUBLISHED, rebuilt_like_published(tmp_path / "rebuilt", change=changed))
    assert [d["path"] for d in result["deterministic_differing"]] == [changed] and not result["reproduced"]


@needs_published
@pytest.mark.parametrize("kind", ["rendered", "record"])
def test_a_changed_buffer_or_record_is_counted_and_left_to_its_owning_analysis(tmp_path: Path, kind: str) -> None:
    changed = listed(kind)[0]
    result = tool.compare(PUBLISHED, rebuilt_like_published(tmp_path / "rebuilt", change=changed))
    assert result["reproduced"] and result["counts"][kind]["differs"] == 1
    assert result["left_to_owning_analysis"][f"{kind}_differing"] == 1


@needs_published
def test_a_file_only_the_rebuild_has_is_listed_and_does_not_fail(tmp_path: Path) -> None:
    result = tool.compare(PUBLISHED, rebuilt_like_published(tmp_path / "rebuilt", extra="notes.txt"))
    assert result["extra_in_rebuild"] == ["notes.txt"] and result["reproduced"]


@needs_published
def test_the_publisher_staging_records_are_not_required_of_a_rebuild(tmp_path: Path) -> None:
    custody = listed("custody")
    assert custody, "the published manifest lists the reproduction record"
    result = tool.compare(PUBLISHED, rebuilt_like_published(tmp_path / "rebuilt", drop=custody[0]))
    assert result["reproduced"] and result["missing"] == [] and result["counts"]["custody"]["missing"] == 1


def test_an_inserted_line_counts_once_and_does_not_shift_the_lines_after_it(tmp_path: Path) -> None:
    published, rebuilt = tmp_path / "published.usda", tmp_path / "rebuilt.usda"
    body = [f"line {index}" for index in range(50)]
    published.write_text("\n".join(body) + "\n", encoding="utf-8")
    rebuilt.write_text("\n".join(body[:10] + ["inserted"] + body[10:]) + "\n", encoding="utf-8")
    difference = tool.line_difference(published, rebuilt)
    assert difference == {"lines_differing": 1, "provenance_only": False, "first_published": "", "first_rebuilt": "inserted"}


def test_a_rewritten_line_is_reported_as_the_pair_that_changed(tmp_path: Path) -> None:
    published, rebuilt = tmp_path / "published.usda", tmp_path / "rebuilt.usda"
    published.write_text("a\nmassBudgetPath = git:1472c82f\nb\n", encoding="utf-8")
    rebuilt.write_text("a\nmassBudgetPath = git:4e3c3bc7\nb\n", encoding="utf-8")
    assert tool.line_difference(published, rebuilt) == {"lines_differing": 1, "provenance_only": False, "first_published": "massBudgetPath = git:1472c82f", "first_rebuilt": "massBudgetPath = git:4e3c3bc7"}


def test_a_layer_differing_only_on_its_provenance_attributes_is_reported_and_does_not_fail(tmp_path: Path) -> None:
    published, rebuilt = tmp_path / "published" / "layers", tmp_path / "rebuilt" / "layers"
    published.mkdir(parents=True), rebuilt.mkdir(parents=True)
    head = ['custom string physics:massBudgetPath = "git:{}:mass_budget.yaml"', 'custom string physics:sourceScene = "{}/scene.usda"', "double mass = 6161.4"]
    (published / "physics.usda").write_text("\n".join(head).format("1472c82f", "record_a") + "\n", encoding="utf-8")
    (rebuilt / "physics.usda").write_text("\n".join(head).format("4e3c3bc7", "record_b") + "\n", encoding="utf-8")
    digest = tool.sha256_file(published / "physics.usda")
    (tmp_path / "published" / tool.MANIFEST_NAME).write_text(f"path,sha256\nlayers/physics.usda,{digest}\n", encoding="utf-8")
    result = tool.compare(tmp_path / "published", tmp_path / "rebuilt")
    assert result["reproduced"] and result["deterministic_differing"] == []
    assert [(d["path"], d["lines_differing"]) for d in result["provenance_differing"]] == [("layers/physics.usda", 2)]
    (rebuilt / "physics.usda").write_text("\n".join(head).format("4e3c3bc7", "record_b").replace("6161.4", "6161.5") + "\n", encoding="utf-8")
    result = tool.compare(tmp_path / "published", tmp_path / "rebuilt")
    assert not result["reproduced"] and [d["path"] for d in result["deterministic_differing"]] == ["layers/physics.usda"]
