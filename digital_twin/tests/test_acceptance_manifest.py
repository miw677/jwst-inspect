"""The release acceptance manifest covers every package file exactly once."""

from __future__ import annotations

import csv
import hashlib
from pathlib import Path

from dtlib import package_manifest
from programs import acceptance_report

FIELDS = ("path", "role", "bytes", "sha256", "source", "license", "retrieved_at_utc", "intended_use")


def sha256_file(path: Path) -> str:
    """Return one test file digest."""
    return hashlib.sha256(path.read_bytes()).hexdigest()


def row(path: Path, root: Path) -> dict[str, str | int]:
    """Build one complete package-manifest row."""
    return {
        "path": str(path.relative_to(root)),
        "role": "root",
        "bytes": path.stat().st_size,
        "sha256": sha256_file(path),
        "source": "test fixture",
        "license": "test-only",
        "retrieved_at_utc": "2026-09-05T00:00:00Z",
        "intended_use": "manifest acceptance test",
    }


def write_manifest(path: Path, rows: list[dict[str, str | int]]) -> None:
    """Write a fixture manifest."""
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(rows)


def package(tmp_path: Path) -> tuple[Path, Path, Path]:
    """Create one complete one-file package."""
    root = tmp_path / "package"
    root.mkdir()
    payload = root / "scene.usda"
    payload.write_text("#usda 1.0\n", encoding="utf-8")
    manifest = root / "asset_manifest.csv"
    write_manifest(manifest, [row(payload, root)])
    return root, manifest, payload


def test_complete_manifest_passes(tmp_path: Path) -> None:
    root, manifest, _ = package(tmp_path)
    verdict = acceptance_report.check_manifest(manifest, root)
    assert verdict.passed, verdict.detail
    assert "package coverage 1/1" in verdict.measured


def test_unlisted_package_file_fails(tmp_path: Path) -> None:
    root, manifest, _ = package(tmp_path)
    (root / "acceptance_report.json").write_text("{}\n", encoding="utf-8")
    verdict = acceptance_report.check_manifest(manifest, root)
    assert not verdict.passed
    assert any("acceptance_report.json" in problem for problem in verdict.detail)


def test_duplicate_manifest_path_fails(tmp_path: Path) -> None:
    root, manifest, payload = package(tmp_path)
    write_manifest(manifest, [row(payload, root), row(payload, root)])
    verdict = acceptance_report.check_manifest(manifest, root)
    assert not verdict.passed
    assert any("more than once" in problem for problem in verdict.detail)


def test_blank_provenance_fails(tmp_path: Path) -> None:
    root, manifest, payload = package(tmp_path)
    record = row(payload, root)
    record["license"] = ""
    write_manifest(manifest, [record])
    verdict = acceptance_report.check_manifest(manifest, root)
    assert not verdict.passed
    assert any("license" in problem for problem in verdict.detail)


def test_wrong_byte_count_fails(tmp_path: Path) -> None:
    root, manifest, payload = package(tmp_path)
    record = row(payload, root)
    record["bytes"] = int(record["bytes"]) + 1
    write_manifest(manifest, [record])
    verdict = acceptance_report.check_manifest(manifest, root)
    assert not verdict.passed
    assert any("byte count differs" in problem for problem in verdict.detail)


def test_builder_includes_report_nested_files_and_only_excludes_designated_manifest(tmp_path: Path) -> None:
    root = tmp_path / "package"
    nested = root / "nested"
    nested.mkdir(parents=True)
    report = root / "acceptance_report.json"
    report.write_text("{}\n", encoding="utf-8")
    nested_manifest_name = nested / "asset_manifest.csv"
    nested_manifest_name.write_text("payload\n", encoding="utf-8")
    manifest = root / "asset_manifest.csv"
    provenance = {
        "upstream": {"source": {"license": "test-only"}},
        "roles": {
            "root": {"derives_from": ["source"], "intended_use": "root test"},
            "nested": {"derives_from": ["source"], "intended_use": "nested test"},
        },
    }
    rows = package_manifest.build_rows(
        root,
        manifest,
        provenance,
        produced_by_run="test-run",
        created_at_utc="2026-09-05T00:00:00Z",
    )
    package_manifest.write_rows(manifest, rows)
    assert {record["path"] for record in rows} == {"acceptance_report.json", "nested/asset_manifest.csv"}
    assert all(tuple(record) == package_manifest.FIELDS for record in rows)
    verdict = acceptance_report.check_manifest(manifest, root)
    assert verdict.passed, verdict.detail


def test_post_generation_extra_file_fails_exact_set_check(tmp_path: Path) -> None:
    root, manifest, _ = package(tmp_path)
    (root / "late.txt").write_text("late\n", encoding="utf-8")
    verdict = acceptance_report.check_manifest(manifest, root)
    assert not verdict.passed
    assert any("late.txt" in problem for problem in verdict.detail)
