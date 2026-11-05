"""The acceptance gate rejects deliberately broken inputs derived from the published scene v2, and passes the package itself."""

from __future__ import annotations

from pathlib import Path

import pytest
import yaml
from pxr import Usd

from dtlib import dimensions, gatefixtures, scene
from observatory.publication import CUSTODY_FILES
from programs import acceptance_report

PACKAGE = Path("/data/shared/assets/digital_twin/jwst_inspect_scene/versions/v2")
ROOT = PACKAGE / "jwst_inspect_scene_v2.usda"
TEAM = Path(__file__).resolve().parents[1]
GATE_KNOBS = yaml.safe_load((TEAM / "config/experiments/release_gate_v1.yaml").read_text(encoding="utf-8"))["knobs"]
MIN_RENDERS = int(GATE_KNOBS["ACCEPTANCE_MIN_RENDERS"]["value"])
MIN_BOUND = float(GATE_KNOBS["ACCEPTANCE_MIN_BOUND_FRACTION"]["value"])
SCALE_TOLERANCE = float(GATE_KNOBS["SCALE_TOLERANCE_FRACTION"]["value"])

pytestmark = pytest.mark.skipif(not ROOT.is_file(), reason="published scene v2 not mounted")


def gate(*, stage: Path = ROOT, manifest: Path | None = None, frames_doc: Path | None = None, custody: tuple[str, ...] = tuple(sorted(CUSTODY_FILES))) -> dict:
    """Score the published package with one input replaced, exactly as the release gate calls the script."""
    return acceptance_report.score(
        stage, PACKAGE / "scene_contract_v1.yaml", renders_dir=PACKAGE / "validation_renders", manifest=manifest or PACKAGE / "asset_manifest.csv", package_root=PACKAGE,
        frames_doc=frames_doc or PACKAGE / "coordinate_frames.md", minimum_renders=MIN_RENDERS, minimum_bound_fraction=MIN_BOUND, sidecar_required=acceptance_report.SIDECAR_REQUIRED, custody_files=custody,
    )


def failing(report: dict) -> list[str]:
    """Names of the dimensions a report failed."""
    return [d["dimension"] for d in report["dimensions"] if not d["passed"]]


def dimension(report: dict, name: str) -> dict:
    """One dimension of a report."""
    return next(d for d in report["dimensions"] if d["dimension"] == name)


def measured_scale(stage_path: Path) -> list[dict]:
    """Every published reference dimension measured on a stage, as the gate's scale section measures it."""
    references = yaml.safe_load((TEAM / "config/targets/jwst/reference_dimensions.yaml").read_text(encoding="utf-8"))["references"]
    spec = yaml.safe_load((TEAM / "config/targets/jwst/subtree_spec.yaml").read_text(encoding="utf-8"))["components"]
    roots = {"observatory": "/World", "whole_observatory": "/World", "primary_mirror_segments": "/World/PrimaryMirror", **{name: rule["prim"] for name, rule in spec.items()}}
    rows, _ = dimensions.measure_all(Usd.Stage.Open(str(stage_path)), references, roots=roots, tolerance=SCALE_TOLERANCE, exclude_names=scene.NON_GEOMETRY_SCOPES)
    return rows


def test_the_published_package_passes_every_dimension_once_the_publishers_records_are_set_aside() -> None:
    report = gate()
    assert report["green"] and failing(report) == []
    assert report["dimensions_total"] == len(acceptance_report.DIMENSIONS)


def test_without_setting_them_aside_the_publishers_own_records_fail_the_manifest_and_nothing_else() -> None:
    report = gate(custody=())
    assert failing(report) == ["manifest_complete"]
    assert any(all(name in line for name in CUSTODY_FILES) for line in dimension(report, "manifest_complete")["detail"])


def test_a_mesh_that_arrives_without_a_class_fails_labels_and_nothing_else(tmp_path: Path) -> None:
    broken = gatefixtures.unlabelled_mesh(ROOT, tmp_path / "unlabelled.usda", parent="/World")
    report = gate(stage=broken)
    assert failing(report) == ["labels"]
    assert "labels.coverage" in " ".join(dimension(report, "labels")["detail"])


@pytest.mark.parametrize(("change", "rule"), [({"upAxis": "Y"}, "stage.up_axis"), ({"metersPerUnit": 0.01}, "stage.meters_per_unit"), ({"defaultPrim": None}, "stage.default_prim")])
def test_a_stage_in_another_frame_convention_fails_frames_and_nothing_else(tmp_path: Path, change: dict, rule: str) -> None:
    broken = gatefixtures.stage_metadata(ROOT, tmp_path / "frames.usda", **change)
    report = gate(stage=broken)
    assert failing(report) == ["frames"]
    assert rule in " ".join(dimension(report, "frames")["detail"])


def test_a_release_without_its_frames_document_fails_frames_and_nothing_else(tmp_path: Path) -> None:
    report = gate(frames_doc=tmp_path / "coordinate_frames.md")
    assert failing(report) == ["frames"]
    assert "no coordinate frames document" in " ".join(dimension(report, "frames")["detail"])


def test_a_blanked_provenance_field_is_what_the_manifest_check_rejects(tmp_path: Path) -> None:
    # a manifest outside the package cannot be the package's designated manifest, so the control is an untouched copy
    control = tmp_path / "control" / "asset_manifest.csv"
    control.parent.mkdir()
    control.write_bytes((PACKAGE / "asset_manifest.csv").read_bytes())
    broken, blanked = gatefixtures.manifest_without(PACKAGE / "asset_manifest.csv", tmp_path / "broken" / "asset_manifest.csv", column="source", rows=3)
    before, after = dimension(gate(manifest=control), "manifest_complete"), dimension(gate(manifest=broken), "manifest_complete")
    added = sorted(set(after["detail"]) - set(before["detail"]))
    assert added == sorted(f"provenance blank (source): {path}" for path in blanked)
    assert not after["passed"] and failing(gate(manifest=broken)) == ["manifest_complete"]


def test_the_published_package_is_within_tolerance_of_every_reference_dimension() -> None:
    rows = measured_scale(ROOT)
    assert rows and all(row["within_tolerance"] for row in rows)


def test_a_target_at_the_wrong_size_fails_the_reference_dimensions(tmp_path: Path) -> None:
    broken = gatefixtures.scaled(ROOT, tmp_path / "scaled.usda", prim="/World", factor=1.0 + 4.0 * SCALE_TOLERANCE)
    rows = measured_scale(broken)
    assert not all(row["within_tolerance"] for row in rows)


def test_the_eight_dimensions_alone_do_not_see_a_target_at_the_wrong_size(tmp_path: Path) -> None:
    # size is judged by the gate's scale section, not by the acceptance script; this records where that check lives
    broken = gatefixtures.scaled(ROOT, tmp_path / "scaled.usda", prim="/World", factor=1.0 + 4.0 * SCALE_TOLERANCE)
    assert gate(stage=broken)["green"]


def test_a_fixture_never_touches_the_package_it_is_derived_from(tmp_path: Path) -> None:
    before = acceptance_report.sha256_file(ROOT), acceptance_report.sha256_file(PACKAGE / "asset_manifest.csv")
    gatefixtures.unlabelled_mesh(ROOT, tmp_path / "a.usda", parent="/World")
    gatefixtures.stage_metadata(ROOT, tmp_path / "b.usda", upAxis="Y")
    gatefixtures.scaled(ROOT, tmp_path / "c.usda", prim="/World", factor=2.0)
    gatefixtures.manifest_without(PACKAGE / "asset_manifest.csv", tmp_path / "d.csv", column="license")
    assert (acceptance_report.sha256_file(ROOT), acceptance_report.sha256_file(PACKAGE / "asset_manifest.csv")) == before
