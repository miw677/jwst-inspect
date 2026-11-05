from __future__ import annotations

import copy
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest
import yaml

from dtlib import renderstage
from dtlib.render_category import RENDER_CATEGORIES, validate_mission_physics_sidecar, validate_render_category

ROOT = Path(__file__).resolve().parents[1]


def test_capture_category_import_does_not_require_pandas() -> None:
    script = """\
import importlib.abc
import sys

class BlockPandas(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname == "pandas" or fullname.startswith("pandas."):
            raise ModuleNotFoundError("pandas deliberately unavailable")

sys.meta_path.insert(0, BlockPandas())
from dtlib.render_category import validate_render_category
validate_render_category("presentation")
"""
    env = os.environ.copy()
    env["PYTHONPATH"] = str(ROOT / "src")
    result = subprocess.run(
        [sys.executable, "-c", script],
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, result.stderr


def test_interface_sidecar_schema_matches_category_vocabulary() -> None:
    schema = json.loads((ROOT / "interface/v2/capture_sidecar_v2.schema.json").read_text(encoding="utf-8"))
    assert schema["properties"]["render_category"]["enum"] == list(RENDER_CATEGORIES)
    assert {"render_category", "gallery_fill_intensity", "variant", "view_exposure_override"} <= set(schema["required"])


def test_target_lighting_presets_are_categorized() -> None:
    for target in ("jwst", "roman"):
        config = yaml.safe_load((ROOT / "config" / "targets" / target / "lighting_presets.yaml").read_text(encoding="utf-8"))
        assert all(preset["category"] in RENDER_CATEGORIES for preset in config["presets"].values())
        assert config["presentation_presets"]["per_view_sun_variants"]["category"] == "presentation"
        assert config["presentation_presets"]["gallery_fill"]["category"] == "presentation"


@pytest.mark.parametrize("category", RENDER_CATEGORIES)
def test_known_categories_validate(category: str) -> None:
    assert validate_render_category(category) == category


def test_unknown_category_is_rejected() -> None:
    with pytest.raises(ValueError, match="render_category must be one of"):
        validate_render_category("unclassified")


def test_mission_physics_sidecar_rejects_presentation_inputs() -> None:
    clean = {
        "render_category": "mission_physics",
        "gallery_fill_intensity": 0.0,
        "variant": None,
        "view_exposure_override": None,
        "exposure": {"scope": "set"},
    }
    validate_mission_physics_sidecar(clean)
    broken_fixtures = (
        {**clean, "gallery_fill_intensity": 0.1},
        {**clean, "variant": {"set": "validationSun", "selection": "view_1"}},
        {**clean, "view_exposure_override": "ev"},
        {**clean, "exposure": {"scope": "view"}},
    )
    for fixture in broken_fixtures:
        with pytest.raises(ValueError):
            validate_mission_physics_sidecar(fixture)


def test_renderstage_rejects_gallery_fill_for_mission_physics(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.setenv("DT_GALLERY_FILL_INTENSITY", "0.25")
    with pytest.raises(ValueError, match="presentation-only"):
        renderstage.capture(
            name="mission", stage_path=tmp_path / "missing.usda", views=[], out_dir=tmp_path / "renders",
            log_path=tmp_path / "capture.log", width=1, height=1, total_spp=1, knobs={},
            exposure_mode="fixed", exposure_time_s=0.01, render_category="mission_physics",
        )


PUBLISHED_RENDERS = Path("/data/shared/assets/digital_twin/jwst_inspect_scene/versions/v2/validation_renders")
CATEGORY_LABELS = {"render_category": "mission_physics", "gallery_fill_intensity": 0.0, "view_exposure_override": None}


def published_sidecar(preset: str = "mirror_specular", view: str = "approach") -> dict:
    """A sidecar the release capture wrote before the render-category contract, read from the published scene."""
    return json.loads((PUBLISHED_RENDERS / preset / f"{view}.sidecar.json").read_text(encoding="utf-8"))


def test_a_published_sidecar_from_before_the_contract_is_judged_on_its_own_fields(tmp_path: Path) -> None:
    from programs import acceptance_report

    for view in ("approach", "array_antenna_side"):
        (tmp_path / f"{view}.sidecar.json").write_text(json.dumps(published_sidecar(view=view)), encoding="utf-8")
    dimension = acceptance_report.check_renders(tmp_path, 2, acceptance_report.SIDECAR_REQUIRED)
    assert dimension.passed, dimension.detail
    assert "2 predate the render-category contract" in dimension.measured


def test_a_sidecar_carrying_some_category_labels_but_not_all_is_incomplete(tmp_path: Path) -> None:
    from programs import acceptance_report

    partial = {**published_sidecar(), "render_category": "mission_physics"}
    (tmp_path / "approach.sidecar.json").write_text(json.dumps(partial), encoding="utf-8")
    dimension = acceptance_report.check_renders(tmp_path, 1, acceptance_report.SIDECAR_REQUIRED)
    assert not dimension.passed
    assert dimension.detail == ["approach.sidecar.json: missing gallery_fill_intensity,view_exposure_override"]
    labelled = {**published_sidecar(), **CATEGORY_LABELS}
    (tmp_path / "approach.sidecar.json").write_text(json.dumps(labelled), encoding="utf-8")
    dimension = acceptance_report.check_renders(tmp_path, 1, acceptance_report.SIDECAR_REQUIRED)
    assert dimension.passed and "predate" not in dimension.measured


def test_a_real_sidecar_is_refused_for_mission_export_unless_labelled_and_lit_as_mission() -> None:
    with pytest.raises(ValueError, match="render_category"):
        validate_mission_physics_sidecar(published_sidecar())
    labelled = {**published_sidecar(), **CATEGORY_LABELS}
    validate_mission_physics_sidecar(labelled)
    with pytest.raises(ValueError, match="gallery fill"):
        validate_mission_physics_sidecar({**labelled, "gallery_fill_intensity": 0.1})


def test_a_mission_sample_under_a_non_mission_preset_is_refused_whatever_its_set_is_called() -> None:
    presets = yaml.safe_load((ROOT / "config/targets/jwst/lighting_presets.yaml").read_text(encoding="utf-8"))
    labelled = {**published_sidecar(), **CATEGORY_LABELS}
    validate_mission_physics_sidecar(labelled, presets)
    with pytest.raises(ValueError, match="grazing_relief"):
        validate_mission_physics_sidecar({**published_sidecar("grazing_relief"), **CATEGORY_LABELS}, presets)
    renamed = copy.deepcopy(presets)
    renamed["presentation_presets"]["per_view_sun_variants"]["variant_set"] = "validationLighting"
    with pytest.raises(ValueError, match="presentation preset 'per_view_sun_variants'"):
        validate_mission_physics_sidecar({**labelled, "variant": {"set": "validationLighting", "selection": "approach"}}, renamed)
    validate_mission_physics_sidecar({**labelled, "variant": {"set": "lighting", "selection": "grazing_relief"}})
