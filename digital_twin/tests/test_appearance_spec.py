"""Appearance specification: both targets validate, every class the rebuild labels resolves to a family, colours integrate from the raw measured tables, and broken specifications are refused."""

from __future__ import annotations

import copy
from pathlib import Path

import pytest
import yaml

from dtlib import appearance_spec as asp
from dtlib import spectral, thinfilm

ROOT = Path(__file__).resolve().parents[1]
TABLES = Path("/data/shared/raw/env_lighting/optical_constants")
TARGETS = ("jwst", "roman")


def defaults(_name: str, default: object, _cast: object = None) -> object:
    """The documented default of every knob, the value a run resolves when no override is set."""
    return default


def spec_for(target: str) -> dict:
    return asp.load(ROOT / "config" / "targets" / target / "appearance_spec.yaml")


@pytest.mark.parametrize("target", TARGETS)
def test_spec_validates_and_every_taxonomy_class_resolves(target: str) -> None:
    spec = spec_for(target)
    lookup = asp.bindings(spec)
    taxonomy = yaml.safe_load((ROOT / "config" / "targets" / target / "taxonomy.yaml").read_text(encoding="utf-8"))
    classes = {entry["name"] for entry in taxonomy["classes"]} if isinstance(taxonomy.get("classes"), list) else set(taxonomy.get("classes", {}))
    labelled = {name for name in classes if name not in ("inspector_body", "BACKGROUND", "UNLABELLED")}
    missing = sorted(name for name in labelled if not asp.family_for(lookup, name, "an-unknown-group"))
    assert not missing, f"{target}: classes without a default family: {missing}"


@pytest.mark.parametrize("target", TARGETS)
def test_family_colours_integrate_from_raw_tables(target: str) -> None:
    spec = spec_for(target)
    cmf = spectral.load_cmf(ROOT / "data/cie/CIE_xyz_1931_2deg.csv")
    illuminant = spectral.load_illuminant(ROOT / "data/cie/CIE_std_illum_D65.csv")
    grid = thinfilm.integration_grid(cmf, illuminant)
    for family in asp.resolve(spec, defaults):
        colour = asp.family_colour(family, grid, TABLES, cmf, illuminant)
        if family.optics == "colour_map":
            assert colour["rgb_linear"] is None
            continue
        assert all(0.0 <= v <= 1.0 for v in colour["rgb_linear"]), family.name


def test_overcoated_gold_is_warmer_than_bare_gold() -> None:
    spec = spec_for("jwst")
    families = {f.name: f for f in asp.resolve(spec, defaults)}
    cmf = spectral.load_cmf(ROOT / "data/cie/CIE_xyz_1931_2deg.csv")
    illuminant = spectral.load_illuminant(ROOT / "data/cie/CIE_std_illum_D65.csv")
    grid = thinfilm.integration_grid(cmf, illuminant)
    coated = asp.family_colour(families["gold_overcoated"], grid, TABLES, cmf, illuminant)["rgb_linear"]
    bare = copy.deepcopy(families["gold_overcoated"])
    bare.parameters["film_thickness_nm"] = 0.0
    uncoated = asp.family_colour(bare, grid, TABLES, cmf, illuminant)["rgb_linear"]
    assert coated[2] < uncoated[2], "a silica overcoat on gold absorbs blue relative to bare gold"


def test_broken_specifications_are_refused() -> None:
    spec = yaml.safe_load((ROOT / "config/targets/jwst/appearance_spec.yaml").read_text(encoding="utf-8"))
    no_basis = copy.deepcopy(spec)
    no_basis["families"]["gold_overcoated"]["roughness"].pop("basis")
    assert any("basis" in p for p in asp.validate(no_basis))
    unknown_family = copy.deepcopy(spec)
    unknown_family["bindings"].append({"class": "star_tracker", "groups": ["x"], "family": "no_such_family"})
    assert any("no_such_family" in p for p in asp.validate(unknown_family))
    duplicate = copy.deepcopy(spec)
    duplicate["bindings"].append({"class": "star_tracker", "groups": ["*"], "family": "white_paint"})
    assert any("assigned twice" in p for p in asp.validate(duplicate))
    out_of_range = copy.deepcopy(spec)
    out_of_range["families"]["black_paint"]["reflectance"]["value"] = 0.5
    assert any("outside its range" in p for p in asp.validate(out_of_range))
    missing_source = copy.deepcopy(spec)
    missing_source["sources"]["photo_mirror"]["path"] = "/data/shared/raw/telescope_photos/jwst/absent.jpg"
    assert any("does not exist" in p for p in asp.validate(missing_source))


@pytest.mark.parametrize("target", ["jwst", "roman"])
def test_no_uncoated_family_carries_the_tint_the_gate_refuses(target: str) -> None:
    from dtlib import appearance_audit

    audit = yaml.safe_load((ROOT / "config/experiments/appearance_audit_v1.yaml").read_text(encoding="utf-8"))["knobs"]
    low, high = float(audit["AUDIT_TINT_HUE_LOW_DEG"]["value"]), float(audit["AUDIT_TINT_HUE_HIGH_DEG"]["value"])
    floor = float(audit["AUDIT_TINT_SATURATION_MIN"]["value"])
    coated = set(str(audit["AUDIT_COATED_FAMILIES"]["value"]).split(","))
    cmf = spectral.load_cmf(ROOT / "data/cie/CIE_xyz_1931_2deg.csv")
    illuminant = spectral.load_illuminant(ROOT / "data/cie/CIE_std_illum_D65.csv")
    grid = thinfilm.integration_grid(cmf, illuminant)
    tinted = []
    for family in asp.resolve(spec_for(target), defaults):
        colour = asp.family_colour(family, grid, TABLES, cmf, illuminant)["rgb_linear"]
        hue, saturation = appearance_audit.colour_hue(colour)
        if colour is not None and family.name not in coated and low <= hue <= high and saturation >= floor:
            tinted.append(f"{family.name} hue {hue:.0f} saturation {saturation:.2f}")
    assert not tinted, tinted


def test_a_thick_cover_leaves_silver_neutral_where_a_thin_film_tints_it() -> None:
    from dtlib import appearance_audit

    families = {f.name: f for f in asp.resolve(spec_for("jwst"), defaults)}
    cmf = spectral.load_cmf(ROOT / "data/cie/CIE_xyz_1931_2deg.csv")
    illuminant = spectral.load_illuminant(ROOT / "data/cie/CIE_std_illum_D65.csv")
    grid = thinfilm.integration_grid(cmf, illuminant)
    covered = families["second_surface_mirror"]
    thin = copy.deepcopy(covered)
    thin.optics = "overcoated_metal"
    thin.parameters = {"metal_table": covered.parameters["metal_table"], "film_table": covered.parameters["cover_table"], "film_thickness_nm": 100.0}
    audit = yaml.safe_load((ROOT / "config/experiments/appearance_audit_v1.yaml").read_text(encoding="utf-8"))["knobs"]
    low, high = float(audit["AUDIT_TINT_HUE_LOW_DEG"]["value"]), float(audit["AUDIT_TINT_HUE_HIGH_DEG"]["value"])
    floor = float(audit["AUDIT_TINT_SATURATION_MIN"]["value"])

    def refused(colour: tuple[float, float, float]) -> bool:
        hue, saturation = appearance_audit.colour_hue(colour)
        return low <= hue <= high and saturation >= floor

    covered_rgb = asp.family_colour(covered, grid, TABLES, cmf, illuminant)["rgb_linear"]
    thin_rgb = asp.family_colour(thin, grid, TABLES, cmf, illuminant)["rgb_linear"]
    assert refused(thin_rgb) and not refused(covered_rgb), (thin_rgb, covered_rgb)
    # the covered silver stays within two percent across the channels
    assert max(covered_rgb) - min(covered_rgb) < 0.02
