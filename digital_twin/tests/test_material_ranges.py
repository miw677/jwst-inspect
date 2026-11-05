"""G1-05 material ranges: every family of both targets has a range, bounds contain the authored nominal inside the shader hard range, nominals read back from the release, broken specifications are refused, and draws reproduce under the project seed."""

from __future__ import annotations

import copy
from pathlib import Path

import pytest
import yaml

from dtlib import material_ranges as mr
from dtlib import spectral

ROOT = Path(__file__).resolve().parents[1]
TABLES = Path("/data/shared/raw/env_lighting/optical_constants")
BUNDLES = Path("/data/shared/assets/digital_twin")
TARGETS = ("jwst", "roman")


def load_target(target: str) -> tuple[dict, dict]:
    spec = mr.load(ROOT / "config" / "targets" / target / "material_ranges_v1.yaml")
    materials = yaml.safe_load((ROOT / spec["materials"]).read_text(encoding="utf-8"))
    return spec, materials


@pytest.fixture(scope="module")
def cie() -> tuple:
    return spectral.load_cmf(ROOT / "data/cie/CIE_xyz_1931_2deg.csv"), spectral.load_illuminant(ROOT / "data/cie/CIE_std_illum_D65.csv")


@pytest.mark.parametrize("target", TARGETS)
def test_every_family_resolves_and_validates_against_the_release(target: str, cie: tuple) -> None:
    spec, materials = load_target(target)
    resolved = mr.resolve(spec, materials, TABLES, environ={})
    families = {f["name"] for layer in materials["layers"].values() for f in layer["families"]}
    assert {p.family for p in resolved} == families
    assert mr.validate(spec, materials, resolved, TABLES, stage_path=Path(spec["release_stage"]), cmf=cie[0], illuminant=cie[1]) == []
    for item in resolved:
        if item.distribution == "log_uniform":
            assert 0.0 < item.lower <= item.nominal <= item.upper
            assert item.domain[1] is None or item.upper <= item.domain[1]


def test_the_rule_sets_the_bounds_and_clips_to_the_hard_range() -> None:
    spec, materials = load_target("jwst")
    by_key = {(p.family, p.parameter): p for p in mr.resolve(spec, materials, TABLES, environ={})}
    gold = by_key[("gold_mirror", "roughness")]
    assert (gold.lower, gold.upper) == pytest.approx((0.04, 0.16))
    truss = by_key[("truss_composite", "roughness")]
    assert truss.upper == 1.0 and any("clipped" in note for note in truss.notes)
    assert by_key[("aluminised_kapton", "roughness")].shader_input == "specular_reflection_roughness"
    assert by_key[("bus_surface", "roughness")].shader_input == "reflection_roughness_constant"
    assert by_key[("gold_mirror", "table")].candidates == ["Au_Babar", "Au_Johnson"]


def test_a_single_table_element_is_fixed_not_invented() -> None:
    spec, materials = load_target("roman")
    by_key = {(p.family, p.parameter): p for p in mr.resolve(spec, materials, TABLES, environ={})}
    for key in (("silver_mirror", "table"), ("solar_cell_silicon", "table")):
        assert by_key[key].fixed and by_key[key].endpoints() == []


def test_environment_overrides_move_the_spread_and_the_bounds() -> None:
    spec, materials = load_target("jwst")
    environ = {"DT_MATERIAL_ROUGHNESS_SPREAD": "1.5", "DT_BUS_ROUGHNESS_MAX": "0.6", "DT_MIRROR_TABLE_CANDIDATES": "Au_Johnson"}
    by_key = {(p.family, p.parameter): p for p in mr.resolve(spec, materials, TABLES, environ=environ)}
    assert by_key[("gold_mirror", "roughness")].upper == pytest.approx(0.12)
    bus = by_key[("bus_surface", "roughness")]
    assert bus.upper == pytest.approx(0.6) and bus.bound_source == "env"
    assert by_key[("gold_mirror", "table")].fixed


def test_a_measured_narrowing_replaces_the_rule_bound_and_says_why() -> None:
    spec, materials = load_target("jwst")
    narrowed = copy.deepcopy(spec)
    narrowed["families"]["bus_surface"]["narrowed"] = {"roughness": {"upper": 0.636, "reason": "upper endpoint clipped", "evidence": "run x"}, "table": {"exclude": ["Al_Mathewson"], "reason": "r", "evidence": "run x"}}
    by_key = {(p.family, p.parameter): p for p in mr.resolve(narrowed, materials, TABLES, environ={})}
    bus = by_key[("bus_surface", "roughness")]
    assert bus.upper == pytest.approx(0.636) and bus.bound_source == "measured_narrowing" and "run x" in bus.notes[-1]
    assert by_key[("bus_surface", "table")].candidates == ["Al_McPeak"] and by_key[("bus_surface", "table")].fixed
    assert mr.validate(narrowed, materials, list(by_key.values()), TABLES) == []


def test_a_family_without_a_range_is_refused() -> None:
    spec, materials = load_target("jwst")
    broken = copy.deepcopy(spec)
    del broken["families"]["bus_surface"]
    problems = mr.validate(broken, materials, mr.resolve(broken, materials, TABLES, environ={}), TABLES)
    assert any("bus_surface of the materials file has no range entry" in p for p in problems)


def test_a_rule_without_a_unit_or_a_recognised_basis_is_refused() -> None:
    spec, materials = load_target("jwst")
    broken = copy.deepcopy(spec)
    broken["rules"]["roughness"]["unit"] = ""
    broken["rules"]["table"]["basis"] = "guess"
    problems = mr.validate(broken, materials, mr.resolve(broken, materials, TABLES, environ={}), TABLES)
    assert any("rule roughness carries no unit" in p for p in problems)
    assert any("rule table basis 'guess'" in p for p in problems)


def test_bounds_that_exclude_the_nominal_or_leave_the_hard_range_are_refused() -> None:
    spec, materials = load_target("jwst")
    resolved = mr.resolve(spec, materials, TABLES, environ={"DT_GOLD_ROUGHNESS_MIN": "0.1", "DT_TRUSS_ROUGHNESS_MAX": "1.2"})
    problems = mr.validate(spec, materials, resolved, TABLES)
    assert any("gold_mirror.roughness bounds" in p and "do not contain the nominal" in p for p in problems)
    assert any("truss_composite.roughness bounds" in p and "leave the shader hard range" in p for p in problems)


def test_a_spec_for_another_target_or_a_foreign_family_is_refused() -> None:
    spec, materials = load_target("jwst")
    broken = copy.deepcopy(spec)
    broken["target"] = "roman"
    broken["families"]["silver_mirror"] = {"parameters": ["roughness"]}
    problems = mr.validate(broken, materials, mr.resolve(broken, materials, TABLES, environ={}), TABLES)
    assert any("does not own the materials file" in p for p in problems)
    assert any("range family silver_mirror is not a family of the materials file" in p for p in problems)


def test_a_nominal_the_release_did_not_author_is_refused() -> None:
    spec, materials = load_target("jwst")
    resolved = mr.resolve(spec, materials, TABLES, environ={"DT_BUS_ROUGHNESS": "0.3"})
    problems = mr.validate(spec, materials, resolved, TABLES, stage_path=Path(spec["release_stage"]))
    assert any("bus_surface.roughness nominal 0.3 differs from the release value" in p for p in problems)


def test_draws_reproduce_stay_in_range_and_differ_between_targets() -> None:
    draws = {}
    for target in TARGETS:
        spec, materials = load_target(target)
        resolved = mr.resolve(spec, materials, TABLES, environ={})
        first = [mr.sample(resolved, 50, episode) for episode in range(64)]
        assert first == [mr.sample(resolved, 50, episode) for episode in range(64)]
        assert first[0] != first[1]
        for draw in first:
            for item in resolved:
                value = draw[f"{target}.{item.family}.{item.parameter}"]
                if item.distribution == "uniform_discrete":
                    assert value in item.candidates
                else:
                    assert item.lower <= value <= item.upper
        draws[target] = first[0]
    assert draws["jwst"]["jwst.gold_mirror.roughness"] != draws["roman"]["roman.silver_mirror.roughness"]


def test_each_draw_is_independent_of_order_and_of_the_other_parameters() -> None:
    spec, materials = load_target("jwst")
    resolved = mr.resolve(spec, materials, TABLES, environ={})
    base = [mr.sample(resolved, 50, episode) for episode in range(8)]
    assert base == [mr.sample(list(reversed(resolved)), 50, episode) for episode in range(8)]
    # holding one factor still for an ablation leaves every other draw where it was
    held = mr.resolve(spec, materials, TABLES, environ={"DT_GOLD_ROUGHNESS_MIN": "0.08", "DT_GOLD_ROUGHNESS_MAX": "0.08"})
    for episode, draw in enumerate(base):
        again = mr.sample(held, 50, episode)
        assert again["jwst.gold_mirror.roughness"] == 0.08
        assert {k: v for k, v in again.items() if k != "jwst.gold_mirror.roughness"} == {k: v for k, v in draw.items() if k != "jwst.gold_mirror.roughness"}
    # resolving both targets into one list changes no target's draws
    roman_spec, roman_materials = load_target("roman")
    both = resolved + mr.resolve(roman_spec, roman_materials, TABLES, environ={})
    for episode, draw in enumerate(base):
        assert {k: v for k, v in mr.sample(both, 50, episode).items() if k.startswith("jwst.")} == draw


def test_a_bound_beyond_the_shader_soft_range_is_kept_and_reported() -> None:
    spec, materials = load_target("jwst")
    by_key = {(p.family, p.parameter): p for p in mr.resolve(spec, materials, TABLES, environ={})}
    strength = by_key[("aluminised_kapton", "normal_strength")]
    assert strength.upper == pytest.approx(2.0)
    assert any("above the shader soft range 1" in note for note in strength.notes)
    assert not any("soft range" in note for note in by_key[("gold_mirror", "roughness")].notes)


def test_a_table_draw_becomes_the_colour_of_its_measured_table(cie: tuple) -> None:
    spec, materials = load_target("jwst")
    gold = next(p for p in mr.resolve(spec, materials, TABLES, environ={}) if p.family == "gold_mirror" and p.parameter == "table")
    item = mr.override(gold, "Au_Babar", TABLES, cie[0], cie[1])
    assert item.name == "diffuse_color_constant"
    assert tuple(round(v, 5) for v in item.value) == (1.0, 0.77337, 0.30721)


def test_contract_v1_1_carries_the_ranges_as_randomized_entries_and_leaves_v1_valid() -> None:
    from dtlib import mission_contract as mc

    v1_1 = mc.load(ROOT / "interface" / "v2" / "mission_contract_v1_1.yaml")
    # v1.1 is superseded (v1.2, v1.3), so the sources that moved after it froze are recorded, not counted; test_frozen_contracts validates the newest against its sources
    report = mc.validate(v1_1, ROOT, sources=False)
    assert report["problems"] == [] and report["verdict"]["instantiable"] == report["verdict"]["scenarios"]
    randomized = [q for q in v1_1["quantities"] if q["classification"] == "randomized"]
    assert {q["source"].split("#")[0] for q in randomized} == {f"config/targets/{t}/material_ranges_v1.yaml" for t in TARGETS}
    rows = {r["process"]: r for r in v1_1["fidelity_register"]}
    assert rows["surface roughness and detail"]["classification"] == "randomized"
    assert rows["measured table selection"]["classification"] == "randomized"
    assert v1_1["supersedes"] == "interface/v2/mission_contract_v1.yaml"
    assert mc.validate(mc.load(ROOT / "interface" / "v2" / "mission_contract_v1.yaml"), ROOT, sources=False)["problems"] == []


@pytest.mark.skipif(not (BUNDLES / "group1_handoff_20260925_r8" / "materials").is_dir(), reason="the published handoff bundles are not readable here")
def test_an_adopted_record_narrows_only_the_specification_it_was_measured_on(tmp_path: Path) -> None:
    import json

    spec_path = ROOT / "config" / "targets" / "roman" / "material_ranges_v1.yaml"
    spec, materials = load_target("roman")

    def cell(ranges: dict):
        return next(p for p in mr.resolve(ranges, materials, TABLES, environ={}) if p.family == "solar_cell_silicon" and p.parameter == "roughness")

    withdrawn = BUNDLES / "group1_handoff_20260925_r7" / "materials" / "adopted_ranges_roman.json"
    narrowed = cell(mr.apply_adopted(spec, spec_path, withdrawn))
    assert narrowed.lower == 0.3 and narrowed.bound_source == "measured_narrowing"
    current = cell(mr.apply_adopted(spec, spec_path, BUNDLES / "group1_handoff_20260925_r8" / "materials" / "adopted_ranges_roman.json"))
    assert current.lower == cell(spec).lower and current.bound_source != "measured_narrowing"
    assert "narrowed" not in spec["families"]["solar_cell_silicon"]
    jwst_spec, _ = load_target("jwst")
    with pytest.raises(ValueError, match="refused"):
        mr.apply_adopted(jwst_spec, ROOT / "config" / "targets" / "jwst" / "material_ranges_v1.yaml", BUNDLES / "group1_handoff_20260925_r5" / "materials" / "adopted_ranges_jwst.json")
    record = json.loads(withdrawn.read_text(encoding="utf-8"))
    for change in ({"target": "jwst"}, {"problems": ["x"]}, {"narrowed": {"no_such_family": {}}}):
        edited = tmp_path / "edited.json"
        edited.write_text(json.dumps({**record, **change}), encoding="utf-8")
        with pytest.raises(ValueError, match="refused"):
            mr.apply_adopted(spec, spec_path, edited)


def test_the_command_line_reports_zero_problems_for_both_targets(capsys: pytest.CaptureFixture) -> None:
    for target in TARGETS:
        assert mr.main(["--spec", f"config/targets/{target}/material_ranges_v1.yaml", "--root", str(ROOT), "--tables-dir", str(TABLES)]) == 0
    assert capsys.readouterr().out.count("problems=0") == 2
