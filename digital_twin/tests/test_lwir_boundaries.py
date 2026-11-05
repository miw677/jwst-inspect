"""The assembler's LWIR rebuild takes a combined run's recorded boundaries only when they are the bracket end and prims the run's case names."""

from __future__ import annotations

import hashlib
from pathlib import Path

import pytest

from dtlib import lwir_scene

PACKAGE_ROOT = Path(__file__).resolve().parents[1]
THERMAL_CONFIG = PACKAGE_ROOT / "config/thermal/sunshield_thermal_v1.yaml"
BRACKET = "bus_eps,cold_eps,bus_k,cold_k\n0.02,0.02,270.0,0.0\n1.0,1.0,300.0,55.0\n"


def cp3_root(tmp_path: Path) -> Path:
    tables = tmp_path / "outputs/tables"
    tables.mkdir(parents=True)
    (tables / "bracket.csv").write_text(BRACKET, encoding="utf-8")
    return tmp_path


def case(root: Path, name: str, **override) -> dict:
    doc = {"case": name, "bracket_sha256": hashlib.sha256((root / "outputs/tables/bracket.csv").read_bytes()).hexdigest(),
           "boundaries": {"spacecraft_bus": {"prims": ["/World/Bus", "/World/Propulsion", "/World/StarTracker"], "slot": 3, "temperature_k": 300.0 if name == "high" else 270.0, "emittance": 1.0 if name == "high" else 0.02},
                          "telescope_side": {"prims": ["/World/PrimaryMirror", "/World/MirrorBackplane", "/World/SecondaryMirror", "/World/ISIM", "/World/StrayLightBaffle"], "slot": 4,
                                             "temperature_k": 55.0 if name == "high" else 0.0, "emittance": 1.0 if name == "high" else 0.02}}}
    return {**doc, **override}


@pytest.mark.parametrize("name", ["high", "low"])
def test_recorded_ends_are_accepted(tmp_path: Path, name: str) -> None:
    root = cp3_root(tmp_path)
    got = lwir_scene.recorded_boundaries(case(root, name), root, THERMAL_CONFIG)
    assert got == case(root, name)["boundaries"]


def test_a_run_without_boundaries_rebuilds_unsourced(tmp_path: Path) -> None:
    assert lwir_scene.recorded_boundaries({"case": "none", "boundaries": {}}, cp3_root(tmp_path), THERMAL_CONFIG) == {}


def test_a_temperature_off_the_bracket_end_is_refused(tmp_path: Path) -> None:
    root = cp3_root(tmp_path)
    doc = case(root, "high")
    doc["boundaries"]["telescope_side"]["temperature_k"] = 40.0
    with pytest.raises(RuntimeError, match="bracket end gives"):
        lwir_scene.recorded_boundaries(doc, root, THERMAL_CONFIG)


def test_a_different_bracket_is_refused(tmp_path: Path) -> None:
    root = cp3_root(tmp_path)
    with pytest.raises(RuntimeError, match="bracket sha256"):
        lwir_scene.recorded_boundaries(case(root, "high", bracket_sha256="0" * 64), root, THERMAL_CONFIG)
