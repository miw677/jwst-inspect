"""Complete surface thermal states: the v2 state refuses a visible side without a temperature and keeps v1 readable, the Kauder reader takes its decoded rows with their range ends, the case rule pairs the range ends, the coated copies of JWST v4 find their CP3 cells, and the solver's grouping rules hold."""

from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from dtlib import coatings
from dtlib import surface_model as sm
from dtlib import surface_thermal as st
from dtlib import thermal_surface as ts

ROMAN = Path("/data/shared/assets/digital_twin/roman_inspect_scene/versions/v5/roman_inspect_scene_v5.usda")
JWST = Path("/data/shared/assets/digital_twin/jwst_inspect_scene/versions/v4/jwst_inspect_scene_v4.usda")
CP3 = Path("/data/groups/digital_twin/records/runs/semantics_zones_anomalies/sunshield_thermal_v1__20261004T151653Z__apmc5__1c0ee1/attempt")
KAUDER = Path(os.environ.get("DT_TEST_KAUDER_PDF", "/data/groups/digital_twin/records/runs/semantics_zones_anomalies/surface_thermal_states_v2__20261104T000456Z__apmc5__176f02/attempt/outputs/raw/kauder_2005.pdf"))
KAUDER_TABLES = {"metals": {"start": r"4\.5 Metals and Conversion Coatings\s*$", "stop": r"^\s*44\s*$"}, "composite": {"start": r"4\.8 Composite Coatings\s*$", "stop": r"^\s*47\s*$"}}


def readable(path: Path) -> bool:
    """Whether this account can read the file; a record another group's account cannot traverse counts as absent."""
    try:
        return path.is_file() and os.access(path, os.R_OK)
    except PermissionError:
        return False


def v2_state(faces: dict) -> dict:
    """A v2 state on real faces with every side solved at one temperature, its bracket around it."""
    n = len(faces["tris"])
    t = np.full(n, 280.0)
    return {"tris": faces["tris"], "temperature_front_k": t, "temperature_back_k": t.copy(), "emittance_front": np.ones(n), "emittance_back": np.ones(n), "body": np.zeros(n, dtype=np.int16),
            "temperature_front_low_k": t - 10, "temperature_front_high_k": t + 10, "temperature_back_low_k": t - 10, "temperature_back_high_k": t + 10,
            "source_front": np.full(n, 6, dtype=np.int8), "source_back": np.full(n, 6, dtype=np.int8), "prim": np.zeros(n, dtype=np.int32)}


@pytest.mark.skipif(not readable(ROMAN), reason="roman_inspect_scene v5 is not readable by this account")
def test_v2_state_round_trips_and_refuses_a_visible_side_without_a_temperature(tmp_path: Path) -> None:
    faces = st.scene_faces(ROMAN, ["/World/SolarArraySunShield"])
    state = v2_state(faces)
    record = st.write_state(tmp_path / "roman", state, {"target": "Roman"})
    assert record["schema"] == st.SCHEMA and record["summary"]["visible_side_area_without_temperature_m2"] == 0.0
    loaded = st.load_state(tmp_path / "roman")
    assert set(loaded["state"]) == set(st.FIELDS_V2) and loaded["state"]["source_front"].dtype == np.int8
    gap = dict(state, temperature_back_k=np.where(np.arange(len(state["tris"])) == 0, np.nan, state["temperature_back_k"]))
    with pytest.raises(ValueError, match="visible back sides"):
        st.write_state(tmp_path / "gap", gap, {"target": "Roman"})
    # the same side is accepted once its code says no camera outside sees it, and its bracket is then empty too
    code = state["source_back"].copy()
    code[0] = 0
    exempt = dict(gap, source_back=code, temperature_back_low_k=np.where(code == 0, np.nan, state["temperature_back_low_k"]), temperature_back_high_k=np.where(code == 0, np.nan, state["temperature_back_high_k"]))
    rec = st.write_state(tmp_path / "exempt", exempt, {"target": "Roman"})
    assert rec["summary"]["exempt_side_area_m2"]["exempt_closed_interior"] > 0
    outside = dict(state, temperature_front_high_k=state["temperature_front_k"] - 1.0)
    with pytest.raises(ValueError, match="outside their bracket"):
        st.write_state(tmp_path / "outside", outside, {"target": "Roman"})


@pytest.mark.skipif(not readable(ROMAN), reason="roman_inspect_scene v5 is not readable by this account")
def test_v1_states_stay_readable(tmp_path: Path) -> None:
    faces = st.scene_faces(ROMAN, ["/World/SolarArraySunShield"])
    n = len(faces["tris"])
    st.write_state(tmp_path / "v1", {"tris": faces["tris"], "temperature_front_k": np.full(n, 280.0), "temperature_back_k": np.full(n, 280.0), "emittance_front": np.ones(n), "emittance_back": np.ones(n),
                                     "body": np.zeros(n, dtype=np.int16)}, {"target": "Roman"})
    loaded = st.load_state(tmp_path / "v1")
    assert loaded["record"]["schema"] == st.SCHEMA_V1 and set(loaded["state"]) == set(st.FIELDS)


@pytest.mark.skipif(not readable(KAUDER), reason="the Kauder 2005 download is not readable by this account")
def test_kauder_reader_decodes_rows_parents_and_ranges() -> None:
    tables = coatings.read_tables(KAUDER, KAUDER_TABLES, "kauder", 29)
    metals = tables["metals"].set_index("item")
    assert (metals.loc["Buffed Aluminum", "alpha_lo"], metals.loc["Buffed Aluminum", "eps_lo"]) == (0.16, 0.03)
    assert (metals.loc["Alodine Beryllium", "alpha_lo"], metals.loc["Alodine Beryllium", "alpha_hi"], metals.loc["Alodine Beryllium", "eps_hi"]) == (0.68, 0.76, 0.15)
    assert (metals.loc["Black Nickel/ZK60Mg", "eps_lo"], metals.loc["Black Nickel/ZK60Mg", "eps_hi"]) == (0.56, 0.61)
    assert metals.loc["Beryllium / Lathe finish", "epsilon_n"] == 0.05
    assert "Alzac A-5" not in metals.index
    comp = tables["composite"].set_index("item")
    assert (comp.loc["M55J/954-3", "alpha_s"], comp.loc["M55J/954-3", "epsilon_n"]) == (0.92, 0.80)
    assert comp.loc["Helios Second Surface Mirror/Silver Backing / Initial", "epsilon_n"] == 0.79
    assert not any(i.startswith("M40") for i in comp.index)


def test_case_rule_pairs_the_range_ends() -> None:
    rows = pd.DataFrame([{"item": "a", "alpha_lo": 0.2, "alpha_hi": 0.4, "eps_lo": 0.1, "eps_hi": 0.2, "line": 1}, {"item": "b", "alpha_lo": 0.3, "alpha_hi": 0.3, "eps_lo": 0.6, "eps_hi": 0.6, "line": 2}])
    rows = rows.assign(alpha_s=(rows.alpha_lo + rows.alpha_hi) / 2, epsilon_n=(rows.eps_lo + rows.eps_hi) / 2, source="s", table="t")
    cases = sm.coating_cases(rows)
    assert (cases["cold"]["alpha_s"], cases["cold"]["epsilon_n"]) == (0.3, 0.6)
    assert (cases["hot"]["alpha_s"], cases["hot"]["epsilon_n"]) == (0.4, 0.1)
    assert cases["reference"]["item"] == "b"


@pytest.mark.skipif(not (readable(JWST) and readable(CP3 / "outputs/tables/reference_temperatures.parquet")), reason="JWST v4 or the CP3 record is not readable by this account")
def test_coated_copies_find_their_cp3_cells() -> None:
    sets = st.jwst_cp3_sets(JWST, CP3, Path("config/thermal/sunshield_thermal_v1.yaml"), 24, 0.125, log=lambda _: None)
    mem = sets["layer"] > 0
    assert sets["cell_check"]["patches"] == sets["cell_check"]["table_patches"]
    assert (sets["patch"][mem] >= 0).all() and (sets["distance_m"][mem & ~sets["exact"]] <= 0.125).all()
    for e in ("low", "reference", "high"):
        assert np.isfinite(sets["patch_k"][e]).all()
    assert (sets["patch_k"]["low"] <= sets["patch_k"]["reference"]).all() and (sets["patch_k"]["reference"] <= sets["patch_k"]["high"]).all()
    assert int((sets["band"] >= 0).sum()) == 62505


@pytest.mark.skipif(not readable(ROMAN), reason="roman_inspect_scene v5 is not readable by this account")
def test_edge_pairs_follow_shared_welded_edges() -> None:
    faces = st.scene_faces(ROMAN, ["/World/SecondarySupport"])
    pairs, consistent = ts.edge_pairs(faces["tris"], faces["owner"], 1e-6)
    assert len(pairs) and (faces["owner"][pairs[:, 0]] == faces["owner"][pairs[:, 1]]).all()
    t = faces["tris"]
    shared = [len({tuple(np.round(v, 6)) for v in t[a]} & {tuple(np.round(v, 6)) for v in t[b]}) for a, b in pairs[:200]]
    assert min(shared) >= 2
    assert consistent.mean() > 0.5


def test_lossless_groups_are_the_groups_whose_rays_never_leave() -> None:
    import scipy.sparse as sps

    # unknowns 0 and 1 absorb all each other's emission; 2 sends half into them and loses half; 3 and 4 trade all but a tenth, which escapes
    rows = [0, 1, 2, 2, 3, 4]
    cols = [1, 0, 0, 1, 4, 3]
    vals = [1.0, 1.0, 0.25, 0.25, 0.9, 1.0]
    wu = sps.csr_matrix((vals, (rows, cols)), shape=(5, 5))
    out = ts.SurfaceNetwork.lossless_groups(wu, np.ones(5), np.ones(5, dtype=bool))
    assert out.tolist() == [True, True, False, False, False]
