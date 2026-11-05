"""Surface thermal state files round-trip on a published release's own faces and refuse an npz that is not the one their record names; the Henninger reader takes the rows it names from the sealed report."""

from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import pytest

from dtlib import coatings
from dtlib import surface_thermal as st

ROMAN = Path("/data/shared/assets/digital_twin/roman_inspect_scene/versions/v5/roman_inspect_scene_v5.usda")
HENNINGER = Path("/data/groups/digital_twin/records/runs/semantics_zones_anomalies/damage_sources_v1__20261025T141654Z__apmc5__c586d3/attempt/outputs/raw/henninger_1984.pdf")


def readable(path: Path) -> bool:
    """Whether this account can read the file; a record another group's account cannot traverse counts as absent."""
    try:
        return path.is_file() and os.access(path, os.R_OK)
    except PermissionError:
        return False


@pytest.mark.skipif(not readable(ROMAN), reason="roman_inspect_scene v5 is not readable by this account")
def test_state_round_trips_and_refuses_a_changed_npz(tmp_path: Path) -> None:
    faces = st.scene_faces(ROMAN, ["/World/SolarArraySunShield"])
    n = len(faces["tris"])
    assert n > 0 and set(faces["material"]) <= {"solar_cells", "black_paint", "amber_kapton", "silver_mli", "white_radiator"}
    state = {"tris": faces["tris"], "temperature_front_k": np.full(n, np.nan), "temperature_back_k": np.full(n, np.nan), "emittance_front": np.ones(n), "emittance_back": np.ones(n), "body": np.zeros(n, dtype=np.int16)}
    record = st.write_state(tmp_path / "roman", state, {"target": "Roman"})
    loaded = st.load_state(tmp_path / "roman")
    assert loaded["record"]["state_npz"]["sha256"] == record["state_npz"]["sha256"]
    assert np.allclose(loaded["state"]["tris"], faces["tris"].astype(np.float32))
    assert loaded["record"]["summary"]["known_triangles"] == 0
    other = dict(state, temperature_front_k=np.full(n, 100.0))
    st.write_state(tmp_path / "other", other, {"target": "Roman"})
    (tmp_path / "roman" / "state.npz").write_bytes((tmp_path / "other" / "state.npz").read_bytes())
    with pytest.raises(ValueError, match="sha256"):
        st.load_state(tmp_path / "roman")


@pytest.mark.skipif(not readable(HENNINGER), reason="the sealed sources record is not readable by this account")
def test_henninger_reader_takes_the_named_rows() -> None:
    tables = coatings.tables(HENNINGER, {"vapor_deposited": {"start": r"VAPOR-DEPOSITED\s+COATINGS", "stop": r"Thickness|^\s*\d+\s*$"}})
    vd = tables["vapor_deposited"].set_index("item")
    assert (vd.loc["Aluminum", "alpha_s"], vd.loc["Aluminum", "epsilon_n"]) == (0.08, 0.02)
    assert (vd.loc["Silver", "alpha_s"], vd.loc["Silver", "epsilon_n"]) == (0.04, 0.02)


def test_band_radiance_is_zero_where_unknown() -> None:
    out = st.band_radiance(np.array([np.nan, 300.0]), (8e-6, 14e-6), 64)
    assert out[0] == 0.0 and out[1] > 0.0


def test_sealed_cavity_is_the_group_whose_rays_never_leave() -> None:
    from types import SimpleNamespace

    import scipy.sparse as sps

    from dtlib import thermal_surface as ts

    # columns: five nodes, the occluder bin, escaped, unresolved; nodes 0 and 1 trade every ray, node 2 sends into them, nodes 3 and 4 lose through 4
    rows = [0, 1, 2, 2, 3, 4, 4]
    cols = [1, 0, 0, 6, 4, 3, 6]
    vals = [1.0, 1.0, 0.25, 0.75, 1.0, 0.5, 0.5]
    frac = sps.csr_matrix((vals, (rows, cols)), shape=(5, 8))
    assert ts.SurfaceNetwork.sealed_cavities(SimpleNamespace(n_node=5), frac).tolist() == [0, 1]
