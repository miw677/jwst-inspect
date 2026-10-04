"""Frozen Solar source integrity and existing model provenance, without starting Isaac or SPICE."""
from types import SimpleNamespace

import pytest

from interface.group1 import group1_solar_dynamics as solar


def test_default_dynamics_rejects_tampered_snapshot_before_import(monkeypatch):
    def reject(component):
        assert component == "solar"
        raise RuntimeError("Frozen Solar input changed")

    monkeypatch.setattr(solar, "verify_runtime_assets", reject)
    monkeypatch.setattr(solar, "runtime_asset_path", lambda name: pytest.fail("must verify before resolve"))
    monkeypatch.setattr(solar.importlib, "import_module", lambda name: pytest.fail("must verify before import"))
    with pytest.raises(RuntimeError, match="Frozen Solar input changed"):
        solar.SolarDynamics(SimpleNamespace(), SimpleNamespace(), [[-1, -1, -1], [1, 1, 1]])


@pytest.mark.parametrize(("source", "expected"), [
    ("/data/shared/assets/digital_twin/solar_system_observatory/versions/v3/package/config/observatory/observatory.json",
     "package/config/observatory/observatory.json"),
    ("/data/shared/raw/solar_ephemeris/de440.bsp", "/data/shared/raw/solar_ephemeris/de440.bsp"),
])
def test_relocation_keeps_original_scientific_identity(monkeypatch, tmp_path, source, expected):
    model = solar.SolarDynamics.__new__(solar.SolarDynamics)
    model._pinned = True
    model.source_hashes = {}
    copied = tmp_path / "retained_input"
    # Rewritten path-bearing config has different stored bytes, but unchanged scientific provenance.
    record = {"source": source, "source_sha256": "original-input-digest", "sha256": "relocated-bytes-digest"}
    monkeypatch.setattr(solar, "runtime_asset_record", lambda path: record if path == copied else pytest.fail())
    model._verify(copied, tmp_path, {})
    assert model.source_hashes == {expected: "original-input-digest"}


def test_unlisted_kernel_cannot_enter_frozen_source_contract(monkeypatch, tmp_path):
    model = solar.SolarDynamics.__new__(solar.SolarDynamics)
    model._pinned = True
    model.source_hashes = {}

    def reject(path):
        raise ValueError("Unlisted runtime asset")

    monkeypatch.setattr(solar, "runtime_asset_record", reject)
    with pytest.raises(ValueError, match="Unlisted runtime asset"):
        model._verify(tmp_path / "outside.bsp", tmp_path, {})
    assert model.source_hashes == {}


@pytest.mark.parametrize("name", ["OBS_PACKAGE_ROOT", "OBS_CONFIG_DIR", "OBS_KERNEL_ROOT", "OBS_INPUT_ROOT_HORIZONS"])
def test_upstream_path_overrides_do_not_bypass_frozen_inputs(monkeypatch, tmp_path, name):
    monkeypatch.setenv(name, str(tmp_path / "upstream"))
    with pytest.raises(ValueError, match=name):
        solar._verify_pinned_overrides(tmp_path / "snapshot")


def test_frozen_path_overrides_and_numeric_tuning_remain_valid(monkeypatch, tmp_path):
    monkeypatch.setenv("OBS_PACKAGE_ROOT", str(tmp_path / "package"))
    monkeypatch.setenv("OBS_CONFIG_DIR", str(tmp_path / "package/config/observatory"))
    monkeypatch.setenv("OBS_KERNEL_ROOT", "attempt")
    monkeypatch.setenv("OBS_INPUT_ROOT_HORIZONS", "attempt")
    monkeypatch.setenv("OBS_EARTH_GRAVITY_DEGREE", "30")
    solar._verify_pinned_overrides(tmp_path)


def test_loaded_upstream_helper_cannot_mix_with_frozen_modules(monkeypatch, tmp_path):
    monkeypatch.setitem(solar.sys.modules, "observatory.common", SimpleNamespace(__file__=tmp_path / "old/common.py"))
    with pytest.raises(ValueError, match="Another observatory package"):
        solar._verify_observatory_modules(tmp_path / "snapshot/package/src")
