"""Published ephemeris integrity and interpolation, without USD or workstation assets."""
import hashlib
import json
from datetime import datetime

import numpy as np
import pytest

from interface.group1.group1_solar_system import BODY_PATHS, SolarReferencePaths


def make_reference(tmp_path):
    epoch = (datetime(2026, 9, 19) - datetime(2000, 1, 1, 12)).total_seconds()
    time = epoch + np.array([-100., 0., 100000.])
    data = {'et': time}
    for index, name in enumerate((*BODY_PATHS, 'JWST', 'Roman')):
        data[name] = np.column_stack((1.5e11 + index * 1e9 + time - epoch,
                                     index * 1e8 + 2 * (time - epoch), np.full(3, index * 1e7)))
    data['JWST_et'] = time.copy()
    data['Roman_et'] = time.copy()
    np.savez(tmp_path / 'paths.npz', **data)
    meta = {'schema': 'observatory-reference-paths-v2', 'frame': 'SSB ECLIPJ2000', 'path': 'paths.npz',
            'sha256': hashlib.sha256((tmp_path / 'paths.npz').read_bytes()).hexdigest()}
    path = tmp_path / 'reference.json'
    path.write_text(json.dumps(meta))
    return path, data


def test_ephemeris_interpolation_and_no_extrapolation(tmp_path):
    path, data = make_reference(tmp_path)
    reference = SolarReferencePaths(path)
    middle = (data['et'][0] + data['et'][1]) / 2
    np.testing.assert_allclose(reference.position('Earth', middle), data['Earth'][:2].mean(axis=0))
    for time in (data['et'][0] - 1, data['et'][-1] + 1, np.nan):
        with pytest.raises(ValueError, match='ephemeris'):
            reference.position('JWST', time)


def test_ephemeris_rejects_tampered_arrays_and_wrong_frame(tmp_path):
    path, _ = make_reference(tmp_path)
    meta = json.loads(path.read_text())
    meta['frame'] = 'unknown'
    path.write_text(json.dumps(meta))
    with pytest.raises(ValueError, match='contract'):
        SolarReferencePaths(path)
    meta['frame'] = 'SSB ECLIPJ2000'
    path.write_text(json.dumps(meta))
    with (tmp_path / 'paths.npz').open('ab') as stream:
        stream.write(b'changed')
    with pytest.raises(ValueError, match='checksum'):
        SolarReferencePaths(path)


def test_default_reference_verifies_owned_snapshot_before_reading_manifest(tmp_path, monkeypatch):
    from interface.group1 import group1_solar_system as solar

    path, data = make_reference(tmp_path)
    events = []
    monkeypatch.setattr(solar, "verify_runtime_assets", lambda component: events.append(("verify", component)))
    monkeypatch.setattr(solar, "runtime_asset_path", lambda name: events.append(("resolve", name)) or path)
    reference = SolarReferencePaths()
    assert events == [("verify", "solar"), ("resolve", "solar_reference")]
    np.testing.assert_array_equal(reference.data["Earth"], data["Earth"])


def test_changed_owned_manifest_is_rejected_before_trusting_its_checksum(tmp_path, monkeypatch):
    from interface.group1 import group1_solar_system as solar

    path, _ = make_reference(tmp_path)
    events = []

    def reject(component):
        events.append(component)
        raise RuntimeError("Frozen Solar manifest changed")

    monkeypatch.setattr(solar, "verify_runtime_assets", reject)
    monkeypatch.setattr(solar, "runtime_asset_path", lambda name: pytest.fail("manifest resolution must wait"))
    with pytest.raises(RuntimeError, match="Frozen Solar manifest changed"):
        SolarReferencePaths()
    # Explicit small fixtures remain supported independently of the workstation snapshot.
    SolarReferencePaths(path)
    assert events == ["solar"]
