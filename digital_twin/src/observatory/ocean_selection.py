"""Pin accepted ocean observations without equating their dates to simulation time."""

import json
from pathlib import Path

import numpy as np

from .common import cache_contract, knob, sha256, utc
from .layout import materials_dir
from .ocean_material import model_parameters


def selection_path(root):
    return Path(root) / "outputs/ocean/material/selection.json"


def configuration():
    material = materials_dir() / "OceanSurface.mdl"
    return {
        "model_parameters": model_parameters(),
        "missing_mode": knob("OBS_OCEAN_MISSING_MODE", "reference_imagery"),
        "contract": cache_contract("ocean_selection"),
        "material": [{"name": material.name, "sha256": sha256(material)}],
    }


def _verified(row):
    from .inputs import relocated_digest

    path = Path(row["path"])
    if not path.is_absolute():
        raise ValueError(f"ocean selection source checksum changed: {path}")
    actual = sha256(path)
    # a text record that moved into a shared raw dataset carries rebound bytes; its provenance record names exactly which published digest they replace
    if actual != row["sha256"] and relocated_digest(path, row["sha256"]) != actual:
        raise ValueError(f"ocean selection source checksum changed: {path}")
    return path


def _sources(color_path, wind_path, prepared_path):
    color = json.loads(color_path.read_text())
    wind = json.loads(wind_path.read_text())
    prepared = json.loads(prepared_path.read_text())
    if any(record["status"] != "prepared" for record in (color, wind, prepared)):
        raise ValueError("ocean selection requires prepared source manifests")
    records = [
        {"path": str(color_path), "sha256": sha256(color_path)},
        {"path": str(wind_path), "sha256": sha256(wind_path)},
        {"path": str(prepared_path), "sha256": sha256(prepared_path)},
        {"path": color["source_manifest"], "sha256": color["identity"]["source_sha256"]},
        {"path": wind["source_manifest"], "sha256": wind["identity"]["source_sha256"]},
        {"path": prepared["texture"], "sha256": prepared["texture_sha256"]},
    ]
    records.extend({"path": row["path"], "sha256": row["sha256"]} for row in color["artifacts"])
    contract = color.get("source_contract") or json.loads(Path(color["source_manifest"]).read_text())
    records.extend({"path": row["source"]["path"], "sha256": row["source"]["sha256"]} for row in contract["records"])
    blocks = {row["source"]["sha256"]: row for row in wind["blocks"]}
    for digest in set(prepared["source_blocks"]):
        if digest not in blocks:
            raise ValueError("prepared wind refers to an absent retained source block")
        block = blocks[digest]
        records.extend({"path": row["path"], "sha256": row["sha256"]} for row in (block, block["source"]))
    unique = {}
    for row in records:
        path = str(Path(row["path"]).resolve())
        if path in unique and unique[path] != row["sha256"]:
            raise ValueError(f"ocean selection has conflicting source hashes: {path}")
        unique[path] = row["sha256"]
    return [{"path": path, "sha256": digest} for path, digest in sorted(unique.items())]


def validate_selection(record):
    """Validate the recorded provider, exact date, configuration and consumed source bytes."""
    if record["schema"] != "observatory-ocean-selection-v1":
        raise ValueError("unsupported ocean selection schema")
    mode = record["epoch_mode"]
    reference = record["reference_utc"]
    if mode not in ("explicit reference", "simulation epoch") or (reference is None) != (mode == "simulation epoch"):
        raise ValueError("ocean selection epoch mode and reference disagree")
    if reference is not None and (reference == "nearest" or np.isnat(np.datetime64(reference, "us"))):
        raise ValueError("saved ocean reference must be an exact finite UTC epoch")
    if record["configuration"] != configuration():
        raise ValueError("ocean selection material configuration or implementation changed; review and explicitly reselect")
    color_path = _verified(record["color_manifest"])
    wind_path = _verified(record["wind_manifest"])
    prepared_path = _verified(record["prepared_manifest"])
    color = json.loads(color_path.read_text())
    wind = json.loads(wind_path.read_text())
    prepared = json.loads(prepared_path.read_text())
    if record["provider"] != color.get("provider", "cci") or record["reference_period"] != color["reference_period"]:
        raise ValueError("ocean selection provider or observation period changed")
    times = np.asarray([value for block in wind["blocks"] for value in block["time_centers_utc"]], dtype="datetime64[us]")
    epoch = np.datetime64(reference, "us") if reference is not None else np.datetime64(prepared["identity"]["epoch_utc"], "us")
    if np.isnat(epoch) or epoch < times[0] or epoch > times[-1] or np.datetime64(prepared["identity"]["epoch_utc"], "us") != epoch:
        raise ValueError("ocean selection reference is outside or differs from the retained wind preparation")
    if prepared["identity"]["wind"]["sha256"] != record["wind_manifest"]["sha256"]:
        raise ValueError("ocean selection wind preparation belongs to another dataset")
    expected = _sources(color_path, wind_path, prepared_path)
    if record["sources"] != expected:
        raise ValueError("ocean selection source inventory differs from its manifests")
    for row in expected:
        _verified(row)
    return record


def create_selection(service, prepared, reference_utc, session, selection):
    color_path = Path(service.color_identity["path"]).resolve()
    wind_path = (Path(service.wind.identity["directory"]) / "manifest.json").resolve()
    prepared_path = Path(prepared["manifest"]).resolve()
    record = {
        "schema": "observatory-ocean-selection-v1",
        "selected_at_utc": utc(),
        "selected_by_session": session,
        "epoch_mode": prepared["epoch_mode"],
        "reference_utc": str(np.datetime64(reference_utc, "us")) if reference_utc is not None else None,
        "selection": selection,
        "provider": prepared["water_leaving"]["provider"],
        "reference_period": prepared["water_leaving"]["reference_period"],
        "color_manifest": {"path": str(color_path), "sha256": service.color_identity["sha256"]},
        "wind_manifest": {"path": str(wind_path), "sha256": service.wind.identity["sha256"]},
        "prepared_manifest": {"path": str(prepared_path), "sha256": prepared["manifest_sha256"]},
        "configuration": configuration(),
        "sources": _sources(color_path, wind_path, prepared_path),
        "qualification": "accepted observation selection; wind UTC and color observation coverage remain distinct from simulation time; no radiometric acceptance implied",
    }
    return validate_selection(record)


def calibration_service(root, simulation_utc, record=None):
    from .ocean_material import OceanMaterial

    selected = validate_selection(json.loads(selection_path(root).read_text()) if record is None else record)
    accepted = json.loads(Path(selected["prepared_manifest"]["path"]).read_text())
    if selected["epoch_mode"] == "simulation epoch" and np.datetime64(simulation_utc, "us") != np.datetime64(accepted["identity"]["epoch_utc"], "us"):
        raise ValueError("calibration requires wind applied at the current simulation epoch; the accepted material is stale")
    service = OceanMaterial(root, color_manifest=selected["color_manifest"]["path"], wind_manifest=selected["wind_manifest"]["path"])
    try:
        prepared = service.prepare(simulation_utc, reference_utc=selected["reference_utc"])
        if (
            prepared["water_leaving"]["sha256"] != selected["color_manifest"]["sha256"]
            or prepared["identity"]["wind"]["sha256"] != selected["wind_manifest"]["sha256"]
        ):
            raise ValueError("calibration inputs differ from the accepted ocean observation selection")
        if prepared["manifest_sha256"] != selected["prepared_manifest"]["sha256"]:
            raise ValueError("calibration wind preparation differs from the accepted material")
        return service, prepared, selected
    except BaseException:
        service.close()
        raise
