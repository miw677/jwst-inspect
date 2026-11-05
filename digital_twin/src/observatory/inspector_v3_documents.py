"""The inspector v3 records written beside the asset: the engineering record, measurement sheet v1.2, the mission contract v1.4 draft and the v3 fault families.

Each is derived from the frozen predecessor plus the v3 build's own measured or selected values; nothing in a
predecessor block is rewritten, so a consumer that reads only the v2 or v1.1 keys reads exactly what it read before.
"""

from __future__ import annotations

import copy
import hashlib
import json
from pathlib import Path
from typing import Any


def sha256(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def sealed(path: str | Path, records_root: str | Path, package: Path | None = None) -> str:
    """The path a published record cites for a file: package-relative inside the package, the sealed attempt record for a private attempt file, unchanged otherwise."""
    p = Path(str(path))
    if package is not None and p.is_relative_to(package):
        return str(p.relative_to(package))
    parts = p.parts
    if "executions" in parts:
        i = parts.index("executions")
        attempt_root = Path(*parts[: i + 2])
        if (attempt_root / "attempt.json").is_file():
            study = json.loads((attempt_root / "attempt.json").read_text(encoding="utf-8"))["study"]
            return str(Path(records_root) / study / parts[i + 1] / "attempt" / Path(*parts[i + 2:]))
        # a sealed record names its source attempt with an account-neutral token, so the attempt is found by its unique id
        found = sorted(Path(records_root).glob(f"*/{parts[i + 1]}/attempt"))
        if len(found) != 1:
            raise FileNotFoundError(f"attempt {parts[i + 1]} has no readable attempt.json at {attempt_root} and {len(found)} sealed records under {records_root}")
        return str(found[0] / Path(*parts[i + 2:]))
    return str(p)


def engineering_v3(engineering_v2: dict[str, Any], mass: dict[str, Any], lumps: list[dict[str, Any]], selection: dict[str, Any], build: dict[str, Any], spot_power: dict[str, Any], sources: dict[str, str]) -> dict[str, Any]:
    """The v2 engineering record with the dry block recomputed over the added lumps and a payload block; the v2 camera block is kept unchanged."""
    out = copy.deepcopy(engineering_v2)
    out["schema_v3"] = "inspector-engineering-v3"
    dry = out["dry"]
    dry["components"] = list(dry["components"]) + [{"name": lump["name"], "mass_kg": lump["mass_kg"], "center_m": list(lump["center_m"]), "inertia_com_kg_m2": lump["inertia_com_kg_m2"], "basis": lump["basis"]} for lump in lumps]
    dry["mass_kg_v3"] = mass["mass_kg"]
    dry["center_of_mass_body_m"] = mass["center_of_mass_body_m"]
    dry["inertia_com_kg_m2_v3"] = mass["inertia_com_kg_m2"]
    out["payload_v3"] = {
        "cameras": [{**{k: c[k] for k in ("name", "role", "band", "position_body_m", "optical_axis_body", "up_body", "focal_length_m", "resolution_pixels", "pixel_pitch_m", "f_number", "focus_distance_m", "reference_hardware", "path")}, **({"body_path": c["body_path"]} if c.get("body_path") else {})} for c in build["cameras"]],
        "star_trackers": build["trackers"], "spots": build["spots"], "spot_dims": build["spot_dims"], "spot_power": spot_power, "temperature_points": build["temperature_points"],
        "selection": {k: selection[k] for k in ("telephoto", "lwir", "flash_lidar", "spot", "totals", "thermal_zoom") if k in selection}, "sources": sources,
    }
    return out


def zoom_sheet_blocks(build: dict[str, Any], zoom: dict[str, Any], design_path: str, candidate_package: str) -> dict[str, Any]:
    """The thermal zoom's sheet mount and sensor blocks: the same Boson core as sensors.thermal_camera behind the selected long lens, focused once on the ground for the site range."""
    cams = [c for c in build["cameras"] if c["role"] == "thermal_zoom"]
    mount = {"value": [{k: c[k] for k in ("name", "position_body_m", "optical_axis_body", "up_body", "path")} for c in cams], "basis": "design", "source": f"{design_path}#cameras.thermal_zoom.mounts",
             "note": f"toed in to cross the {zoom['converge_on']} boresight at the {zoom['focus_distance_m']:g} m site range", "usd": candidate_package}
    sensor = {"measurement": "LWIR apparent temperature through a long lens on the sensors.thermal_camera core", "units": "as sensors.thermal_camera",
              "core": "as sensors.thermal_camera (format, pitch, band, NEDT grade, line noise, time constant)",
              "lens": {"selected": zoom["lens"], "focal_length_m": zoom["focal_m"], "f_number": zoom["f_number"], "transmission": zoom["transmission"], "mtf_nyquist_on_axis": zoom["mtf_nyquist"], "near_focus_refocused_m": zoom["near_focus_refocused_m"],
                       "ifov_rad": zoom["pitch_m"] / zoom["focal_m"], "basis": "datasheet", "source": zoom["lens_source"]},
              "focus": {"focus_distance_m": zoom["focus_distance_m"], "rule": "refocused once on the ground to the site range; the inspector holds that range from every mapped site", "selection": zoom["selection_source"]},
              "mass_kg": zoom["mass_kg"], "power_w_max": zoom["power_w"], "mass_power_source": zoom["mass_power_source"]}
    return {"mount": mount, "sensor": sensor}


def sheet_v1_2(sheet_v1_1: dict[str, Any], sheet_v1_1_path: str, build: dict[str, Any], selection: dict[str, Any], spot_power: dict[str, Any], candidate_package: str, design_path: str) -> dict[str, Any]:
    """Measurement sheet v1.2: v1.1 verbatim plus the telephoto and second LWIR mounts, the spot heads and the tracker hardware, every new value with its source."""
    out = copy.deepcopy(sheet_v1_1)
    out["schema"] = "inspector_measurement_spec_v1_2"
    out["status"] = "draft"
    out["supersedes"] = sheet_v1_1_path
    out.pop("frozen_on", None)
    out["change_from_v1_1"] = "adds mounts.telephoto (two cameras), mounts.thermal_camera_redundant, sensors.telephoto, illumination.spots and star_tracker_hardware for the v3 payload; every v1.1 key and value is unchanged, so a consumer of v1.1 reads the same contract"
    tele = [c for c in build["cameras"] if c["role"] == "inspection_telephoto"]
    lwir = [c for c in build["cameras"] if c["role"] == "thermal"]
    out["mounts"]["telephoto"] = {"value": [{k: c[k] for k in ("name", "position_body_m", "optical_axis_body", "up_body", "path")} for c in tele], "basis": "design", "source": f"{design_path}#cameras.telephoto.mounts", "usd": candidate_package}
    out["mounts"]["thermal_camera_redundant"] = {"value": [{k: c[k] for k in ("name", "position_body_m", "optical_axis_body", "up_body", "path")} for c in lwir if c["name"] != "UpperLWIR"], "basis": "design", "source": f"{design_path}#cameras.lwir.mounts", "note": "a second Boson 640 with the same A032 lens in the lower multispectral housing, for redundancy; the v1.1 thermal mount is the upper housing"}
    t = selection["telephoto"]
    out["sensors"]["telephoto"] = {
        "measurement": "RGB image through a 150 mm lens on the navigation camera's sensor body", "units": "as sensors.camera",
        "geometry": {"focal_length_m": t["focal_m"], "f_number_min": t["f_min"], "resolution_pixels": t["px"], "pixel_pitch_m": t["pitch_m"], "ifov_rad": t["ifov_rad"], "hfov_deg": t["hfov_deg"], "vfov_deg": t["vfov_deg"], "basis": "datasheet", "source": "config/observatory/inspector_payload_candidates_v3.yaml (va_lcm_150mm_f4, alvium_1800_u507)"},
        "noise_model": "as sensors.camera (same sensor)", "exposure_rule": "blur-limited: half a pixel of image motion at the survey rate, at f/4", "shadow_requirement_lux": next(r["required_lux"] for r in selection["required_illuminance"] if r["option"] == t["option"]),
    }
    out["illumination"] = {"spots": {"heads": [{k: s[k] for k in ("name", "position_body_m", "beam_body", "light")} for s in build["spots"]], "on_axis_cd_each": selection["spot"]["on_axis_cd"], "beam_half_angle_deg": selection["spot"]["beam_half_angle_deg"], "pulse_s": selection["spot"]["pulse_s"], "duty": selection["spot"]["duty"], "peak_w_each": selection["spot"]["peak_w"],
                                     "authored_photometric_power_lm": spot_power["final_lm"], "rtx_cd_per_authored_lm": spot_power["cd_per_lm"], "basis": "etendue-limited single-emitter head (payload_trade_v1) authored through the RTX calibration (D-apmc5-654)"},
                           "floodlights": "the v2 floodlights unchanged (v2 inspector_spec.yaml)"}
    out["star_tracker_hardware"] = {"units": [{k: s[k] for k in ("name", "position_body_m", "boresight_body")} for s in build["trackers"]], "hardware": "arcsec Sagitta", "source": "config/observatory/inspector_payload_candidates_v3.yaml#arcsec_sagitta", "gap": "G-ST-V3: the star_tracker behaviour block above stays the CT-60x family of D-apmc5-355; reconciling it with the Sagitta hardware is the fault-pack owner's decision (D-apmc5-658)"}
    out.setdefault("gaps", {})
    if isinstance(out["gaps"], dict):
        out["gaps"]["G-ST-V3"] = out["star_tracker_hardware"]["gap"]
    return out


def contract_v1_4_draft(contract_v1_3: dict[str, Any], contract_v1_3_path: str, candidate_package: str, sheet_v1_2_path: str, quantities: list[dict[str, Any]]) -> dict[str, Any]:
    """Mission contract v1.4 draft: v1.3 with the inspector entry pointed at the v3 candidate and the v3 payload quantities added; not frozen until the adoption gate."""
    out = copy.deepcopy(contract_v1_3)
    out["version"] = "1.4"
    out["status"] = "draft"
    out.pop("frozen_on", None)
    out["supersedes"] = contract_v1_3_path
    out["change_from_v1_3"] = "the inspector entry names the v3 candidate package and measurement sheet v1.2, and the v3 payload quantities are added; nothing else changes; the draft freezes only through the adoption gate at the Nov 6 baseline"
    out["mission"]["inspector"] = {"package": candidate_package, "specification": f"{candidate_package}/engineering_v3.json", "measurement_specification": sheet_v1_2_path, "predecessor": contract_v1_3["mission"]["inspector"]}
    out["quantities"] = list(out["quantities"]) + quantities
    return out


def fault_families_v3(build: dict[str, Any], selection: dict[str, Any]) -> dict[str, Any]:
    """The v3 payload's fault families, each naming the prims it acts on and its observable effect."""
    tele = [c["path"] for c in build["cameras"] if c["role"] == "inspection_telephoto"]
    lwir = [c["path"] for c in build["cameras"] if c["role"] == "thermal"]
    zoom = [c["path"] for c in build["cameras"] if c["role"] == "thermal_zoom"]
    spots = [s["light"] for s in build["spots"]]
    zoom_family = [{"id": "thermal_zoom_loss", "acts_on": zoom, "effect": "the thermal zoom returns no frame; the wide LWIR pair keeps the thermal channel at its coarser pixel", "parameters": {"onset_s": "configuration"}, "observable": "frame gap on the zoom"}] if zoom else []
    return {
        "schema": "inspector-fault-families-v3", "status": "draft",
        "families": [
            *zoom_family,
            {"id": "camera_loss", "acts_on": tele + lwir, "effect": "one camera returns no frame; its redundant partner keeps the channel", "parameters": {"camera": "one of acts_on", "onset_s": "configuration"}, "observable": "frame gap on the failed camera"},
            {"id": "lamp_loss", "acts_on": spots, "effect": "one spot head emits nothing; the frame's illuminance falls by that head's share", "parameters": {"head": "one of acts_on", "onset_s": "configuration"}, "observable": "shadow-exposure level drop in the telephoto frame"},
            {"id": "strobe_degradation", "acts_on": spots, "effect": "a head's flux scales by a factor below one (LED ageing or driver derating)", "parameters": {"flux_factor": "randomized in a declared range", "head": "one of acts_on"}, "observable": "SNR drop on lit shadowed surface"},
            {"id": "star_tracker_outage", "acts_on": [t["path"] for t in build["trackers"]], "effect": "one tracker blinded or reset; attitude knowledge falls back to the other", "parameters": {"tracker": "one of acts_on", "duration_s": "configuration"}, "observable": "attitude estimate noise rise"},
        ],
        "basis": "the v3 payload of payload_trade_v1 and its redundancy (two telephoto, two LWIR, four spots, two trackers)",
    }
