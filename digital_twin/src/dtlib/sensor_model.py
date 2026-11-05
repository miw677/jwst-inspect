"""Inspector camera and range channels from interface/v2/inspector_spec_v1.yaml, applied on the GPU to rendered linear buffers."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np


def _value(node: dict[str, Any], key: str) -> float:
    """A numeric sheet value, refusing a parameter that carries no basis."""
    entry = node[key]
    if "basis" not in entry:
        raise ValueError(f"inspector sheet parameter {key} states no basis")
    return float(entry["value"])


def camera_model(spec: dict[str, Any]) -> dict[str, Any]:
    """The camera noise parameters the sheet states, each with its basis."""
    noise = spec["sensors"]["camera"]["noise_model"]
    return {"form": noise["form"], "quantum_efficiency": _value(noise, "quantum_efficiency"), "temporal_dark_noise_e": _value(noise, "temporal_dark_noise_e"),
            "saturation_capacity_e": _value(noise, "saturation_capacity_e"), "adc_bits": int(_value(noise, "adc_bits")), "exposure_s": _value(spec["sensors"]["camera"], "exposure_s"),
            "bases": {key: noise[key]["basis"] for key in ("quantum_efficiency", "temporal_dark_noise_e", "saturation_capacity_e", "adc_bits")},
            "mapping": "the rendered linear signal at display full scale is the saturation capacity, the sheet's chain of linear electrons clipped at saturation then encoded 0 to 255; QE enters only through that mapping because the render carries no absolute photon count",
            "unmodeled": list(spec["sensors"]["camera"].get("unmodeled", []))}


def range_model(spec: dict[str, Any]) -> dict[str, Any]:
    """The range channel parameters the sheet states, each with its basis."""
    noise = spec["sensors"]["range"]["noise_model"]
    return {"form": noise["form"], "sigma_floor_m": _value(noise, "sigma_floor_m"), "sigma_fraction_of_range": _value(noise, "sigma_fraction_of_range"),
            "dropout": _value(noise, "dropout"), "maximum_range_m": _value(noise, "maximum_range_m"), "boresight": spec["mounts"]["range"]["value"],
            "bases": {key: noise[key]["basis"] for key in ("sigma_floor_m", "sigma_fraction_of_range", "dropout", "maximum_range_m")}}


def draw_seed(seed: int, global_id: int, *parts: str) -> int:
    """A reproducible 32-bit seed from the project seed, the global anomaly id and the draw's identity."""
    text = ":".join([str(int(seed)), str(int(global_id)), *parts])
    return int(hashlib.sha256(text.encode()).hexdigest()[:8], 16)


def expose(linear, model: dict[str, Any], exposure_scale: float, seed: int):
    """One sensor frame on the GPU: Poisson electrons, Gaussian dark noise, saturation clip, ADC quantisation, then the 0 to 255 display encoding."""
    import cupy as cp

    full = float(model["saturation_capacity_e"])
    levels = float(2 ** int(model["adc_bits"]) - 1)
    rng = cp.random.RandomState(int(seed))
    mean_e = cp.clip(cp.asarray(linear, dtype=cp.float64), 0.0, None) * full * float(exposure_scale)
    electrons = rng.poisson(mean_e).astype(cp.float64) + rng.normal(0.0, float(model["temporal_dark_noise_e"]), mean_e.shape)
    clipped = cp.clip(electrons, 0.0, full)
    dn = cp.rint(clipped / full * levels)
    display = cp.rint(dn / levels * 255.0).astype(cp.uint8)
    stats = {"mean_signal_e": float(mean_e.mean()), "saturated_fraction": float(cp.count_nonzero(electrons >= full) / electrons.size), "seed": int(seed), "exposure_scale": float(exposure_scale)}
    return display, stats


def sensor_view(src_root: Path, dst_root: Path, name: str, model: dict[str, Any], exposure_scale: float, seed: int) -> dict[str, Any]:
    """Write one noisy view beside its render: the sidecar is copied with its rgb buffer replaced and every other buffer and label file pointed at the render."""
    import cupy as cp

    src_root, dst_root = Path(src_root).resolve(), Path(dst_root).resolve()
    dst_root.mkdir(parents=True, exist_ok=True)
    sidecar = json.loads((src_root / f"{name}.sidecar.json").read_text(encoding="utf-8"))
    if "HdrColor" not in sidecar["buffers"]:
        raise RuntimeError(f"{name} carries no HdrColor buffer; the camera model needs the linear frame")
    hdr = np.load(src_root / sidecar["buffers"]["HdrColor"]["path"])
    rgb = np.load(src_root / sidecar["buffers"]["rgb"]["path"])
    display, stats = expose(hdr[..., :3], model, exposure_scale, seed)
    out = cp.asnumpy(cp.concatenate([display, cp.asarray(rgb[..., 3:4])], axis=-1)) if rgb.shape[-1] == 4 else cp.asnumpy(display)
    rgb_path = dst_root / f"{name}__rgb.npy"
    with rgb_path.with_suffix(".npy.tmp").open("wb") as handle:
        np.save(handle, out, allow_pickle=False)
    rgb_path.with_suffix(".npy.tmp").replace(rgb_path)
    for key, entry in sidecar["buffers"].items():
        entry["path"] = rgb_path.name if key == "rgb" else str(src_root / entry["path"])
    sidecar["labels_json"] = str(src_root / sidecar["labels_json"])
    sidecar["sensor_model"] = {**stats, "source_view": name, "denoiser_before_sensor": sidecar.get("denoiser")}
    (dst_root / f"{name}.sidecar.json").write_text(json.dumps(sidecar), encoding="utf-8")
    return sidecar["sensor_model"]


def range_pair(src_root: Path, healthy: str, damaged: str, model: dict[str, Any], specular: bool, samples: int, seed: int, detect_sigma: float) -> dict[str, Any]:
    """Boresight range of a matched pair from the rendered distance buffers, its sheet error and dropout, and whether the damage changes it beyond the error."""
    src_root = Path(src_root)
    out = {}
    for state, name in (("healthy", healthy), ("damaged", damaged)):
        sidecar = json.loads((src_root / f"{name}.sidecar.json").read_text(encoding="utf-8"))
        distance = np.load(src_root / sidecar["buffers"]["distance_to_camera"]["path"])
        k = sidecar["camera_intrinsics"]
        u, v = int(np.floor(k["cx"])), int(np.floor(k["cy"]))
        out[state] = float(distance[v, u]) * float(sidecar["camera_params"]["metersPerSceneUnit"])
    true_range = out["healthy"]
    sigma = max(model["sigma_floor_m"], model["sigma_fraction_of_range"] * true_range)
    delta = out["damaged"] - out["healthy"]
    rng = np.random.default_rng(int(seed))
    in_range = np.isfinite(true_range) and true_range <= model["maximum_range_m"]
    p_drop = model["dropout"] if specular else 0.0
    draws = {}
    for state in ("healthy", "damaged"):
        valid = (rng.random(samples) >= p_drop) & in_range
        draws[state] = np.where(valid, out[state] + rng.normal(0.0, sigma, samples), np.nan)
    both = np.isfinite(draws["healthy"]) & np.isfinite(draws["damaged"])
    n = int(both.sum())
    measured = float(np.mean(draws["damaged"][both] - draws["healthy"][both])) if n else None
    stderr = float(np.sqrt(2.0) * sigma / np.sqrt(n)) if n else None
    return {"healthy_range_m": out["healthy"], "damaged_range_m": out["damaged"], "true_delta_m": delta, "sigma_m": sigma, "samples": samples, "valid_pairs": n,
            "dropout_probability": p_drop, "measured_delta_m": measured, "measured_stderr_m": stderr, "snr_single_sample": abs(delta) / (np.sqrt(2.0) * sigma),
            "observable": bool(n and abs(measured) > detect_sigma * stderr), "detect_sigma": detect_sigma, "in_range": bool(in_range), "seed": int(seed)}
