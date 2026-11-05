"""Retain the standard atmosphere, Rayleigh, ozone and OPAC aerosol sources named in config/observatory/earth_atmosphere.json, check them against their pins and printed tables, fit the boundary-layer aerosol to the retained MODIS ocean means on the granted device, and write the rendering-primary coefficients, phase functions and profile the atmosphere shell binds."""

import argparse
import hashlib
import json
import os
import subprocess
import time
import zipfile
from pathlib import Path

import numpy as np

from observatory import atmosphere
from observatory.common import atomic_json, input_path, knob, sha256, utc
from observatory.inputs import fetch
from observatory.layout import package_root


def md5(path):
    digest = hashlib.md5()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def retain(url, target, role, sha=None, md5_pin=None):
    record = fetch(url, target, {"role": role})
    if sha is not None and record["sha256"] != sha:
        raise ValueError(f"{target.name}: retrieved sha256 {record['sha256']} differs from the pin {sha}")
    if md5_pin is not None and md5(target) != md5_pin:
        raise ValueError(f"{target.name}: retrieved md5 differs from the publisher's {md5_pin}")
    return record


def retain_opac(optics, layers, directory):
    """Retain the OPAC 4.0 package and its description paper against their pins and extract the component, background and configuration files the layers use."""
    package = retain(optics["url"], directory / "opac_40b.zip", "OPAC 4.0 aerosol optical properties package", sha=optics["sha256"], md5_pin=optics["md5"])
    paper = retain(optics["paper"]["url"], directory / "hess1998_opac.pdf", "OPAC description paper (Hess, Koepke and Schult 1998)", sha=optics["paper"]["sha256"])
    names = sorted({name for layer in layers.values() for name in (layer.get("components_per_cm3") or layer.get("number_fractions"))})
    members = [f"{optics['component_directory']}/{name}" for name in names] + [optics["background_file"], optics["configuration_file"]]
    extracted = {}
    with zipfile.ZipFile(directory / "opac_40b.zip") as archive:
        for member in members:
            target = directory / member
            target.parent.mkdir(parents=True, exist_ok=True)
            data = archive.read(member)
            temporary = target.with_name(target.name + ".partial")
            temporary.write_bytes(data)
            temporary.replace(target)
            extracted[member] = {"path": str(target), "sha256": sha256(target), "bytes": len(data)}
            print(f"OPAC member {member} bytes={len(data)} sha256={extracted[member]['sha256'][:12]}", flush=True)
    return package, paper, extracted


def read_extback(path):
    """OPAC's background extinction table: free-tropospheric and stratospheric extinction in 1/km at sea-level reference by wavelength."""
    rows = [[float(value) for value in line.split()] for line in Path(path).read_text().splitlines() if line.strip() and not line.strip().startswith("#")]
    table = np.asarray(rows)
    return {"wavelength_nm": table[:, 0] * 1e3, "free_troposphere_per_km": table[:, 1], "stratosphere_per_km": table[:, 2]}


def modis_loading(root, loading, out_root):
    """Ocean-mean aerosol optical depths at 443 and 869 nm from the retained MODIS products: the netCDF interpreter copies the packed fields out, the granted device decodes and averages them."""
    if not os.environ.get("SLURM_JOB_ID"):
        raise RuntimeError("the MODIS aerosol reduction is array work on the granted device; run the recipe inside a Slurm allocation")
    import cupy as xp

    interpreter = Path(knob("OBS_NETCDF_PYTHON", str(root / "venv/bin/python")))
    sources, fields = {}, {}
    for role, variable in loading["variables"].items():
        source = input_path(root, loading[role])
        record = json.loads(source.with_name(source.name + ".source.json").read_text())
        if sha256(source) != record["sha256"]:
            raise ValueError(f"{source.name} changed since it was retained")
        sources[role] = {"path": str(source), "sha256": record["sha256"], "url": record["url"], "retrieved_at": record["retrieved_at"], "bytes": record["bytes"]}
        print(f"MODIS aerosol source {role} url={record['url']} retrieved_at={record['retrieved_at']} bytes={record['bytes']} sha256={record['sha256'][:12]}", flush=True)
        out = out_root / record["sha256"][:16] / f"{variable}.npz"
        out.parent.mkdir(parents=True, exist_ok=True)
        subprocess.run([str(interpreter), "-m", "observatory.netcdf_fields", "--file", str(source), "--variable", variable, "--out", str(out)], check=True, env={**os.environ, "PYTHONPATH": str(package_root() / "src")})
        sidecar = json.loads(out.with_suffix(".json").read_text())
        if sidecar["npz_sha256"] != sha256(out):
            raise ValueError(f"{out} does not match its sidecar")
        fields[role] = (np.load(out), sidecar)
    if not np.array_equal(fields["aot"][0]["latitude"], fields["angstrom"][0]["latitude"]):
        raise ValueError("the MODIS aerosol products are on different grids")
    stamp = time.perf_counter()
    mean = atmosphere.modis_aerosol_mean(fields["aot"][0]["raw"], fields["aot"][1]["packing"], fields["angstrom"][0]["raw"], fields["angstrom"][1]["packing"], fields["aot"][0]["latitude"], xp)
    mean["device_elapsed_s"] = time.perf_counter() - stamp
    print(f"MODIS ocean aerosol mean {mean}", flush=True)
    return mean, {"sources": sources, "fields": {role: sidecar for role, (_, sidecar) in fields.items()}, "interpreter": str(interpreter)}


def aerosol_model(spec, directory, observer, target):
    """OPAC's three maritime-clean layers checked against the printed tables, the boundary layer refitted to the MODIS column, each reduced to rendering-primary coefficients and phase functions."""
    optics, layers = spec["optical_properties"], spec["layers"]
    components = {}
    for layer in layers.values():
        for name in layer.get("components_per_cm3") or layer.get("number_fractions"):
            components[name] = atmosphere.read_opac_component(directory / optics["component_directory"] / name)
    boundary, free, strat = layers["boundary"], layers["free_troposphere"], layers["stratosphere"]
    mixtures = {
        "boundary_default": atmosphere.opac_mixture({name: (number, components[name]) for name, number in boundary["components_per_cm3"].items()}),
        "free_troposphere": atmosphere.opac_mixture({name: (free["total_per_cm3"] * fraction, components[name]) for name, fraction in free["number_fractions"].items()}),
        "stratosphere": atmosphere.opac_mixture({name: (number, components[name]) for name, number in strat["components_per_cm3"].items()}),
    }
    wavelength = mixtures["stratosphere"]["wavelength_nm"]
    at = int(np.argmin(np.abs(wavelength - 550.0)))
    if abs(wavelength[at] - 550.0) > 1e-6:
        raise ValueError("the OPAC wavelength grid does not carry 550 nm")
    extback = read_extback(directory / optics["background_file"])
    back = int(np.argmin(np.abs(extback["wavelength_nm"] - 550.0)))
    checks = []

    def check(name, value, printed, tolerance, source):
        error = value / printed - 1.0
        checks.append({"quantity": name, "value": value, "printed": printed, "relative_error": error, "tolerance": tolerance, "source": source})
        print(f"aerosol check {name} value={value:.5g} printed={printed:.5g} relative_error={error:+.3%} tolerance={tolerance}", flush=True)
        if abs(error) > tolerance:
            raise ValueError(f"OPAC check {name}: {value:.5g} against the printed {printed:.5g} ({error:+.3%}) exceeds {tolerance}")

    for name, mixture, layer in (("boundary", mixtures["boundary_default"], boundary), ("free_troposphere", mixtures["free_troposphere"], free), ("stratosphere", mixtures["stratosphere"], strat)):
        printed = layer["check_550nm"]
        check(f"{name} extinction 550 nm per km", float(mixture["extinction_per_km"][at]), printed["extinction_per_km"], printed["tolerance_relative"], printed.get("table") or printed.get("source"))
        check(f"{name} single-scattering albedo 550 nm", float(mixture["scattering_per_km"][at] / mixture["extinction_per_km"][at]), printed["single_scattering_albedo"], printed["tolerance_relative"], printed.get("table") or printed.get("source"))
    check("free_troposphere extinction against extback_40.dat", float(mixtures["free_troposphere"]["extinction_per_km"][at]), float(extback["free_troposphere_per_km"][back]), free["check_550nm"]["tolerance_relative"], optics["background_file"])
    check("stratosphere extinction against extback_40.dat", float(mixtures["stratosphere"]["extinction_per_km"][at]), float(extback["stratosphere_per_km"][back]), strat["check_550nm"]["tolerance_relative"], optics["background_file"])
    columns = {name: atmosphere.layer_column_km(layer) for name, layer in layers.items()}
    type_column = sum(float(mixtures[key]["extinction_per_km"][at]) * columns[name] for key, name in (("boundary_default", "boundary"), ("free_troposphere", "free_troposphere"), ("stratosphere", "stratosphere")))
    check("maritime clean column optical depth 550 nm", type_column, spec["type_check_550nm"]["optical_depth"], spec["type_check_550nm"]["tolerance_relative"], spec["type_check_550nm"]["table"])

    ratio = boundary["components_per_cm3"]["sscm80"] / boundary["components_per_cm3"]["ssam80"]
    background = [{**mixtures[name], "column_km": columns[name]} for name in ("free_troposphere", "stratosphere")]
    fitted = atmosphere.fit_boundary_layer({"waso": components["waso80"], "ssam": components["ssam80"], "sscm": components["sscm80"]}, ratio, background, columns["boundary"], target)
    print(f"boundary layer fitted to MODIS {fitted} (maritime clean defaults {boundary['components_per_cm3']})", flush=True)
    mixtures["boundary"] = atmosphere.opac_mixture({"waso80": (fitted["waso_per_cm3"], components["waso80"]), "ssam80": (fitted["ssam_per_cm3"], components["ssam80"]), "sscm80": (fitted["sscm_per_cm3"], components["sscm80"])})
    column_tau = {wl: sum(float(atmosphere.log_interp(wl, mixtures[name]["wavelength_nm"], mixtures[name]["extinction_per_km"])) * columns[name] for name in layers) for wl in (443.0, 869.0)}
    print(f"fitted column optical depth 443 nm={column_tau[443.0]:.5f} target={target['tau_443']:.5f} 869 nm={column_tau[869.0]:.5f} target={target['tau_869']:.5f}", flush=True)

    reduced = []
    angles = mixtures["boundary"]["angles_deg"]
    theta = np.radians(angles)
    for name in ("boundary", "free_troposphere", "stratosphere"):
        mixture, layer = mixtures[name], layers[name]
        scattering = observer.coefficient(mixture["wavelength_nm"], mixture["scattering_per_km"] * 1e-3)
        absorption = observer.coefficient(mixture["wavelength_nm"], mixture["absorption_per_km"] * 1e-3)
        phase = np.stack([observer.coefficient(mixture["wavelength_nm"], mixture["phase_per_km_sr"][row] * 1e-3) for row in range(len(angles))]) / scattering[None, :]
        normalization = np.trapezoid(phase * (2 * np.pi * np.sin(theta))[:, None], theta, axis=0)
        reduced.append(
            {
                "name": name,
                "profile": {"bottom_km": layer["bottom_km"], "top_km": layer["top_km"], "scale_height_km": layer["scale_height_km"]},
                "column_km": columns[name],
                "scattering_per_m_at_reference": scattering.tolist(),
                "absorption_per_m_at_reference": absorption.tolist(),
                "vertical_optical_depth": ((scattering + absorption) * columns[name] * 1e3).tolist(),
                "single_scattering_albedo_rgb": (scattering / (scattering + absorption)).tolist(),
                "asymmetry_rgb": (np.trapezoid(phase * (2 * np.pi * np.sin(theta) * np.cos(theta))[:, None], theta, axis=0) / normalization).tolist(),
                "phase": {"angles_deg": angles.tolist(), "per_sr_rgb": phase.tolist(), "normalization_rgb": normalization.tolist()},
            }
        )
        print(f"aerosol layer {name} tau_rgb={np.round(reduced[-1]['vertical_optical_depth'], 5).tolist()} ssa_rgb={np.round(reduced[-1]['single_scattering_albedo_rgb'], 4).tolist()} g_rgb={np.round(reduced[-1]['asymmetry_rgb'], 3).tolist()} phase_norm={np.round(normalization, 4).tolist()}", flush=True)
    spectral = {"wavelength_nm": wavelength, "column_optical_depth": sum(mixtures[name]["extinction_per_km"] * columns[name] for name in layers)}
    return {"layers": reduced, "fit": fitted, "target": target, "column_optical_depth_fitted": {f"{int(k)}nm": v for k, v in column_tau.items()}, "checks": checks, "sea_salt_coarse_to_accumulation": ratio}, spectral


def summary_figure(out, z, air, ozone, rayleigh, ozone_sigma, coefficients, aerosol):
    """Profiles, spectra, the channel optical depths they integrate to and the aerosol phase functions, with a sidecar of the numbers shown."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 4, figsize=(20, 4.5), facecolor="#121212")
    for axis in axes:
        axis.set_facecolor("#1a1a1a")
        axis.tick_params(colors="#e8e8e8")
        for spine in axis.spines.values():
            spine.set_color("#3a3a3a")
    present = ozone > 0
    axes[0].semilogx(air, z / 1e3, color="#76b900", label="air, relative to sea level")
    axes[0].semilogx(ozone[present] / ozone.max(), z[present] / 1e3, color="#e8e8e8", label="ozone, relative to peak")
    axes[0].set(xlabel="relative number density", ylabel="altitude (km)")
    window = (float(knob("OBS_ATMOSPHERE_FIGURE_NM_MIN", 360.0)), float(knob("OBS_ATMOSPHERE_FIGURE_NM_MAX", 830.0)))
    axes[1].semilogy(rayleigh[0], rayleigh[1], color="#76b900", label="Rayleigh optical thickness")
    axes[1].set(xlabel="wavelength (nm)", ylabel="sea-level vertical optical thickness", xlim=window)
    twin = axes[1].twinx()
    visible = (ozone_sigma[0] >= window[0]) & (ozone_sigma[0] <= window[1])
    twin.plot(ozone_sigma[0][visible], ozone_sigma[1][visible] * 1e4, color="#e8e8e8", linewidth=0.6, label="ozone cross-section")
    twin.set(ylabel="ozone cross-section (cm2)", xlim=window, ylim=(0.0, 1.05 * float(np.max(ozone_sigma[1][visible])) * 1e4))
    twin.tick_params(colors="#e8e8e8")
    channels = ["red", "green", "blue"]
    x = np.arange(3)
    axes[2].bar(x - 0.27, coefficients["rayleigh_vertical_optical_depth"], width=0.27, color="#76b900", label="Rayleigh")
    axes[2].bar(x, coefficients["aerosol_vertical_optical_depth"], width=0.27, color="#9a9a9a", label="aerosol")
    axes[2].bar(x + 0.27, coefficients["ozone_vertical_optical_depth"], width=0.27, color="#e8e8e8", label="ozone")
    axes[2].set(xticks=x, xticklabels=channels, ylabel="vertical optical depth")
    styles = {"boundary": ("#76b900", "-"), "free_troposphere": ("#e8e8e8", "--"), "stratosphere": ("#9a9a9a", ":")}
    for layer in aerosol["layers"]:
        colour, style = styles[layer["name"]]
        axes[3].semilogy(layer["phase"]["angles_deg"], np.asarray(layer["phase"]["per_sr_rgb"])[:, 1], color=colour, linestyle=style, label=f"{layer['name']} (green)")
    angles = np.linspace(0.0, 180.0, 181)
    axes[3].semilogy(angles, atmosphere.RAYLEIGH_PHASE_NORM * (1 + np.cos(np.radians(angles)) ** 2), color="#76b900", linestyle="-.", linewidth=0.8, label="Rayleigh")
    axes[3].set(xlabel="scattering angle (deg)", ylabel="phase function (1/sr)", xlim=(0, 180))
    for axis in (*axes, twin):
        axis.xaxis.label.set_color("#e8e8e8")
        axis.yaxis.label.set_color("#e8e8e8")
    for axis in axes:
        axis.legend(facecolor="#1a1a1a", edgecolor="#3a3a3a", labelcolor="#e8e8e8", fontsize=8)
    fig.tight_layout()
    path = out / "summary.png"
    temporary = out / "summary.partial.png"
    fig.savefig(temporary, dpi=130, facecolor=fig.get_facecolor())
    plt.close(fig)
    temporary.replace(path)
    phases = {layer["name"]: {"angles_deg": layer["phase"]["angles_deg"], "green_per_sr": np.asarray(layer["phase"]["per_sr_rgb"])[:, 1].tolist()} for layer in aerosol["layers"]}
    atomic_json(out / "summary.sidecar.json", {"figure": str(path), "sha256": sha256(path), "altitude_m_range": [float(z[0]), float(z[-1])], "channels": channels, **coefficients, "aerosol_phase_functions": phases})
    return {"path": str(path), "sha256": sha256(path), "sidecar": str(out / "summary.sidecar.json")}


def main(root):
    started = time.perf_counter()
    config_path = package_root() / "config/observatory/earth_atmosphere.json"
    config = json.loads(config_path.read_text())
    directory = root / "inputs/atmosphere"
    standard = config["standard_atmosphere"]
    sources = {
        "standard_atmosphere": retain(standard["url"], directory / "ussa1976.pdf", "U.S. Standard Atmosphere 1976 document", sha=standard["sha256"]),
        "rayleigh": retain(config["rayleigh"]["url"], directory / "rayleigh_bodhaine.txt", "sea-level Rayleigh optical thickness", sha=config["rayleigh"]["sha256"]),
        "ozone_cross_section": retain(
            config["ozone_cross_section"]["url"], directory / "SerdyuchenkoGorshelev5digits_latest.dat", "ozone absorption cross-sections", md5_pin=config["ozone_cross_section"]["md5"]
        ),
    }
    for name, record in sources.items():
        print(f"atmosphere source {name} url={record['url']} bytes={record['bytes']} sha256={record['sha256'][:12]} retrieved_at={record['retrieved_at']}", flush=True)

    standard_check = atmosphere.check_standard_atmosphere(standard)
    ozone_check = atmosphere.check_ozone_column(config["ozone_profile"])
    print(f"standard atmosphere check worst_relative_error={standard_check['worst_relative_error']:.3g} tolerance={standard_check['tolerance']}", flush=True)
    print(f"ozone column check transcribed={ozone_check['column_atm_cm']:.4f} printed={ozone_check['printed_atm_cm']} relative_error={ozone_check['relative_error']:.3%}", flush=True)

    top = float(knob("OBS_ATMOSPHERE_TOP_ALTITUDE_M", standard["domain_top_geometric_m"]))
    if top > standard["domain_top_geometric_m"]:
        raise ValueError(f"top altitude {top} m lies above the standard's defined domain {standard['domain_top_geometric_m']} m")
    spacing = float(knob("OBS_ATMOSPHERE_COLUMN_SPACING_M", 10.0))
    z = np.linspace(0.0, top, int(round(top / spacing)) + 1)
    state = atmosphere.standard_atmosphere(standard, z)
    air = state["number_relative"]
    air_column_m = atmosphere.segment_column(z, air)
    ozone = atmosphere.ozone_number_density(config["ozone_profile"], z)
    ozone_reference = float(np.max(config["ozone_profile"]["number_density_m3"]))
    weighted_temperature = float(np.sum(ozone * state["temperature_k"]) / np.sum(ozone))
    print(f"air column equivalent height={air_column_m:.1f} m top={top:.0f} m density_at_top={air[-1]:.3e} ozone_weighted_temperature={weighted_temperature:.1f} K", flush=True)

    wavelength, tau, depolarization, rayleigh_audit = atmosphere.read_rayleigh_table(directory / "rayleigh_bodhaine.txt")
    oz = config["ozone_cross_section"]
    ozone_wavelength, ozone_sigma, ozone_audit = atmosphere.read_ozone_cross_section(
        directory / "SerdyuchenkoGorshelev5digits_latest.dat", oz["header_lines"], oz["temperatures_K"], weighted_temperature
    )
    print(f"rayleigh table audit={rayleigh_audit}", flush=True)
    print(f"ozone cross-section audit={ozone_audit}", flush=True)
    observer = atmosphere.ObserverIntegral(root)
    rayleigh_rgb = observer.coefficient(wavelength, tau / air_column_m)
    ozone_raw = observer.coefficient(ozone_wavelength, ozone_sigma * ozone_reference)
    # the rendering primaries cannot absorb negatively; a channel the colour match drives below zero is bounded at zero and the amount reported
    ozone_rgb = np.maximum(ozone_raw, 0.0)
    ozone_column_relative = atmosphere.segment_column(z, ozone / ozone_reference)
    spec = config["aerosol"]
    sources["opac"], sources["opac_paper"], opac_members = retain_opac(spec["optical_properties"], spec["layers"], directory)
    for name in ("opac", "opac_paper"):
        print(f"atmosphere source {name} url={sources[name]['url']} bytes={sources[name]['bytes']} sha256={sources[name]['sha256'][:12]} retrieved_at={sources[name]['retrieved_at']}", flush=True)
    target, modis = modis_loading(root, spec["loading"], root / "outputs/atmosphere/modis")
    identity = {
        "config_sha256": sha256(config_path),
        "sources": {name: record["sha256"] for name, record in sources.items()},
        "opac_members": {member: row["sha256"] for member, row in opac_members.items()},
        "modis": {role: row["sha256"] for role, row in modis["sources"].items()},
        "observer": {key: (value["sha256"] if isinstance(value, dict) else value) for key, value in observer.identity.items()},
        "implementation": {"atmosphere": sha256(atmosphere.__file__), "recipe": sha256(__file__), "netcdf_fields": sha256(package_root() / "src/observatory/netcdf_fields.py")},
        "knobs": {"top_altitude_m": top, "column_spacing_m": spacing},
    }
    key = hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()
    out = root / "outputs/atmosphere" / key[:16]
    manifest_path = out / "manifest.json"
    if manifest_path.is_file():
        manifest = json.loads(manifest_path.read_text())
        if manifest.get("identity") == identity and manifest.get("status") == "complete":
            # rewriting an unchanged manifest would change its bytes and with them the key of every shell computed from it
            print(f"[cache hit] Earth atmosphere key={key[:16]} path={manifest_path} created_at={manifest['created_at']} age_s={time.time() - manifest_path.stat().st_mtime:.1f} saved_s={manifest['elapsed_s']:.1f}", flush=True)
            atomic_json(root / "outputs/atmosphere/latest.json", {"manifest": str(manifest_path), "sha256": sha256(manifest_path), "created_at": manifest["created_at"]})
            return manifest
    print(f"[cache miss] Earth atmosphere key={key[:16]} path={manifest_path}", flush=True)
    aerosol, aerosol_spectral = aerosol_model(spec, directory, observer, target)
    coefficients = {
        "rayleigh_scattering_per_m": rayleigh_rgb.tolist(),
        "ozone_absorption_per_m_at_reference": ozone_rgb.tolist(),
        "ozone_absorption_unbounded_per_m_at_reference": ozone_raw.tolist(),
        "ozone_reference_number_density_m3": ozone_reference,
        "rayleigh_vertical_optical_depth": (rayleigh_rgb * air_column_m).tolist(),
        "ozone_vertical_optical_depth": (ozone_rgb * ozone_column_relative).tolist(),
        "air_column_equivalent_height_m": air_column_m,
        "ozone_column_equivalent_height_m": ozone_column_relative,
        "aerosol_vertical_optical_depth": np.sum([layer["vertical_optical_depth"] for layer in aerosol["layers"]], axis=0).tolist(),
    }
    tau_spectral = (
        np.interp(observer.points, wavelength, tau)
        + np.interp(observer.points, ozone_wavelength, ozone_sigma) * ozone_reference * ozone_column_relative
        + np.interp(observer.points, aerosol_spectral["wavelength_nm"], aerosol_spectral["column_optical_depth"])
    )
    tau_rgb = np.asarray(coefficients["rayleigh_vertical_optical_depth"]) + np.asarray(coefficients["ozone_vertical_optical_depth"]) + np.asarray(coefficients["aerosol_vertical_optical_depth"])
    transmittance = []
    for airmass in config["rendering_primaries"]["transmittance_airmasses"]:
        spectral = observer.rgb(np.exp(-airmass * tau_spectral)) / observer.solar_rgb
        transmittance.append({"airmass": airmass, "spectral_rgb": spectral.tolist(), "channel_exponential": np.exp(-airmass * tau_rgb).tolist()})
    print(f"coefficients {json.dumps(coefficients)}", flush=True)
    for row in transmittance:
        print(f"transmitted colour airmass={row['airmass']} spectral={np.round(row['spectral_rgb'], 4).tolist()} channel_exponential={np.round(row['channel_exponential'], 4).tolist()}", flush=True)

    out.mkdir(parents=True, exist_ok=True)
    figure = summary_figure(out, z, air, ozone, (wavelength, tau), (ozone_wavelength, ozone_sigma), coefficients, aerosol)
    manifest = {
        "schema": "observatory-earth-atmosphere-manifest-v1",
        "status": "complete",
        "identity": identity,
        "identity_key": key,
        "config": {"path": str(config_path), "sha256": sha256(config_path)},
        "sources": sources,
        "checks": {"standard_atmosphere": standard_check, "ozone_column": ozone_check, "rayleigh_audit": rayleigh_audit, "ozone_audit": ozone_audit},
        "profile": {"top_altitude_m": top, "density_at_top_relative": float(air[-1]), "ozone_weighted_temperature_k": weighted_temperature},
        "coefficients": coefficients,
        "aerosol": aerosol,
        "modis": modis,
        "opac_members": opac_members,
        "transmittance_check": transmittance,
        "observer": observer.identity,
        "figure": figure,
        "qualification": "clear-sky mid-latitude standard atmosphere with Rayleigh scattering, ozone absorption and a three-layer OPAC maritime aerosol whose boundary layer is fitted to the September 2025 MODIS Aqua ocean-mean optical depth at 443 and 869 nm; no cloud optics, water vapour, land aerosol or epoch-specific profile; channel coefficients and phase functions match single-scattered and first-order-attenuated sunlight colour, and the transmittance check reports the error at long paths",
        "job_id": os.environ.get("SLURM_JOB_ID"),
        "created_at": utc(),
        "elapsed_s": time.perf_counter() - started,
    }
    atomic_json(out / "manifest.json", manifest)
    atomic_json(root / "outputs/atmosphere/latest.json", {"manifest": str(out / "manifest.json"), "sha256": sha256(out / "manifest.json"), "created_at": manifest["created_at"]})
    print(f"Earth atmosphere manifest {out / 'manifest.json'} key={key[:16]} elapsed_s={manifest['elapsed_s']:.1f}", flush=True)
    return manifest


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--attempt", required=True, type=Path)
    args = parser.parse_args()
    main(args.attempt)
