"""Earth's clear-sky atmosphere: the sourced medium, the thin-walled shell above the reference ellipsoid that carries its scattered sunlight as a measured BSDF, and the Sun-cosine lighting of the land, ocean and cloud materials under it."""

from __future__ import annotations

import json
import re
from pathlib import Path

import numpy as np

from .common import input_directory, knob, sha256
from .layout import package_root

# RTX evaluates volume coefficients per sample only on meshes flagged isVolume and bound to a material it recognises by name as a procedural
# volume; any other volume material takes the homogeneous subsurface path with the coefficients read once where a ray enters (probes 20260923T031703Z, 20260923T033241Z)
PATHS = {
    "volume": ("EarthAtmosphereVolume.mdl", "OmniVolumePerlinNoise"),
    "subsurface": ("EarthAtmosphere.mdl", "EarthAtmosphere"),
}
COLOUR_INPUTS = ("rayleigh_scattering", "aerosol_scattering", "aerosol_absorption", "ozone_absorption")
FLOAT_INPUTS = ("rayleigh_scale_height_m", "aerosol_scale_height_m", "top_altitude_m", "coefficient_scale", "anisotropy", "meters_per_unit")


def mdl_path(path="volume"):
    return package_root() / "assets/materials/observatory" / PATHS[path][0]


def pck_radii_m(path, body_id):
    """Triaxial radii of one body from a retained SPICE text kernel, in metres."""
    text = Path(path).read_text()
    data = "".join(part.split("\\begintext")[0] for part in text.split("\\begindata")[1:])
    match = re.search(rf"BODY{int(body_id)}_RADII\s*=\s*\(([^)]*)\)", data)
    if match is None:
        raise ValueError(f"{path} declares no BODY{body_id}_RADII")
    radii = np.array([float(value.replace("D", "E")) for value in match.group(1).split()]) * 1e3
    if radii.shape != (3,) or not np.all(np.isfinite(radii)) or np.any(radii <= 0):
        raise ValueError(f"{path} BODY{body_id}_RADII is not three positive values: {radii}")
    return radii


BOLTZMANN_J_K = 1.380649e-23  # exact by the 2019 SI definition
STANDARD_TEMPERATURE_K = 273.15  # the atm-cm column unit is referred to 0 degrees Celsius and one standard atmosphere
STANDARD_PRESSURE_PA = 101325.0


def config():
    return json.loads((package_root() / "config/observatory/earth_atmosphere.json").read_text())


def standard_atmosphere(definition, z_m):
    """Temperature, pressure, density and number density relative to sea level of the U.S. Standard Atmosphere 1976 below 86 km, from its defining constants."""
    c = {key: row["value"] for key, row in definition["constants"].items()}
    base = np.asarray(definition["layers"]["base_geopotential_km_prime"], dtype=float) * 1e3
    gradient = np.asarray(definition["layers"]["molecular_scale_temperature_gradient_K_per_km_prime"], dtype=float) * 1e-3
    exponent_scale = c["g0_prime_m2_s2_per_geopotential_m"] * c["M0_kg_per_kmol"] / c["R_star_J_per_kmol_K"]

    def pressure(p_base, t_base, lapse, dh):
        t = t_base + lapse * dh
        if lapse == 0:
            return t, p_base * np.exp(-exponent_scale * dh / t_base)
        return t, p_base * (t_base / t) ** (exponent_scale / lapse)

    base_t, base_p = [c["T0_K"]], [c["P0_Pa"]]
    for b in range(len(gradient)):
        t, p = pressure(base_p[b], base_t[b], gradient[b], base[b + 1] - base[b])
        base_t.append(float(t))
        base_p.append(float(p))
    z = np.asarray(z_m, dtype=float)
    if np.any(z < 0) or np.any(z > definition["domain_top_geometric_m"]):
        raise ValueError(f"standard atmosphere evaluated outside 0 to {definition['domain_top_geometric_m']} m")
    h = c["g0_m_s2"] / c["g0_prime_m2_s2_per_geopotential_m"] * c["r0_m"] * z / (c["r0_m"] + z)
    layer = np.clip(np.searchsorted(base, h, side="right") - 1, 0, len(gradient) - 1)
    t = np.empty_like(h)
    p = np.empty_like(h)
    for b in np.unique(layer):
        mask = layer == b
        t[mask], p[mask] = pressure(base_p[b], base_t[b], gradient[b], h[mask] - base[b])
    rho = p * c["M0_kg_per_kmol"] / (c["R_star_J_per_kmol_K"] * t)
    return {"geopotential_m": h, "temperature_k": t, "pressure_pa": p, "density_kg_m3": rho, "number_relative": (p / t) / (c["P0_Pa"] / c["T0_K"])}


def check_standard_atmosphere(definition):
    """Compare the evaluated standard with the rows read from its printed table."""
    rows = definition["check_rows"]["rows"]
    state = standard_atmosphere(definition, [row["Z_m"] for row in rows])
    report = []
    for i, row in enumerate(rows):
        entry = {"Z_m": row["Z_m"], "pdf_page": row["pdf_page"], "rho_relative_error": float(state["density_kg_m3"][i] / row["rho_kg_m3"] - 1), "T_error_K": float(state["temperature_k"][i] - row["T_K"])}
        if "P_mb" in row:
            entry["P_relative_error"] = float(state["pressure_pa"][i] / (row["P_mb"] * 100) - 1)
        report.append(entry)
    worst = max(max(abs(entry["rho_relative_error"]), abs(entry.get("P_relative_error", 0.0))) for entry in report)
    tolerance = definition["check_rows"]["tolerance_relative"]
    if worst > tolerance:
        raise ValueError(f"standard atmosphere differs from its printed table by {worst:.3g} relative (tolerance {tolerance})")
    return {"rows": report, "worst_relative_error": worst, "tolerance": tolerance}


def log_linear(x, xs, ys):
    """Interpolate a positive quantity linearly in its logarithm between tabulated rows."""
    return np.exp(np.interp(x, xs, np.log(ys)))


def ozone_number_density(profile, z_m):
    """Ozone number density of the transcribed mid-latitude model: held below its first row, log-linear between rows, zero above its last."""
    z = np.asarray(z_m, dtype=float)
    rows = np.asarray(profile["geometric_altitude_m"], dtype=float)
    values = np.asarray(profile["number_density_m3"], dtype=float)
    if np.any(np.diff(rows) <= 0) or np.any(values <= 0) or len(rows) != len(values):
        raise ValueError("ozone profile rows must be strictly increasing with positive densities")
    result = log_linear(np.clip(z, rows[0], rows[-1]), rows, values)
    return np.where(z > rows[-1], 0.0, result)


def segment_column(z, n):
    """Exact column of a profile that is exponential between samples."""
    z, n = np.asarray(z, dtype=float), np.asarray(n, dtype=float)
    a, b, dz = n[:-1], n[1:], np.diff(z)
    ratio = np.divide(b, a, out=np.ones_like(a), where=a > 0)
    equal = np.isclose(ratio, 1.0, rtol=1e-12) | (a <= 0) | (b <= 0)
    exponential = np.where(equal, 0.0, dz * (b - a) / np.log(np.where(equal, 2.0, ratio)))
    return float(np.sum(np.where(equal, dz * (a + b) / 2, exponential)))


def check_ozone_column(profile):
    """Integrate the transcribed ozone profile and compare it with the table's printed total."""
    rows = np.asarray(profile["geometric_altitude_m"], dtype=float)
    values = np.asarray(profile["number_density_m3"], dtype=float)
    column = rows[0] * values[0] + segment_column(rows, values)
    atm_cm = STANDARD_PRESSURE_PA / (BOLTZMANN_J_K * STANDARD_TEMPERATURE_K) * 1e-2
    total = column / atm_cm
    error = total / profile["printed_total_atm_cm"] - 1
    if abs(error) > profile["column_tolerance_relative"]:
        raise ValueError(f"transcribed ozone column {total:.4f} atm-cm differs from the printed {profile['printed_total_atm_cm']} by {error:.3%}")
    return {"column_m2": column, "column_atm_cm": total, "printed_atm_cm": profile["printed_total_atm_cm"], "relative_error": error}


def read_rayleigh_table(path):
    """Wavelength, sea-level Rayleigh optical thickness and depolarization from the OBPG table, with its audit."""
    rows = []
    in_header = True
    for line in Path(path).read_text().splitlines():
        if in_header:
            in_header = not line.startswith("/end_header")
            continue
        if line.strip():
            rows.append([float(value) for value in line.split()])
    table = np.asarray(rows, dtype=float)
    audit = {
        "rows": int(len(table)),
        "columns": int(table.shape[1]),
        "missing_rows": int(np.sum(np.any(table == -999, axis=1))),
        "duplicate_wavelengths": int(len(table) - len(np.unique(table[:, 0]))),
        "increasing": bool(np.all(np.diff(table[:, 0]) > 0)),
        "nonpositive_tau": int(np.sum(table[:, 1] <= 0)),
        "wavelength_range_nm": [float(table[0, 0]), float(table[-1, 0])],
    }
    if table.shape[1] != 3 or audit["missing_rows"] or audit["duplicate_wavelengths"] or not audit["increasing"] or audit["nonpositive_tau"]:
        raise ValueError(f"Rayleigh table failed its audit: {audit}")
    return table[:, 0], table[:, 1], table[:, 2], audit


def read_ozone_cross_section(path, header_lines, temperatures_k, temperature_k):
    """Wavelength and ozone cross-section in square metres per molecule at the tabulated temperature nearest the requested one, with its audit."""
    table = np.loadtxt(path, skiprows=header_lines)
    if table.shape[1] != 1 + len(temperatures_k):
        raise ValueError(f"ozone table has {table.shape[1]} columns for {len(temperatures_k)} temperatures")
    column = int(np.argmin(np.abs(np.asarray(temperatures_k, dtype=float) - temperature_k)))
    wavelength, sigma = table[:, 0], table[:, 1 + column] * 1e-4
    audit = {
        "rows": int(len(table)),
        "duplicate_wavelengths": int(len(table) - len(np.unique(wavelength))),
        "increasing": bool(np.all(np.diff(wavelength) > 0)),
        "nonfinite": int(np.sum(~np.isfinite(sigma))),
        "negative_values": int(np.sum(sigma < 0)),
        "wavelength_range_nm": [float(wavelength[0]), float(wavelength[-1])],
        "temperature_k": float(temperatures_k[column]),
        "requested_temperature_k": float(temperature_k),
        "cleaning": "none; negative measured values are kept and counted, the observer-weighted integral decides",
    }
    if audit["duplicate_wavelengths"] or not audit["increasing"] or audit["nonfinite"]:
        raise ValueError(f"ozone cross-section failed its audit: {audit}")
    return wavelength, sigma, audit


def read_opac_component(path):
    """One OPAC 4.0 component file: coefficients per particle per cm3 by wavelength and the volume phase function by scattering angle and wavelength."""
    rows, phase, phase_wavelengths, in_phase = [], [], None, False
    for line in Path(path).read_text().splitlines():
        if "volume phase function" in line:
            in_phase = True
            continue
        if not in_phase:
            if re.match(r"^#\s+\d\.\d+E[+-]\d+\s", line):
                rows.append([float(value) for value in line[1:].split()])
        elif line.startswith("#"):
            if "|" in line and re.search(r"\dE[+-]\d", line):
                phase_wavelengths = [float(value) for value in line.split("|", 1)[1].split()]
        elif line.strip():
            phase.append([float(value) for value in line.split()])
    table, block = np.asarray(rows), np.asarray(phase)
    if table.ndim != 2 or table.shape[1] < 6 or block.ndim != 2 or phase_wavelengths is None:
        raise ValueError(f"{path} is not an OPAC component file")
    if block.shape[1] != table.shape[0] + 1 or not np.allclose(phase_wavelengths, table[:, 0]):
        raise ValueError(f"{path}: the phase-function wavelengths differ from the coefficient wavelengths")
    return {
        "wavelength_nm": table[:, 0] * 1e3,
        "extinction_per_km": table[:, 1],
        "scattering_per_km": table[:, 2],
        "absorption_per_km": table[:, 3],
        "angles_deg": block[:, 0],
        "phase_per_km_sr": block[:, 1:],
    }


def opac_mixture(components):
    """OPAC's mixing rule: the number-weighted sum of component coefficients and volume phase functions, given (particles per cm3, component) pairs."""
    first = next(iter(components.values()))[1]
    for number, data in components.values():
        if number < 0 or not np.array_equal(data["wavelength_nm"], first["wavelength_nm"]) or not np.array_equal(data["angles_deg"], first["angles_deg"]):
            raise ValueError("OPAC mixture components need nonnegative numbers and shared wavelength and angle grids")
    mixture = {"wavelength_nm": first["wavelength_nm"], "angles_deg": first["angles_deg"]}
    for key in ("extinction_per_km", "scattering_per_km", "absorption_per_km", "phase_per_km_sr"):
        mixture[key] = sum(number * data[key] for number, data in components.values())
    return mixture


def log_interp(x, xs, ys):
    """Interpolation linear in the logarithms of both axes, for positive spectral coefficients."""
    return np.exp(np.interp(np.log(x), np.log(xs), np.log(ys)))


def layer_shape(layer, z_m):
    """OPAC's exponential aerosol profile relative to its sea-level reference, zero outside the layer; no scale height is a homogeneous layer."""
    z_km = np.asarray(z_m, dtype=float) / 1e3
    inside = (z_km >= layer["bottom_km"]) & (z_km < layer["top_km"])
    shape = np.ones_like(z_km) if layer["scale_height_km"] is None else np.exp(-z_km / layer["scale_height_km"])
    return np.where(inside, shape, 0.0)


def layer_column_km(layer):
    """The integral of a layer's shape over its extent in km, the effective height OPAC multiplies the reference extinction by."""
    if layer["scale_height_km"] is None:
        return layer["top_km"] - layer["bottom_km"]
    z = layer["scale_height_km"]
    return z * (np.exp(-layer["bottom_km"] / z) - np.exp(-layer["top_km"] / z))


def decode_packed(raw, attributes, xp):
    """Decode a packed integer Level-3 field: fill and declared valid range on the stored integers, then scale and offset."""
    raw = xp.asarray(raw)
    valid = (raw != attributes["_FillValue"]) & (raw >= attributes["valid_min"]) & (raw <= attributes["valid_max"])
    return raw.astype(xp.float64) * attributes["scale_factor"] + attributes["add_offset"], valid


def modis_aerosol_mean(aot, aot_attributes, angstrom, angstrom_attributes, latitude_deg, xp):
    """Cosine-latitude area-weighted ocean means of the 869 nm aerosol optical thickness and of the 443 nm thickness its Angstrom exponent implies."""
    tau, tau_valid = decode_packed(aot, aot_attributes, xp)
    alpha, alpha_valid = decode_packed(angstrom, angstrom_attributes, xp)
    both = tau_valid & alpha_valid
    area = xp.cos(xp.radians(xp.asarray(latitude_deg, dtype=xp.float64)))[:, None]
    weight = xp.where(both, area, 0.0)
    total = float(weight.sum())
    if total <= 0:
        raise ValueError("no cell is valid in both MODIS aerosol products")
    tau_869 = float((weight * tau).sum()) / total
    tau_443 = float((weight * tau * (869.0 / 443.0) ** alpha).sum()) / total
    return {
        "tau_869": tau_869,
        "tau_443": tau_443,
        "angstrom_effective_443_869": float(np.log(tau_443 / tau_869) / np.log(869.0 / 443.0)),
        "angstrom_area_mean": float((weight * alpha).sum()) / total,
        "valid_cells": int(both.sum()),
        "valid_area_fraction": total / float((area * xp.ones_like(tau)).sum()),
    }


def fit_boundary_layer(boundary, sea_salt_ratio, background, column_km, target, wavelengths_nm=(443.0, 869.0)):
    """Water-soluble and sea-salt number densities of the boundary layer that give the aerosol column the target optical depths at two wavelengths."""
    waso, ssam, sscm = (boundary[name] for name in ("waso", "ssam", "sscm"))
    matrix, rhs = [], []
    for wavelength, tau in zip(wavelengths_nm, (target["tau_443"], target["tau_869"]), strict=True):
        per_waso = log_interp(wavelength, waso["wavelength_nm"], waso["extinction_per_km"]) * column_km
        per_salt = (log_interp(wavelength, ssam["wavelength_nm"], ssam["extinction_per_km"]) + sea_salt_ratio * log_interp(wavelength, sscm["wavelength_nm"], sscm["extinction_per_km"])) * column_km
        matrix.append([per_waso, per_salt])
        rhs.append(tau - sum(log_interp(wavelength, row["wavelength_nm"], row["extinction_per_km"]) * row["column_km"] for row in background))
    numbers = np.linalg.solve(np.asarray(matrix), np.asarray(rhs))
    if np.any(numbers < 0):
        raise ValueError(f"the MODIS column {target} needs negative boundary-layer number densities {numbers.tolist()}; the maritime components cannot reproduce it")
    return {"waso_per_cm3": float(numbers[0]), "ssam_per_cm3": float(numbers[1]), "sscm_per_cm3": float(numbers[1] * sea_salt_ratio), "wavelengths_nm": list(wavelengths_nm)}


def solar_spectrum(root):
    """The retained TSIS-1 HSRS reference spectrum the scene's solar light is integrated from."""
    manifest = json.loads((input_directory(root, "solar") / "hsrs/manifest.json").read_text())
    source = next(row for row in manifest["records"] if row["path"].endswith(".csv"))
    if sha256(source["path"]) != source["sha256"]:
        raise ValueError("solar spectrum checksum changed")
    table = np.loadtxt(source["path"], delimiter=",", skiprows=1)
    keep = np.isfinite(table[:, 0]) & np.isfinite(table[:, 1]) & (table[:, 1] >= 0)
    return table[keep, 0], table[keep, 1], source


class ObserverIntegral:
    """Exact Simpson integration of the solar spectrum times the CIE observer times a spectral factor over their union of knots, in the rendering primaries."""

    def __init__(self, root):
        from .colorimetry import Colorimetry
        from .spectral_response import response_grid

        self.model = Colorimetry(root)
        convention_path = package_root() / "config/observatory/spectral_conventions.json"
        wavelength, flux, self.source = solar_spectrum(root)
        grid, observer = response_grid(wavelength, self.model.wavelength, json.loads(convention_path.read_text()))
        self.grid = grid
        self.points = np.stack((grid[:-1], (grid[:-1] + grid[1:]) / 2, grid[1:]))
        weights = np.diff(grid)[None, :] * np.array([1.0, 4.0, 1.0])[:, None] / 6
        cmf = np.stack([np.interp(self.points, observer, self.model.cmf[:, i]) for i in range(self.model.cmf.shape[1])], axis=-1)
        self.base = (np.interp(self.points, wavelength, flux) * weights)[..., None] * cmf
        self.solar_rgb = self.rgb(np.ones_like(self.points))
        if np.any(self.solar_rgb <= 0):
            raise ValueError("solar spectrum has a nonpositive rendering-primary channel")
        self.identity = {"solar": self.source, "cie_sha256": sha256(self.model.source), "convention_sha256": sha256(convention_path), "grid_rows": int(len(grid))}

    def rgb(self, factor):
        xyz = np.sum(self.base * np.asarray(factor)[..., None], axis=(0, 1))
        return xyz @ self.model.xyz_to_rgb.T

    def sample(self, wavelength, values):
        wavelength = np.asarray(wavelength, dtype=float)
        if wavelength[0] > self.grid[0] or wavelength[-1] < self.grid[-1]:
            raise ValueError(f"spectrum {wavelength[0]}-{wavelength[-1]} nm does not cover the observer grid {self.grid[0]:.3f}-{self.grid[-1]:.3f} nm")
        return np.interp(self.points, wavelength, values)

    def coefficient(self, wavelength, values):
        """Rendering-primary coefficients whose single-scattered or first-order-attenuated sunlight has the spectral result's colour."""
        return self.rgb(self.sample(wavelength, values)) / self.solar_rgb


def write_png16(path, array):
    """Write an unsigned 16-bit RGB PNG with no filtering, atomically."""
    import struct
    import zlib

    data = np.ascontiguousarray(array, dtype=">u2")
    if data.ndim != 3 or data.shape[2] != 3:
        raise ValueError("expected an RGB array")
    height, width, _ = data.shape
    raw = b"".join(b"\x00" + data[row].tobytes() for row in range(height))

    def chunk(tag, payload):
        return struct.pack(">I", len(payload)) + tag + payload + struct.pack(">I", zlib.crc32(tag + payload) & 0xFFFFFFFF)

    body = b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", width, height, 16, 2, 0, 0, 0)) + chunk(b"IDAT", zlib.compress(raw, 9)) + chunk(b"IEND", b"")
    path = Path(path)
    temporary = path.with_name(path.name + ".partial")
    temporary.write_bytes(body)
    temporary.replace(path)


def read_png16(path):
    """Decode an unsigned 16-bit RGB PNG written by write_png16."""
    import struct
    import zlib

    body = Path(path).read_bytes()
    position, chunks = 8, {}
    while position < len(body):
        length = struct.unpack(">I", body[position : position + 4])[0]
        tag = body[position + 4 : position + 8]
        chunks.setdefault(tag, b"")
        chunks[tag] += body[position + 8 : position + 8 + length]
        position += 12 + length
    width, height, depth, colour = struct.unpack(">IIBB", chunks[b"IHDR"][:10])
    if depth != 16 or colour != 2:
        raise ValueError(f"{path} is not a 16-bit RGB PNG")
    raw = np.frombuffer(zlib.decompress(chunks[b"IDAT"]), dtype=np.uint8).reshape(height, 1 + width * 6)
    if np.any(raw[:, 0]):
        raise ValueError(f"{path} uses PNG row filters this reader does not decode")
    return raw[:, 1:].copy().view(">u2").reshape(height, width, 3).astype(np.uint16)


def encode_log_profile(log_density, log_range):
    """Map natural-log relative densities in [-log_range, 0] to unsigned 16-bit values 1 + ln / log_range."""
    value = np.clip(1.0 + np.asarray(log_density, dtype=float) / log_range, 0.0, 1.0)
    return np.round(value * 65535.0).astype(np.uint16)


def decode_log_profile(encoded, log_range):
    return (np.asarray(encoded, dtype=float) / 65535.0 - 1.0) * log_range


MBSDF_MAGIC = b"NVIDIA ARC MBSDF V1\n"
RAYLEIGH_PHASE_NORM = 3.0 / (16.0 * np.pi)  # Rayleigh phase function per steradian, integrating to one over the sphere


class Medium:
    """Altitude profile of the sourced medium on the array module that evaluates it, with per-channel coefficients in inverse metres: Rayleigh air, ozone, and the manifest's aerosol layers each with its own profile and tabulated phase function."""

    def __init__(self, manifest, definition, profile, spacing_m, xp):
        self.xp = xp
        c = manifest["coefficients"]
        top = manifest["profile"]["top_altitude_m"]
        z = np.linspace(0.0, top, int(round(top / spacing_m)) + 1)
        air = standard_atmosphere(definition, z)["number_relative"]
        ozone = ozone_number_density(profile, z) / c["ozone_reference_number_density_m3"]
        self.top = float(top)
        self.z = xp.asarray(z)
        self.log_air = xp.asarray(np.log(air))
        self.ozone = xp.asarray(ozone)
        self.scattering = xp.asarray(c["rayleigh_scattering_per_m"], dtype=xp.float64)
        self.ozone_absorption = xp.asarray(c["ozone_absorption_per_m_at_reference"], dtype=xp.float64)
        self.layers = []
        for layer in manifest.get("aerosol", {}).get("layers", []):
            self.layers.append(
                {
                    "name": layer["name"],
                    "shape": xp.asarray(layer_shape(layer["profile"], z)),
                    "scattering": xp.asarray(layer["scattering_per_m_at_reference"], dtype=xp.float64),
                    "absorption": xp.asarray(layer["absorption_per_m_at_reference"], dtype=xp.float64),
                    "angles_rad": xp.asarray(np.radians(layer["phase"]["angles_deg"])),
                    "phase_per_sr": xp.asarray(np.asarray(layer["phase"]["per_sr_rgb"], dtype=float)),
                }
            )

    def _profile(self, table, h):
        return self.xp.interp(h.ravel(), self.z, table).reshape(h.shape)[..., None]

    def components(self, altitude):
        """Per-constituent scattering coefficients per channel at altitudes, Rayleigh first and then each aerosol layer, zero above the top of the profile."""
        xp = self.xp
        inside = (altitude <= self.top)[..., None]
        h = xp.clip(altitude, 0.0, self.top)
        air = xp.exp(xp.interp(h.ravel(), self.z, self.log_air)).reshape(h.shape)[..., None]
        out = [xp.where(inside, air * self.scattering, 0.0)]
        out.extend(xp.where(inside, self._profile(layer["shape"], h) * layer["scattering"], 0.0) for layer in self.layers)
        return out

    def coefficients(self, altitude):
        """Total scattering and extinction per channel at altitudes, zero above the top of the profile."""
        xp = self.xp
        inside = (altitude <= self.top)[..., None]
        h = xp.clip(altitude, 0.0, self.top)
        scattering = sum(self.components(altitude))
        absorption = self._profile(self.ozone, h) * self.ozone_absorption
        for layer in self.layers:
            absorption = absorption + self._profile(layer["shape"], h) * layer["absorption"]
        return scattering, scattering + xp.where(inside, absorption, 0.0)

    def phases(self, cos_scatter):
        """Phase functions per steradian of each constituent at the cosines of the scattering angle, Rayleigh first, each shaped (..., 3)."""
        xp = self.xp
        out = [(RAYLEIGH_PHASE_NORM * (1 + cos_scatter * cos_scatter))[..., None] * xp.ones(3)]
        angle = xp.arccos(xp.clip(cos_scatter, -1.0, 1.0)).ravel()
        for layer in self.layers:
            out.append(xp.stack([xp.interp(angle, layer["angles_rad"], layer["phase_per_sr"][:, c]) for c in range(3)], axis=-1).reshape(*cos_scatter.shape, 3))
        return out


def sun_transmittance_table(medium, radius_m, top_m, radii, cosines, steps):
    """Transmittance from a point at radius r toward the Sun at zenith cosine mu, zero where the planet occludes it."""
    xp = medium.xp
    shell = radius_m + top_m
    r = xp.asarray(radii)[:, None]
    mu = xp.asarray(cosines)[None, :]
    occluded = (mu < 0) & (r * r * (1 - mu * mu) < radius_m * radius_m)
    distance = -r * mu + xp.sqrt(xp.maximum(r * r * (mu * mu - 1) + shell * shell, 0.0))
    fractions = (xp.arange(steps) + 0.5) / steps
    tau = xp.zeros((r.shape[0], mu.shape[1], 3))
    for fraction in fractions:
        s = distance * fraction
        height = xp.sqrt(r * r + s * s + 2 * r * s * mu) - radius_m
        _, extinction = medium.coefficients(height)
        tau += extinction * (distance / steps)[..., None]
    return xp.where(occluded[..., None], 0.0, xp.exp(-tau))


def bilinear_table(table, radii, cosines, xp):
    """Bilinear lookup of a (radius, zenith cosine, channel) table on uniform axes."""
    radius_step = (radii[-1] - radii[0]) / (len(radii) - 1)
    cosine_step = (cosines[-1] - cosines[0]) / (len(cosines) - 1)

    def lookup(r, mu):
        u = xp.clip((r - radii[0]) / radius_step, 0, len(radii) - 1.000001)
        v = xp.clip((mu - cosines[0]) / cosine_step, 0, len(cosines) - 1.000001)
        i, j = xp.floor(u).astype(xp.int64), xp.floor(v).astype(xp.int64)
        a, b = (u - i)[..., None], (v - j)[..., None]
        return (1 - a) * ((1 - b) * table[i, j] + b * table[i, j + 1]) + a * ((1 - b) * table[i + 1, j] + b * table[i + 1, j + 1])

    return lookup


def multiple_scattering_table(medium, radius_m, top_m, sun_table, radii, cosines, directions, steps):
    """Hillaire (2020) isotropic multiple-scattering source per unit solar irradiance at radius r and Sun zenith cosine mu: the second-order radiance through a uniform phase, summed over all higher orders as L2 / (1 - f_ms)."""
    xp = medium.xp
    sun_lookup = bilinear_table(*sun_table, xp)
    shell = radius_m + top_m
    # spherical Fibonacci directions, uniform over the sphere
    k = xp.arange(directions) + 0.5
    cos_d = 1.0 - 2.0 * k / directions
    sin_d = xp.sqrt(1.0 - cos_d * cos_d)
    azimuth = np.pi * (1.0 + 5.0**0.5) * k
    dirs = xp.stack((sin_d * xp.cos(azimuth), sin_d * xp.sin(azimuth), cos_d), axis=-1)
    r = xp.asarray(radii)[:, None]
    b = r * dirs[None, :, 2]
    exit_length = -b + xp.sqrt(xp.maximum(b * b - (r * r - shell * shell), 0.0))
    ground_disc = b * b - (r * r - radius_m * radius_m)
    ground = (b < 0) & (ground_disc >= 0)
    length = xp.where(ground, -b - xp.sqrt(xp.maximum(ground_disc, 0.0)), exit_length)
    ds = length / steps
    mu = xp.asarray(cosines)
    sun = xp.stack((xp.sqrt(xp.maximum(1.0 - mu * mu, 0.0)), xp.zeros_like(mu), mu), axis=-1)
    second = xp.zeros((len(radii), len(cosines), directions, 3))
    transfer = xp.zeros((len(radii), directions, 3))
    optical = xp.zeros((len(radii), directions, 3))
    uniform = 1.0 / (4.0 * np.pi)
    for step in range(steps):
        s = (step + 0.5) * ds
        point = xp.stack((dirs[None, :, 0] * s, dirs[None, :, 1] * s, r + dirs[None, :, 2] * s), axis=-1)
        radius = xp.linalg.norm(point, axis=-1)
        scattering, extinction = medium.coefficients(radius - radius_m)
        path = xp.exp(-(optical + 0.5 * extinction * ds[..., None]))
        sample_mu = xp.einsum("rdk,mk->rmd", point / radius[..., None], sun)
        source = (scattering * path * ds[..., None])[:, None, :, :]
        second += source * uniform * sun_lookup(xp.broadcast_to(radius[:, None, :], sample_mu.shape), sample_mu)
        transfer += scattering * path * ds[..., None]
        optical += extinction * ds[..., None]
    l2 = second.mean(axis=2)
    f_ms = transfer.mean(axis=1)[:, None, :]
    if float(xp.max(f_ms)) >= 1.0:
        raise ValueError(f"multiple-scattering transfer fraction {float(xp.max(f_ms))} is not below one")
    return l2 / (1.0 - f_ms), {"transfer_fraction_max": float(xp.max(f_ms)), "transfer_fraction_ground_rgb": [float(v) for v in f_ms[0, 0]]}


def single_scatter_mbsdf(medium, radius_m, shell_m, resolution_theta, resolution_phi, steps, sun_table, cosine_floor, xp, multiple_scattering=None):
    """Spherical scattering BSDF of the whole atmosphere seen at the shell, per constituent phase function plus the isotropic multiple-scattering source when a table is given: reflection with the Sun above the shell's local horizon, transmission with it below, per MBSDF convention theta in [0, pi/2] and delta phi in [0, pi] endpoints inclusive, delta phi zero on the viewer's side."""
    sun_lookup = bilinear_table(*sun_table, xp)
    ms_lookup = bilinear_table(*multiple_scattering, xp) if multiple_scattering is not None else None
    shell = radius_m + shell_m
    theta = xp.linspace(0.0, np.pi / 2, resolution_theta)
    phi = xp.linspace(0.0, np.pi, resolution_phi)
    view_theta = theta[:, None]
    view_sin, view_cos = xp.sin(view_theta), xp.cos(view_theta)
    # the view ray enters at the pole of the shell heading inward; it ends on the planet or where it leaves the shell
    ground = shell * view_sin < radius_m
    length = xp.where(ground, shell * view_cos - xp.sqrt(xp.maximum(radius_m * radius_m - (shell * view_sin) ** 2, 0.0)), 2 * shell * view_cos)
    ds = length / steps
    direction = xp.concatenate((-view_sin, xp.zeros_like(view_sin), -view_cos), axis=1)
    blocks = {}
    for block in ("reflection", "transmission"):
        # axes: incident (Sun) theta, outgoing (view) theta, delta phi
        sun_theta = theta if block == "reflection" else np.pi - theta
        sun = xp.stack(
            (xp.sin(sun_theta)[:, None] * xp.cos(phi)[None, :], xp.sin(sun_theta)[:, None] * xp.sin(phi)[None, :], xp.broadcast_to(xp.cos(sun_theta)[:, None], (resolution_theta, resolution_phi))),
            axis=-1,
        )
        # the cosine of the angle between the view ray and the direction to the Sun is the cosine of the photon's scattering angle
        phases = medium.phases(xp.einsum("vk,ipk->ivp", direction, sun))
        radiance = xp.zeros((resolution_theta, resolution_theta, resolution_phi, 3))
        optical = xp.zeros((resolution_theta, 3))
        for step in range(steps):
            s = (step + 0.5) * ds
            point = xp.concatenate((-view_sin * s, xp.zeros_like(s), shell - view_cos * s), axis=1)
            r = xp.linalg.norm(point, axis=1)
            altitude = r - radius_m
            parts = medium.components(altitude)
            _, extinction = medium.coefficients(altitude)
            weight = xp.exp(-(optical + 0.5 * extinction * ds)) * ds
            mu = xp.einsum("vk,ipk->ivp", point / r[:, None], sun)
            radii = xp.broadcast_to(r[None, :, None], mu.shape)
            source = sum((part * weight)[None, :, None, :] * phase for part, phase in zip(parts, phases, strict=True))
            radiance += source * sun_lookup(radii, mu)
            if ms_lookup is not None:
                radiance += (sum(parts) * weight)[None, :, None, :] * ms_lookup(radii, mu)
            optical += extinction * ds
        cosine = xp.maximum(xp.abs(xp.cos(sun_theta)), cosine_floor)
        blocks[block] = radiance / cosine[:, None, None, None]
    return blocks, {"ground": ground[:, 0], "path_length_m": length[:, 0], "view_transmittance": xp.exp(-optical)}


TEXTURE_STREAMING_SETTING = "/rtx-transient/resourcemanager/enableTextureStreaming"


def texture_streaming():
    """Whether RTX streams textures; off by default because streaming leaves the first MDL material to reference a texture at a low mip for good (probes 20260924T023350Z and 20260924T023351Z), and the atmosphere-lit surfaces are MDL."""
    return bool(knob("OBS_TEXTURE_STREAMING", 0))


def cloud_altitude_m():
    """Placement altitude of the cloud shell above the ellipsoid, shared by the scene build and the cloud-layer illumination."""
    return float(knob("OBS_CLOUD_LAYER_ALTITUDE_M", 10000.0))


def sky_irradiance(medium, radius_m, top_m, sun_table, multiple_scattering, altitude_m, sun_cosines, zenith_steps, azimuth_steps, path_steps):
    """Downward diffuse irradiance on a horizontal surface at an altitude per unit solar irradiance normal to the beam, integrated over the sky from each constituent's single scattering with its phase function and the multiple-scattering source, for Sun zenith cosines."""
    xp = medium.xp
    sun_lookup = bilinear_table(*sun_table, xp)
    ms_lookup = bilinear_table(*multiple_scattering, xp) if multiple_scattering is not None else None
    start = radius_m + altitude_m
    shell = radius_m + top_m
    theta = (xp.arange(zenith_steps) + 0.5) * (np.pi / 2) / zenith_steps
    # the sky is symmetric about the Sun's vertical plane, so half the azimuths are integrated and doubled
    phi = (xp.arange(azimuth_steps) + 0.5) * np.pi / azimuth_steps
    d = xp.stack((xp.sin(theta)[:, None] * xp.cos(phi)[None, :], xp.sin(theta)[:, None] * xp.sin(phi)[None, :], xp.broadcast_to(xp.cos(theta)[:, None], (zenith_steps, azimuth_steps))), axis=-1)
    b = start * d[..., 2]
    ds = (-b + xp.sqrt(xp.maximum(b * b - (start * start - shell * shell), 0.0))) / path_steps
    mu = xp.asarray(sun_cosines)
    sun = xp.stack((xp.sqrt(xp.maximum(1.0 - mu * mu, 0.0)), xp.zeros_like(mu), mu), axis=-1)
    phases = medium.phases(xp.einsum("zak,mk->mza", d, sun))
    radiance = xp.zeros((mu.shape[0], zenith_steps, azimuth_steps, 3))
    optical = xp.zeros((zenith_steps, azimuth_steps, 3))
    for step in range(path_steps):
        s = (step + 0.5) * ds
        point = xp.stack((d[..., 0] * s, d[..., 1] * s, start + d[..., 2] * s), axis=-1)
        r = xp.linalg.norm(point, axis=-1)
        parts = medium.components(r - radius_m)
        _, extinction = medium.coefficients(r - radius_m)
        weight = xp.exp(-(optical + 0.5 * extinction * ds[..., None])) * ds[..., None]
        sample_mu = xp.einsum("zak,mk->mza", point / r[..., None], sun)
        radii = xp.broadcast_to(r[None], sample_mu.shape)
        radiance += sum((part * weight)[None] * phase for part, phase in zip(parts, phases, strict=True)) * sun_lookup(radii, sample_mu)
        if ms_lookup is not None:
            radiance += (sum(parts) * weight)[None] * ms_lookup(radii, sample_mu)
        optical += extinction * ds[..., None]
    projected = (xp.cos(theta) * xp.sin(theta))[None, :, None, None] * ((np.pi / 2) / zenith_steps) * (np.pi / azimuth_steps) * 2.0
    return (radiance * projected).sum(axis=(1, 2))


def surface_gain(transmittance, diffuse, theta_sun, cosine_floor):
    """Factor g = T + D / cos(theta_sun) on a Lambertian lobe the renderer lights with the unattenuated Sun, so the lobe returns albedo / pi times the attenuated direct beam plus the diffuse sky."""
    cosine = np.maximum(np.cos(theta_sun), cosine_floor)
    return np.asarray(transmittance) + np.asarray(diffuse) / cosine[:, None]


def write_mbsdf(path, blocks):
    """Write an RGB isotropic measured BSDF with reflection and transmission blocks indexed [theta_in, theta_out, delta_phi], atomically."""
    import struct

    body = bytearray(MBSDF_MAGIC)
    for tag, data in (("REFLECTION", blocks["reflection"]), ("TRANSMISSION", blocks["transmission"])):
        data = np.ascontiguousarray(np.asarray(data, dtype="<f4"))
        if data.ndim != 4 or data.shape[0] != data.shape[1] or data.shape[3] != 3 or not np.all(np.isfinite(data)) or np.any(data < 0):
            raise ValueError(f"{tag} block must be finite, nonnegative and shaped theta x theta x phi x 3, got {data.shape}")
        body += f"MBSDF_DATA_{tag}=\n".encode() + struct.pack("<III", 1, data.shape[0], data.shape[2]) + data.tobytes()
    path = Path(path)
    temporary = path.with_name(path.name + ".partial")
    temporary.write_bytes(bytes(body))
    temporary.replace(path)


def read_mbsdf(path):
    """Decode the blocks of an RGB isotropic measured BSDF file."""
    import struct

    body = Path(path).read_bytes()
    if not body.startswith(MBSDF_MAGIC):
        raise ValueError(f"{path} is not an MBSDF V1 file")
    position, blocks = len(MBSDF_MAGIC), {}
    while position < len(body):
        end = body.index(b"=\n", position) + 2
        tag = body[position:end].decode().strip()
        kind, theta, phi = struct.unpack("<III", body[end : end + 12])
        count = theta * theta * phi * (3 if kind == 1 else 1)
        blocks[tag] = np.frombuffer(body[end + 12 : end + 12 + 4 * count], dtype="<f4").reshape(theta, theta, phi, -1)
        position = end + 12 + 4 * count
    return blocks


def directional_albedo(block, theta):
    """Hemispherical integral of f cos(theta_in) over incident directions, per outgoing angle, from an MBSDF block."""
    theta = np.asarray(theta)
    weights = np.cos(theta) * np.sin(theta)
    phi = np.linspace(0.0, np.pi, block.shape[2])
    # symmetric in delta phi: the integral over [0, 2 pi] is twice the one over [0, pi]
    over_phi = 2 * np.trapezoid(block, phi, axis=2)
    return np.trapezoid(over_phi * weights[:, None, None], theta, axis=0)


def pointer_files(root):
    """The current medium pointer and that medium's shell pointer when prepared; their manifests carry the MBSDF and generated modules a scene binds."""
    pointer_path = Path(root) / "outputs/atmosphere/latest.json"
    if not pointer_path.is_file():
        return []
    shell_pointer_path = Path(json.loads(pointer_path.read_text())["manifest"]).parent / "shell/latest.json"
    return [pointer_path, *([shell_pointer_path] if shell_pointer_path.is_file() else [])]


def shell_manifest(root):
    """The prepared scattering shell of the current atmosphere manifest, identity-checked."""
    pointer_path = Path(root) / "outputs/atmosphere/latest.json"
    if not pointer_path.is_file():
        raise FileNotFoundError(f"the atmosphere is not prepared; run python -m observatory.data prepare earth_atmosphere ({pointer_path})")
    pointer = json.loads(pointer_path.read_text())
    shell_pointer_path = Path(pointer["manifest"]).parent / "shell/latest.json"
    if not shell_pointer_path.is_file():
        raise FileNotFoundError(f"the atmosphere shell is not prepared; run python -m observatory.data prepare atmosphere_shell inside a GPU allocation ({shell_pointer_path})")
    shell_pointer = json.loads(shell_pointer_path.read_text())
    if sha256(shell_pointer["manifest"]) != shell_pointer["sha256"]:
        raise ValueError("atmosphere shell manifest changed since it was indexed")
    record = json.loads(Path(shell_pointer["manifest"]).read_text())
    artifacts = [record["mbsdf"], record["module"]]
    if record.get("surface", {}).get("enabled"):
        surface = record["surface"]
        artifacts += [surface["module"], surface["ocean_module"]]
    for artifact in artifacts:
        if sha256(artifact["path"]) != artifact["sha256"]:
            raise ValueError(f"atmosphere shell artifact changed: {artifact['path']}")
    if record["atmosphere_manifest"]["sha256"] != pointer["sha256"]:
        raise ValueError("atmosphere shell was computed from a different atmosphere manifest than the current one")
    return record


def bind_shell(stage, mesh, material_path, record, material="EarthAtmosphereShell"):
    """Bind the generated thin-walled scattering shell material and record its identity on the prim."""
    from pxr import Sdf, UsdGeom, UsdShade

    if material not in record["module"]["materials"]:
        raise ValueError(f"shell module exports {record['module']['materials']}, not {material}")
    look = UsdShade.Material.Define(stage, material_path)
    shader = UsdShade.Shader.Define(stage, material_path + "/Shell")
    shader.CreateImplementationSourceAttr(UsdShade.Tokens.sourceAsset)
    shader.SetSourceAsset(Sdf.AssetPath(record["module"]["path"]), "mdl")
    shader.SetSourceAssetSubIdentifier(material, "mdl")
    look.CreateSurfaceOutput("mdl").ConnectToSource(shader.ConnectableAPI(), "out")
    UsdShade.MaterialBindingAPI.Apply(mesh.GetPrim()).Bind(look)
    # the shell scatters sunlight and filters the view; it must never shadow the planet it encloses
    UsdGeom.PrimvarsAPI(mesh.GetPrim()).CreatePrimvar("doNotCastShadows", Sdf.ValueTypeNames.Bool).Set(True)
    summary = {"material": material, "shell": record["identity_key"], "module": record["module"], "mbsdf": record["mbsdf"], "shell_altitude_m": record["identity"]["parameters"]["shell_altitude_m"]}
    mesh.GetPrim().CreateAttribute("observatory:layer", Sdf.ValueTypeNames.String).Set("atmosphere")
    mesh.GetPrim().CreateAttribute("observatory:atmosphere", Sdf.ValueTypeNames.String).Set(json.dumps(summary, sort_keys=True))
    return look, summary


def surface_lighting(record):
    """The shell record's surface illumination, refusing a shell prepared without it."""
    surface = record.get("surface", {})
    if not surface.get("enabled"):
        raise ValueError(f"atmosphere shell {record['identity_key'][:16]} carries no surface illumination; run python -m observatory.data prepare atmosphere_shell inside a GPU allocation with OBS_ATMOSPHERE_SURFACE_ILLUMINATION=1")
    return surface


VERTICAL_PRIMVAR = "atmosphere_up"


def author_vertical(mesh, vertical):
    """Author the local vertical, in the mesh's object coordinates, as the vertex primvar the atmosphere-lit land material reads."""
    from pxr import Sdf, UsdGeom

    vertical = np.asarray(vertical, dtype=float)
    vertical = vertical / np.linalg.norm(vertical, axis=-1, keepdims=True)
    UsdGeom.PrimvarsAPI(mesh).CreatePrimvar(VERTICAL_PRIMVAR, Sdf.ValueTypeNames.Float3Array, UsdGeom.Tokens.vertex).Set(vertical.astype(np.float32))


def sun_direction_world(stage, body="/World/Bodies/Earth", sun="/World/Bodies/Sun"):
    """Unit vector from the body's centre to the Sun's in stage world coordinates, unchanged when the runtime translates the stage origin."""
    from pxr import UsdGeom

    cache = UsdGeom.XformCache()
    points = [np.array(cache.GetLocalToWorldTransform(stage.GetPrimAtPath(path)).ExtractTranslation(), dtype=float) for path in (body, sun)]
    direction = points[1] - points[0]
    return direction / np.linalg.norm(direction)


def light_shader(prim, shader, record, material, module, sun_direction):
    """Set the world-space Sun direction a generated surface material needs and mark the lit prim with its shader and shell identity."""
    from pxr import Gf, Sdf

    shader.CreateInput("sun_direction", Sdf.ValueTypeNames.Float3).Set(Gf.Vec3f(*[float(v) for v in sun_direction]))
    summary = {"material": material, "shell": record["identity_key"], "module": module["sha256"], "shader": str(shader.GetPath())}
    prim.CreateAttribute("observatory:atmosphereLighting", Sdf.ValueTypeNames.String).Set(json.dumps(summary, sort_keys=True))
    return summary


def bind_surface(stage, prim, material_path, record, material, sun_direction, textures=(), values=()):
    """Bind a generated atmosphere-lit surface material: textures are (input, path, colour space), values are (input, Sdf type, value); the Sun direction is in world coordinates, and land prims must carry the atmosphere_up vertex primvar."""
    from pxr import Sdf, UsdGeom, UsdShade

    module = surface_lighting(record)["module"]
    if material not in module["materials"]:
        raise ValueError(f"surface module exports {module['materials']}, not {material}")
    if material == "EarthLand" and not UsdGeom.PrimvarsAPI(prim).GetPrimvar(VERTICAL_PRIMVAR).HasValue():
        raise ValueError(f"{prim.GetPath()} lacks the {VERTICAL_PRIMVAR} primvar the land material reads its local vertical from")
    look = UsdShade.Material.Define(stage, material_path)
    shader = UsdShade.Shader.Define(stage, material_path + "/Surface")
    shader.CreateImplementationSourceAttr(UsdShade.Tokens.sourceAsset)
    shader.SetSourceAsset(Sdf.AssetPath(module["path"]), "mdl")
    shader.SetSourceAssetSubIdentifier(material, "mdl")
    for name, path, colour_space in textures:
        attribute = shader.CreateInput(name, Sdf.ValueTypeNames.Asset)
        attribute.Set(Sdf.AssetPath(str(path)))
        attribute.GetAttr().SetColorSpace(colour_space)
    for name, kind, value in values:
        shader.CreateInput(name, kind).Set(value)
    look.CreateSurfaceOutput("mdl").ConnectToSource(shader.ConnectableAPI(), "out")
    UsdShade.MaterialBindingAPI.Apply(prim).Bind(look)
    light_shader(prim, shader, record, material, module, sun_direction)
    return look


def update_sun_direction(stage, shader_paths, sun_direction):
    """Write a new world-space Sun direction to the atmosphere-lit shaders that still exist, returning how many were updated."""
    from pxr import Gf, UsdShade

    value = Gf.Vec3f(*[float(v) for v in sun_direction])
    updated = 0
    for path in shader_paths:
        prim = stage.GetPrimAtPath(path)
        if prim:
            UsdShade.Shader(prim).GetInput("sun_direction").Set(value)
            updated += 1
    return updated


def extinction_bound(parameters):
    """Largest extinction coefficient the medium reaches, the density bound the renderer tracks against."""
    total = sum(np.asarray(parameters[name], dtype=float) for name in COLOUR_INPUTS)
    return float(parameters["coefficient_scale"] * np.max(total))


def bind(stage, mesh, material_path, parameters, radii_m, units, path="volume", cast_shadows=True):
    """Bind the atmosphere material to a closed shell mesh and record every input on the prim."""
    from pxr import Gf, Sdf, UsdGeom, UsdShade

    mdl = mdl_path(path)
    if not mdl.is_file():
        raise FileNotFoundError(mdl)
    missing = [name for name in (*COLOUR_INPUTS, *FLOAT_INPUTS) if name not in parameters and name != "meters_per_unit"]
    if missing:
        raise ValueError(f"atmosphere parameters lack {missing}")
    material = UsdShade.Material.Define(stage, material_path)
    shader = UsdShade.Shader.Define(stage, material_path + "/Medium")
    shader.CreateImplementationSourceAttr(UsdShade.Tokens.sourceAsset)
    shader.SetSourceAsset(Sdf.AssetPath(str(mdl)), "mdl")
    shader.SetSourceAssetSubIdentifier(PATHS[path][1], "mdl")
    values = {**parameters, "meters_per_unit": float(units)}
    for name in COLOUR_INPUTS:
        shader.CreateInput(name, Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(*[float(v) for v in values[name]]))
    for name in FLOAT_INPUTS:
        shader.CreateInput(name, Sdf.ValueTypeNames.Float).Set(float(values[name]))
    shader.CreateInput("radii_m", Sdf.ValueTypeNames.Float3).Set(Gf.Vec3f(*[float(v) for v in radii_m]))
    if path == "volume":
        values["volume_density_scale"] = extinction_bound(values)
        shader.CreateInput("volume_density_scale", Sdf.ValueTypeNames.Float).Set(values["volume_density_scale"])
    profile = values.get("profile")
    shader.CreateInput("use_profile", Sdf.ValueTypeNames.Bool).Set(profile is not None)
    if profile is not None:
        attribute = shader.CreateInput("profile", Sdf.ValueTypeNames.Asset)
        attribute.Set(Sdf.AssetPath(str(profile)))
        attribute.GetAttr().SetColorSpace("raw")
        shader.CreateInput("log_range", Sdf.ValueTypeNames.Float).Set(float(values["log_range"]))
    material.CreateSurfaceOutput("mdl").ConnectToSource(shader.ConnectableAPI(), "out")
    material.CreateVolumeOutput("mdl").ConnectToSource(shader.ConnectableAPI(), "out")
    UsdShade.MaterialBindingAPI.Apply(mesh.GetPrim()).Bind(material)
    primvars = UsdGeom.PrimvarsAPI(mesh.GetPrim())
    if path == "volume":
        primvars.CreatePrimvar("isVolume", Sdf.ValueTypeNames.Bool).Set(True)
    primvars.CreatePrimvar("doNotCastShadows", Sdf.ValueTypeNames.Bool).Set(not cast_shadows)
    record = {
        "material": PATHS[path][1],
        "render_path": path,
        "mdl_path": str(mdl),
        "mdl_sha256": sha256(mdl),
        "parameters": {key: (value if not isinstance(value, Path) else str(value)) for key, value in values.items()},
        "radii_m": [float(v) for v in radii_m],
        "profile_sha256": sha256(profile) if profile is not None else None,
        "cast_shadows": bool(cast_shadows),
    }
    mesh.GetPrim().CreateAttribute("observatory:layer", Sdf.ValueTypeNames.String).Set("atmosphere")
    mesh.GetPrim().CreateAttribute("observatory:atmosphere", Sdf.ValueTypeNames.String).Set(json.dumps(record, sort_keys=True))
    return material, record
