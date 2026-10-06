"""Read Solar v3 ephemeris and force inputs; PhysX alone integrates the Inspector.

The local frame translates with the published JWST trajectory and has fixed ECLIPJ2000 orientation.
Target acceleration is the symmetric derivative of published target velocity (1 s interval). This retains
reference stationkeeping instead of inventing a circular orbit. No Group 1 controller/integrator is started.
"""
from __future__ import annotations

import hashlib
import importlib
import json
import os
from pathlib import Path
import sys

import numpy as np

from autonomous.environment.orbital_dynamics import differential_gravity, solar_radiation_wrench
from interface.runtime_assets import runtime_asset_path, runtime_asset_record, verify_runtime_assets

# Retain original source identities in existing BC contracts after relocating identical scientific inputs.
SOLAR_SOURCE = Path("/data/shared/assets/digital_twin/solar_system_observatory/versions/v3")


class SolarDynamics:
    """Sample published environmental forces while retaining Group 3 vehicle and actuator properties."""

    def __init__(self, scene, mission, body_bounds_m, *, asset=None):
        self._pinned = asset is None
        if self._pinned:
            # Our lock covers sources, parameters, kernels and arrays before any external module executes.
            verify_runtime_assets("solar")
            asset = runtime_asset_path("solar")
        root = Path(asset)
        package = root / "package"
        self.source_root = package / "src"
        if self._pinned:
            _verify_pinned_overrides(root)
        self.source_hashes = {}
        manifest = json.loads((root / "handoff/manifest.json").read_text())["files"]
        # Pin every imported observatory module and input/config file before loading scientific code.
        for path in sorted((package / "src/observatory").glob("*.py")):
            self._verify(path, root, manifest)
        for name in ("observatory.json", "encounter_jwst.json"):
            self._verify(package / "config/observatory" / name, root, manifest)
        # The retained Kit package carries SpiceyPy. Reuse it without installing anything,
        # and append its directory so it cannot replace Isaac's existing NumPy/SciPy packages.
        dependency_root = root / "attempt/runtime_deps"
        if importlib.util.find_spec("spiceypy") is None:
            if not (dependency_root / "spiceypy/__init__.py").is_file():
                raise RuntimeError("Solar dynamics needs spiceypy==8.2.0 or the frozen Solar runtime_deps")
            for path in (dependency_root / "spiceypy").rglob("*"):
                if path.is_file() and "__pycache__" not in path.parts:
                    self._verify(path, root, manifest)
            sys.path.append(str(dependency_root))
            try:
                importlib.import_module("spiceypy")
            finally:
                sys.path.remove(str(dependency_root))
        sys.path.insert(0, str(self.source_root))
        try:
            if self._pinned:
                _verify_observatory_modules(self.source_root)
            ephemeris = importlib.import_module("observatory.ephemeris")
            harmonics = importlib.import_module("observatory.harmonics")
            dynamics = importlib.import_module("observatory.dynamics")
            if any(not Path(module.__file__).resolve().is_relative_to(self.source_root.resolve())
                   for module in (ephemeris, harmonics, dynamics)):
                raise ValueError("Another observatory package is loaded; use the pinned Solar v3 environment")
            self.shadow_fraction = dynamics.shadow_fraction
            configuration = json.loads((package / "config/observatory/observatory.json").read_text())
            if self._pinned:
                common = importlib.import_module("observatory.common")
                layout = importlib.import_module("observatory.layout")
                _verify_observatory_modules(self.source_root)
                if (Path(layout.package_root()).resolve() != package.resolve()
                        or Path(layout.config_dir()).resolve() != (package / "config/observatory").resolve()
                        or Path(common.kernel_directory(root / "attempt", configuration)).resolve()
                        != (root / "attempt/inputs/kernels").resolve()):
                    raise ValueError("Solar paths must resolve inside the frozen runtime snapshot")
            self.reference = ephemeris.Reference(root / "attempt", configuration)
            self.harmonics = harmonics.EarthHarmonics(root / "attempt", degree=30)
        finally:
            sys.path.remove(str(self.source_root))
        for path in (*self.reference.kernel_paths,
                     *(root / "attempt/inputs/predecessor").glob("*"),
                     *(root / "attempt/inputs/horizons").glob("*"),
                     *(root / "attempt/inputs/gravity").glob("*")):
            if path.is_file():
                if self._pinned or path.is_relative_to(root):
                    self._verify(path, root, manifest)
                else:
                    self.source_hashes[str(path)] = _sha256(path)
        self.constants = configuration["physical_constants"]
        parameters = json.loads((package / "config/observatory/encounter_jwst.json").read_text())["parameters"]
        self.reflectivity = float(parameters["srp_reflectivity"])
        self.epoch_et = scene.epoch_et
        self.rotation = np.asarray(scene._rotation, dtype=float)
        self.mass_kg = mission.mass_kg
        self.center_of_mass = np.asarray(mission.center_of_mass_body_m, dtype=float)
        bounds = np.asarray(body_bounds_m, dtype=float)
        dimensions = bounds[1] - bounds[0]
        if bounds.shape != (2, 3) or not np.isfinite(bounds).all() or np.any(dimensions <= 0):
            raise ValueError("Solar radiation pressure requires Inspector body bounds")
        self.pressure_center = bounds.mean(axis=0)
        self.projected_areas = dimensions[[1, 0, 0]] * dimensions[[2, 2, 1]]
        self.bounds = bounds.tolist()
        self._sample_time = None
        self._environment = None

    def _verify(self, path, root, manifest):
        """Verify consumed files and retain their original scientific identity for flight/model contracts."""
        if self._pinned:
            record = runtime_asset_record(path)
            source = Path(record["source"])
            identity = (source.relative_to(SOLAR_SOURCE).as_posix() if source.is_relative_to(SOLAR_SOURCE)
                        else record["source"])
            self.source_hashes[identity] = record["source_sha256"]
            return
        relative = path.relative_to(root).as_posix()
        digest = _sha256(path)
        if manifest.get(relative, {}).get("sha256") != digest:
            raise ValueError(f"Solar publication checksum mismatch: {relative}")
        self.source_hashes[relative] = digest

    def sample(self, simulation_seconds):
        """Sample exact published states once per control interval; reject unavailable target epochs."""
        et = self.epoch_et + float(simulation_seconds)
        if not np.isfinite(et) or simulation_seconds < 0:
            raise ValueError("Invalid Solar epoch")
        if et == self._sample_time:
            return self._environment
        states, active = self.reference.states(et)
        target_index = self.reference.indices["JWST"]
        left, active_left = self.reference.states(et - .5)
        right, active_right = self.reference.states(et + .5)
        if not all(mask[target_index] for mask in (active, active_left, active_right)):
            raise ValueError("Solar dynamics time is outside published JWST ephemeris")
        target = states[target_index, :3]
        target_acceleration = right[target_index, 3:] - left[target_index, 3:]
        centers = self.reference.gravity_centers(et, states)
        selected = (self.reference.mu > 0) & active
        offsets = centers[selected] - target
        gm = self.reference.mu[selected]
        target_gravity = np.sum(offsets * (gm / np.linalg.norm(offsets, axis=1)**3)[:, None], axis=0)
        self._environment = (et, states, offsets, gm, target_gravity - target_acceleration,
                             self.reference.body_orientation("Earth", et))
        self._sample_time = et
        return self._environment

    def wrench(self, relative_origin_m, body_to_local, simulation_seconds):
        """Return external local-axis COM force/torque; never clamp orbital forces to thruster limits."""
        _, states, offsets, gm, residual, earth_rotation = self.sample(simulation_seconds)
        rotation = self.rotation @ np.asarray(body_to_local, dtype=float)
        relative = self.rotation @ np.asarray(relative_origin_m) + rotation @ self.center_of_mass
        target = states[self.reference.indices["JWST"], :3]
        position = target + relative
        sun_index = self.reference.indices["Sun"]
        sun = states[sun_index, :3]
        illumination = 1.0
        for name in ("Earth", "Moon"):
            index = self.reference.indices[name]
            illumination = min(illumination, self.shadow_fraction(position, sun, states[index, :3],
                               self.reference.radii[sun_index, 0], max(self.reference.radii[index])))
        srp_force, srp_torque = solar_radiation_wrench(
            position - sun, rotation, center_of_mass_body_m=self.center_of_mass,
            pressure_center_body_m=self.pressure_center, projected_areas_m2=self.projected_areas,
            illumination=illumination, reflectivity=self.reflectivity,
            solar_irradiance_w_m2=self.constants["solar_irradiance_w_m2"],
            speed_of_light_m_s=self.constants["speed_of_light_m_s"], astronomical_unit_m=self.constants["au_m"],
        )
        earth = states[self.reference.indices["Earth"], :3]
        nonspherical = earth_rotation @ self.harmonics.acceleration(earth_rotation.T @ (position - earth))
        acceleration = differential_gravity(relative, offsets, gm) + residual + nonspherical
        force = self.rotation.T @ (acceleration * self.mass_kg + srp_force)
        torque = self.rotation.T @ srp_torque
        if not np.isfinite(force).all() or not np.isfinite(torque).all():
            raise ValueError("Non-finite Solar external wrench")
        return force, torque

    def metadata(self):
        """Freeze the force model, coordinates, vehicle geometry and data identity for records and BC."""
        return {"model": "solar-v3-relative-physx-v1", "epoch_et_tdb_s": self.epoch_et,
                "frame": "JWST translating origin; fixed ECLIPJ2000-aligned local axes",
                "local_to_inertial_rotation": self.rotation.tolist(), "source_hashes": self.source_hashes,
                "gravity": "published planetary barycentre GMs; separate Earth/Moon; EGM96 degree 30",
                "target_acceleration": "published velocity central difference, 1 second interval",
                "inspector_srp": "projected rigid body box, published reflectivity, Earth/Moon eclipse",
                "srp_reflectivity": self.reflectivity, "body_bounds_m": self.bounds,
                "integration": "PhysX only; external wrench updated each physics substep",
                "environment_sampling": "published ephemeris sampled once per control interval",
                "mass_kg": self.mass_kg}


def _sha256(path):
    """Stream an explicitly selected scientific input without copying it into a run directory."""
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _verify_pinned_overrides(root):
    """Reject inherited upstream path overrides before importing any frozen observatory module."""
    expected = {
        "OBS_PACKAGE_ROOT": root / "package",
        "OBS_CONFIG_DIR": root / "package/config/observatory",
        "OBS_KERNEL_ROOT": root / "attempt/inputs/kernels",
    }
    for name in os.environ:
        if name.startswith("OBS_INPUT_ROOT_"):
            expected[name] = root / "attempt/inputs" / name.removeprefix("OBS_INPUT_ROOT_").lower()
    for name, directory in expected.items():
        value = os.environ.get(name)
        if not value or value == "attempt" and (name == "OBS_KERNEL_ROOT" or name.startswith("OBS_INPUT_ROOT_")):
            continue
        if Path(value).resolve() != directory.resolve():
            raise ValueError(f"{name} points outside the frozen Solar input; unset it or use {directory}")


def _verify_observatory_modules(source_root):
    """Prevent already imported helpers from bypassing the retained observatory sources."""
    for name, module in tuple(sys.modules.items()):
        if name == "observatory" or name.startswith("observatory."):
            origin = getattr(module, "__file__", None)
            if origin and not Path(origin).resolve().is_relative_to(source_root.resolve()):
                raise ValueError("Another observatory package is loaded; use the pinned Solar v3 environment")
