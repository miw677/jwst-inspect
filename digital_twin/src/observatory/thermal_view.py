"""The LWIR feeds of the Sensor Wall: what each inspector v3 thermal camera sees of the target in view, traced live on the GPU from the target's published surface thermal state through that camera's own model, and uploaded to an omni.ui texture without a host copy."""

from __future__ import annotations

import copy
import json
import time
from pathlib import Path

import numpy as np

from .common import atomic_json, knob, sha256, utc


def pointer(root) -> dict:
    """The prepared LWIR thermal product of an attempt, refused unless every state still matches its record."""
    path = Path(root) / "outputs/lwir_thermal/latest.json"
    if not path.is_file():
        raise FileNotFoundError(f"{path} is absent; run python -m observatory.data prepare lwir_thermal --attempt {root}")
    record = json.loads(path.read_text())
    manifest = Path(record["manifest"])
    if sha256(manifest) != record["manifest_sha256"]:
        raise ValueError(f"{manifest} differs from the pointer's digest")
    return {**record, **json.loads(manifest.read_text())}


class ThermalView:
    """One live camera chain per target and mounted thermal sensor, created on first use and reused; each sensor renders into its own texture, one sensor per app frame in turn."""

    def __init__(self, runtime):
        from dtlib import lwir_view as lv

        self.runtime = runtime
        self.product = pointer(runtime.root)
        self.configs = lv.configs(Path(self.product["sheet"]))
        self.views = {}
        self.providers = {}
        self.camera_path = None
        self.enabled = False
        self.last = {}
        self.due = {}
        self.refit_due = {}
        self.turn = 0
        self.frames = 0
        self.frame_times = []
        self.prefix = "observatory_lwir_sensor_" + str(getattr(runtime, "session", "local"))

    def sensor_paths(self):
        """The thermal sensors the composition receipt mounted."""
        receipt = getattr(getattr(self.runtime, "encounter", None), "receipt", None) or {}
        return tuple(receipt.get("thermal_sensors", ()))

    def provider(self, camera_path):
        """The texture one thermal sensor renders into, created on first use."""
        import omni.ui as ui

        if camera_path not in self.providers:
            self.providers[camera_path] = ui.DynamicTextureProvider(self.prefix + "_" + camera_path.rsplit("/", 1)[-1])
        return self.providers[camera_path]

    def optics(self, prim):
        """The sheet camera whose focal length the mounted sensor carries, refused when none matches."""
        focal = float(prim.GetAttribute("observatory:focalLengthM").Get())
        for name, cfg in self.configs.items():
            if np.isclose(cfg.focal_length_m, focal, rtol=1e-6):
                return name, cfg
        raise ValueError(f"{prim.GetPath()} carries focal length {focal} m, which no LWIR camera of {self.product['sheet']} has")

    def target(self):
        """The encounter target with a published thermal state, or None."""
        encounter = getattr(self.runtime, "encounter", None)
        name = getattr(encounter, "target", None)
        return name if name in self.product["targets"] else None

    def view(self, target, camera_path, cfg):
        """The live camera chain of one target and sensor, built from the state files on first use; each sensor keeps its own bolometer lag and noise."""
        from dtlib import lwir_view as lv
        from dtlib import surface_thermal as st

        key = (target, camera_path)
        if key not in self.views:
            started = time.perf_counter()
            loaded = st.load_state(Path(self.product["targets"][target]["directory"]))
            self.views[key] = lv.LwirView(loaded["state"], cfg)
            # the per-face body label and its names, so a range return can tell a mirror from the rest of the target
            self.views[key].face_body = np.asarray(loaded["state"]["body"], dtype=np.int64)
            self.views[key].bodies = list(loaded["record"]["bodies"])
            self.views[key].meters_per_unit = float(loaded["record"]["meters_per_unit"])
            self.runtime.activity.emit("lwir.view_built", target=target, camera=camera_path, triangles=self.views[key].triangles, seconds=time.perf_counter() - started)
        return self.views[key]

    def pose(self, sensor_path, target):
        """Camera position, look direction, up and range in the target's release frame, from the live stage transforms."""
        from pxr import Gf, Usd, UsdGeom

        stage = self.runtime.stage
        sensor = stage.GetPrimAtPath(sensor_path)
        frame = stage.GetPrimAtPath(f"/World/Bodies/{target}/MetersToStage/GeometryAlignment")
        if not sensor or not frame:
            raise ValueError(f"sensor {sensor_path} or target frame of {target} is absent")
        to_target = UsdGeom.Xformable(sensor).ComputeLocalToWorldTransform(Usd.TimeCode.Default()) * UsdGeom.Xformable(frame).ComputeLocalToWorldTransform(Usd.TimeCode.Default()).GetInverse()
        origin = to_target.Transform(Gf.Vec3d(0, 0, 0))
        ahead = to_target.Transform(Gf.Vec3d(0, 0, -1)) - origin
        up = to_target.Transform(Gf.Vec3d(0, 1, 0)) - origin
        position = np.array(origin, dtype=float)
        forward = np.array(ahead, dtype=float)
        return sensor, position, forward / np.linalg.norm(forward), np.array(up, dtype=float) / np.linalg.norm(up), float(np.linalg.norm(position))

    def surface_light(self, camera_path, target, toward_sun_body):
        """Whether the surface a sensor's boresight meets is sunlit: the first hit of the target's thermal-state mesh along the boresight, then a shadow ray toward the Sun; a face turned from the Sun is unlit.

        toward_sun_body is the direction to the Sun in the target body frame (the encounter's MetersToStage frame); the mesh
        is in the release frame under GeometryAlignment, so the direction is carried through the registered alignment.
        """
        from dtlib.lwir_view import first_hit

        lwir = next(iter(self.sensor_paths()), None)
        if lwir is None:
            raise ValueError("the vehicle mounts no thermal sensor, so no target surface mesh is loaded")
        _, position, forward, _, _ = self.pose(camera_path, target)
        _, cfg = self.optics(self.runtime.stage.GetPrimAtPath(lwir))
        view = self.view(target, lwir, cfg)
        reach = float(knob("OBS_LAMP_AUTO_RANGE_M", 1000.0)) / view.meters_per_unit
        distance, face = first_hit(view, position, forward, reach)
        if face < 0:
            return {"hit": False, "camera_path": camera_path}
        if not hasattr(view, "normals_host"):
            view.normals_host = view.tri_n.numpy()
        alignment = np.asarray(self.runtime.telescope_geometry(target)["alignment_matrix"], dtype=float)
        sun = np.asarray(toward_sun_body, dtype=float) @ np.linalg.inv(alignment[:3, :3])
        sun /= np.linalg.norm(sun)
        normal = np.asarray(view.normals_host[face], dtype=float)
        if float(normal @ forward) > 0:
            normal = -normal
        point = position + forward * distance
        facing = float(normal @ sun) > 0.0
        occluded = False
        if facing:
            _, blocker = first_hit(view, point + normal * float(knob("OBS_LAMP_AUTO_SHADOW_OFFSET_M", 0.02)) / view.meters_per_unit, sun, reach)
            occluded = blocker >= 0
        parent = np.append(point, 1.0) @ alignment
        return {"hit": True, "camera_path": camera_path, "lit": facing and not occluded, "facing_sun": facing, "occluded": occluded, "distance_m": distance * view.meters_per_unit,
                "point_body_m": (parent[:3] * view.meters_per_unit).tolist(), "surface": view.bodies[int(view.face_body[face])] if view.bodies else None}

    def select(self, camera_path):
        """Make one thermal sensor the Sensor Wall's large feed and start the thermal feeds."""
        if camera_path not in self.sensor_paths():
            raise ValueError(f"{camera_path} is not a mounted thermal sensor: {self.sensor_paths()}")
        self.camera_path = camera_path
        self.enabled = True
        self.due[camera_path] = 0.0
        self.update(force=camera_path)
        wall = getattr(self.runtime, "sensor_wall", None)
        if wall is not None:
            wall.select(camera_path.rsplit("/", 1)[-1], track=False)
        return self.state()

    def render(self, camera_path):
        """Trace, sense and upload one frame of one sensor."""
        import omni.ui as ui

        sensor_name = camera_path.rsplit("/", 1)[-1]
        target = self.target()
        if target is None:
            self.last[camera_path] = {"camera": sensor_name, "target": None, "reason": f"no target with a published thermal state is in the encounter; states exist for {', '.join(self.product['targets'])}"}
            return None
        sensor, position, forward, up, distance = self.pose(camera_path, target)
        optics, cfg = self.optics(sensor)
        view = self.view(target, camera_path, cfg)
        # the live image takes its colours from the radiance; a snapshot inverts the apparent temperature it saves
        frame = view.frame(position, forward, up, distance, noise=True, apparent=False)
        # the colour range follows the surface in view, refitted at a slow cadence so the false colour does not pump frame to frame
        now = time.perf_counter()
        if now >= self.refit_due.get(camera_path, 0.0):
            self.refit_due[camera_path] = now + float(knob("OBS_LWIR_RANGE_REFIT_S", 2.0))
            view.fit_display(frame["first_face"].numpy())
        self.provider(camera_path).set_bytes_data_from_gpu(frame["rgba"].ptr, [cfg.width, cfg.height], format=ui.TextureFormat.RGBA32_SFLOAT, strict=True)
        self.frames += 1
        self.frame_times.append(frame["elapsed_s"])
        self.frame_times = self.frame_times[-int(knob("OBS_LWIR_FRAME_WINDOW", 120)):]
        lo, hi = view.display_k
        self.last[camera_path] = {"camera": sensor_name, "camera_path": camera_path, "optics": optics, "lens": cfg.lens, "focal_length_mm": cfg.focal_length_m * 1e3, "f_number": cfg.f_number,
                                  "array": [cfg.width, cfg.height], "netd_f1_k": cfg.netd_f1_k, "target": target, "range_m": distance, "frame": frame["frame"], "frame_s": frame["elapsed_s"],
                                  "frame_median_s": float(np.median(self.frame_times)), "display_k": [lo, hi], "utc": self.runtime.snapshot["clock"]["utc"], "updated": time.perf_counter()}
        return self.last[camera_path]

    def update(self, force=None):
        """Render the next due thermal sensor, one per app frame, each at most at OBS_LWIR_UPDATE_HZ; force renders the named sensor now."""
        paths = self.sensor_paths()
        if not self.enabled or not paths:
            return None
        if force:
            return self.render(force)
        now = time.perf_counter()
        period = 1.0 / knob("OBS_LWIR_UPDATE_HZ", 30.0)
        for step in range(len(paths)):
            path = paths[(self.turn + step) % len(paths)]
            if now >= self.due.get(path, 0.0):
                self.turn = (self.turn + step + 1) % len(paths)
                self.due[path] = now + period
                return self.render(path)
        return None

    def snapshot(self, camera_path=None):
        """Write the current frame's apparent temperature, false-colour image and sidecar."""
        from PIL import Image

        if camera_path is not None and camera_path != self.camera_path:
            self.select(camera_path)
        if self.camera_path is None:
            raise ValueError("select a thermal sensor before a snapshot")
        target = self.target()
        if target is None:
            raise ValueError("no target with a published thermal state is in the encounter")
        sensor, position, forward, up, distance = self.pose(self.camera_path, target)
        optics, cfg = self.optics(sensor)
        view = self.view(target, self.camera_path, cfg)
        frame = view.frame(position, forward, up, distance, noise=True)
        host = view.host(frame)
        # the saved false colour spans the surface this frame sees; apparent_k stays the physical inversion either way
        if view.fit_display(host["first_face"]) is not None:
            frame = view.frame(position, forward, up, distance, noise=True)
            host = view.host(frame)
        stamp = utc().replace(":", "").replace("-", "")[:15]
        out = Path(self.runtime.root) / "outputs/lwir_snapshots" / f"{stamp}_{target}_{self.camera_path.rsplit('/', 1)[-1]}"
        out.mkdir(parents=True, exist_ok=True)
        np.save(out / "apparent_k.npy", host["apparent_k"].astype(np.float32))
        np.save(out / "unknown_fraction.npy", host["unknown_fraction"].astype(np.float32))
        Image.fromarray((np.clip(host["rgba"][..., :3], 0, 1) * 255).astype(np.uint8)).save(out / "lwir.png")
        hit = host["first_face"] >= 0
        sidecar = {"schema": "observatory-lwir-snapshot-v1", "camera_path": self.camera_path, "optics": optics, "lens": cfg.lens, "focal_length_m": cfg.focal_length_m, "f_number": cfg.f_number,
                   "array": [cfg.width, cfg.height], "pixel_pitch_m": cfg.pixel_pitch_m, "band_m": list(cfg.band_m), "netd_f1_k": cfg.netd_f1_k, "target": target, "range_m": distance,
                   "position_target_m": position.tolist(), "forward_target": forward.tolist(), "up_target": up.tolist(), "utc": self.runtime.snapshot["clock"]["utc"],
                   "tdb_et": self.runtime.snapshot["clock"].get("et"), "state": self.product["targets"][target], "state_source": self.product["source"], "frame": frame["frame"], "frame_s": frame["elapsed_s"],
                   "hit_pixels": host["hit_pixels"], "unknown_pixels": host["unknown_pixels"], "unknown_fraction_mean_over_hit": float(host["unknown_fraction"][hit].mean()) if hit.any() else None,
                   "apparent_k_range_over_hit": [float(host["apparent_k"][hit].min()), float(host["apparent_k"][hit].max())] if hit.any() else None, "display_k": list(view.display_k),
                   "display_percentiles": list(view.knobs["display_percentiles"]), "state_span_k": list(view.state_span_k),
                   "track_status": copy.deepcopy(((getattr(getattr(self.runtime, "encounter", None), "packet", None) or {}).get("tracking") or {}).get("status")),
                   "files": {name: {"sha256": sha256(out / name), "bytes": (out / name).stat().st_size} for name in ("apparent_k.npy", "unknown_fraction.npy", "lwir.png")}}
        atomic_json(out / "sidecar.json", sidecar)
        self.runtime.activity.emit("lwir.snapshot", path=str(out), target=target, camera=self.camera_path)
        return {"directory": str(out), **{k: sidecar[k] for k in ("camera_path", "target", "range_m", "hit_pixels", "unknown_pixels", "apparent_k_range_over_hit", "frame_s")}}

    def state(self):
        """The feeds' selection, target and last frame of each sensor."""
        return {"visible": bool(self.enabled), "docked_in": "Sensor Wall", "camera_path": self.camera_path, "sensors": list(self.sensor_paths()), "targets": list(self.product["targets"]),
                "frames": self.frames, "frame_median_s": float(np.median(self.frame_times)) if self.frame_times else None, "last": self.last.get(self.camera_path), "per_sensor": dict(self.last),
                "source": self.product["source"]}

    def close(self):
        """Stop the feeds and drop the device buffers."""
        self.enabled = False
        self.views.clear()
