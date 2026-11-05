"""The Sensor Wall: every sensor type of inspector v3 live at once, docked inside the Director beside its buttons.

Seven sensor types, as the inspector specification's sensors block lists them: the RGB navigation pair and the RGB
telephoto pair render through their own render products (LdrColor read from the annotator's host buffer and uploaded to an
omni.ui texture); the wide and zoom LWIR cameras trace the target's published surface thermal state through their own
camera chains (thermal_view.py); range, inertial and attitude-estimate channels are read from the live encounter with
the specification's noise models. Clicking a feed makes it the large view and the sensor the tracker centres.
"""

from __future__ import annotations

import math
import time
from types import SimpleNamespace
from typing import Any

import numpy as np

from .common import knob

# the aspect of the RGB array the specification declares, 2464 by 2056
RGB_ASPECT = 2056.0 / 2464.0

# lamp colours of the lights strip, omni.ui 0xAABBGGRR: amber floodlights, cyan strobe heads, dark grey when off
LIGHT_FLOOD = 0xFF00B3FF
LIGHT_STROBE = 0xFFFFC440
LIGHT_OFF = 0xFF3A3A3A
LIGHT_TEXT_ON = 0xFF121212
LIGHT_TEXT_OFF = 0xFFA0A0A0


def white_sigma(density_per_sqrt_h: float, rate_hz: float) -> float:
    """White-noise standard deviation of one sample from a random-walk density given per square-root hour."""
    return density_per_sqrt_h / 60.0 * math.sqrt(rate_hz)


# the exposure triple the capture contract checks on a mounted camera, keyed to the engineering record's resolved names
EXPOSURE_FIELDS = (("exposure:fStop", "f_number"), ("exposure:iso", "iso"), ("exposure:time", "exposure_s"))


def declared_exposure(receipt: dict, camera_path: str) -> dict[str, float]:
    """A mounted camera's declared exposure from the encounter's engineering record, as the capture contract reads it."""
    import json
    from pathlib import Path

    from .veritas_asset import camera_engineering

    resolved = camera_engineering(json.loads(Path(receipt["engineering"]["path"]).read_text()), camera_path)["camera"]["resolved"]
    return {attribute: float(resolved[key]) for attribute, key in EXPOSURE_FIELDS}


def restore_exposure(prim, declared: dict[str, float], rtol: float) -> list[dict]:
    """Put back a mounted camera's declared exposure wherever it was rewritten and return what changed; values within rtol, such as the stored float rounding, are left alone."""
    changed = []
    for name, value in declared.items():
        attr = prim.GetAttribute(name)
        written = attr.Get()
        if written is None or not math.isclose(float(written), value, rel_tol=rtol, abs_tol=0.0):
            changed.append({"field": name, "written": None if written is None else float(written), "restored": value})
            attr.Set(value)
    stuck = [row["field"] for row in changed if not math.isclose(float(prim.GetAttribute(row["field"]).Get()), declared[row["field"]], rel_tol=rtol, abs_tol=0.0)]
    if stuck:
        raise RuntimeError(f"{prim.GetPath()} exposure does not read back after restore: {stuck}")
    return changed


class SensorWall:
    """The tiles, the large view, the range, inertial and attitude readouts, and the live telemetry and performance lines."""

    def __init__(self, runtime):
        self.runtime = runtime
        self.providers: dict[str, Any] = {}
        self.products: dict[str, dict[str, Any]] = {}
        self.selected = None
        self.frame_index = 0
        self.idle = True
        self.history_seen = (getattr(runtime, "history_resets", 0), getattr(runtime, "origin_jumps", 0))
        self.visible = bool(knob("OBS_WALL_VISIBLE", 1))
        self.rng = np.random.default_rng(int(knob("OBS_SEED", 50)))
        self.bias = None
        self.readout: dict[str, Any] = {}
        self.frame = None
        self.window = None
        self.built_feeds: tuple = ()
        self.primary = None
        self.labels: dict[str, Any] = {}
        self.spec = None
        self.timing: dict[str, float] = {}
        self.prefix = "observatory_wall_" + str(getattr(runtime, "session", "local"))

    # feeds

    def feeds(self) -> list[dict[str, str]]:
        """The mounted sensors with an image: the RGB cameras the composition receipt lists and its thermal sensors."""
        receipt = getattr(getattr(self.runtime, "encounter", None), "receipt", None) or {}
        thermal = tuple(receipt.get("thermal_sensors", ()))
        rgb = [path for path in receipt.get("cameras", ()) if path not in thermal]
        return [{"name": path.rsplit("/", 1)[-1], "path": path, "kind": "rgb"} for path in rgb] + [{"name": path.rsplit("/", 1)[-1], "path": path, "kind": "lwir"} for path in thermal]

    def provider(self, feed: dict[str, str]):
        import omni.ui as ui

        if feed["kind"] == "lwir":
            return self.runtime.thermal().provider(feed["path"])
        if feed["path"] not in self.providers:
            self.providers[feed["path"]] = ui.DynamicTextureProvider(self.prefix + "_" + feed["name"])
        return self.providers[feed["path"]]

    # layout

    def build(self):
        """The Sensor Wall window, docked by the layout above the Director: the large view, the tiles, and the readout, telemetry and performance lines; it shows a prompt until an encounter mounts sensors."""
        import omni.ui as ui

        feeds = self.feeds()
        self.built_feeds = tuple(feed["path"] for feed in feeds)
        spacing = knob("OBS_DIRECTOR_SPACING", 4)
        self.labels = {}
        if self.window is None:
            self.window = ui.Window("Sensor Wall", width=knob("OBS_WALL_WIDTH", 1000), height=knob("OBS_WALL_HEIGHT", 700))
            self.window.visible = self.visible
        else:
            self.window.frame.clear()
        if feeds and (self.selected is None or self.selected not in {feed["name"] for feed in feeds}):
            wanted = str(knob("OBS_WALL_PRIMARY", "PortTelephoto"))
            self.selected = wanted if wanted in {feed["name"] for feed in feeds} else feeds[0]["name"]
        with self.window.frame:
            self.frame = ui.ScrollingFrame(horizontal_scrollbar_policy=ui.ScrollBarPolicy.SCROLLBAR_ALWAYS_OFF)
        if not feeds:
            with self.frame:
                ui.Label("Sensor Wall: initialize an encounter to mount VERITAS H's sensors; every feed then streams here live.", word_wrap=True, alignment=ui.Alignment.CENTER)
            self.runtime.activity.emit("sensor_wall.built", feeds=[], selected=None, visible=self.visible)
            return
        with self.frame:
            with ui.VStack(spacing=spacing, width=ui.Fraction(1)):
                self.primary = ui.Frame(height=knob("OBS_WALL_PRIMARY_HEIGHT", 380), width=ui.Fraction(1))
                self.primary.set_build_fn(self.build_primary)
                self.primary_label = ui.Label("", height=0, word_wrap=True, width=ui.Fraction(1))
                self.lights_frame = ui.Frame(height=knob("OBS_WALL_LIGHT_HEIGHT", 34), width=ui.Fraction(1))
                self.lights_frame.set_build_fn(self.build_lights)
                self.lights_label = ui.Label("", height=0, word_wrap=True, width=ui.Fraction(1), style={"font_size": knob("OBS_WALL_LIGHT_FONT", 15)})
                columns = max(1, int(knob("OBS_WALL_COLUMNS", 7)))
                tile = knob("OBS_WALL_TILE_HEIGHT", 120)
                caption = knob("OBS_WALL_TILE_CAPTION_HEIGHT", 18)
                rows = (len(feeds) + columns - 1) // columns
                with ui.VGrid(column_count=columns, row_height=tile + caption + spacing, width=ui.Fraction(1), height=ui.Pixel(rows * (tile + caption + spacing))):
                    for feed in feeds:
                        with ui.VStack(spacing=0):
                            ui.ImageWithProvider(
                                self.provider(feed),
                                height=tile,
                                fill_policy=ui.IwpFillPolicy.IWP_PRESERVE_ASPECT_FIT,
                                tooltip=f"{feed['name']}: click for the large view; the tracker then centres the tracked point in this sensor",
                                mouse_pressed_fn=lambda x, y, button, modifier, name=feed["name"]: self.select(name),
                            )
                            self.labels[feed["name"]] = ui.Label(feed["name"], height=caption, alignment=ui.Alignment.CENTER)
                self.readout_label = ui.Label("", height=0, word_wrap=True, width=ui.Fraction(1))
                self.telemetry_label = ui.Label("", height=0, word_wrap=True, width=ui.Fraction(1))
                self.performance_label = ui.Label("", height=0, word_wrap=True, width=ui.Fraction(1))
        self.runtime.activity.emit("sensor_wall.built", feeds=[feed["name"] for feed in feeds], selected=self.selected, visible=bool(feeds) and self.visible)

    def strobe_heads(self) -> list[str]:
        actuators = getattr(getattr(self.runtime, "encounter", None), "actuators", None) or SimpleNamespace(composed=None)
        return sorted((actuators.composed or {}).get("strobes") or {})

    def build_lights(self):
        """One lamp per light: the four floodlights at the arm ends, then the strobe heads at the front corners, each lit in its own colour while on."""
        import omni.ui as ui

        from .veritas_actuators import LAMPS

        font = knob("OBS_WALL_LIGHT_FONT", 15)
        self.light_heads = self.strobe_heads()
        self.light_cells = {}
        with ui.HStack(spacing=knob("OBS_DIRECTOR_SPACING", 4)):
            ui.Label("Lights", width=ui.Pixel(knob("OBS_WALL_LIGHT_TITLE_WIDTH", 56)), style={"font_size": font})
            for name in [*LAMPS, *self.light_heads]:
                kind = "flood" if name in LAMPS else "strobe"
                with ui.ZStack():
                    rect = ui.Rectangle(style={"background_color": LIGHT_OFF, "border_radius": 4})
                    label = ui.Label(light_label(name), alignment=ui.Alignment.CENTER, style={"font_size": font, "color": LIGHT_TEXT_OFF})
                self.light_cells[name] = (rect, label, kind)

    def refresh_lights(self):
        """Each lamp lit or dark as its light is, and the line that says why; the strip is rebuilt once the composed vehicle shows strobe heads it does not."""
        actuators = getattr(getattr(self.runtime, "encounter", None), "actuators", None)
        if actuators is None or getattr(self, "lights_frame", None) is None:
            return
        if self.strobe_heads() != getattr(self, "light_heads", None):
            self.lights_frame.rebuild()
            return
        for name, (rect, label, kind) in self.light_cells.items():
            on = actuators.lamps[name]["on"] if kind == "flood" else bool(actuators.strobe_heads.get(name))
            rect.style = {"background_color": (LIGHT_FLOOD if kind == "flood" else LIGHT_STROBE) if on else LIGHT_OFF, "border_radius": 4}
            label.style = {"font_size": knob("OBS_WALL_LIGHT_FONT", 15), "color": LIGHT_TEXT_ON if on else LIGHT_TEXT_OFF}
        self.lights_label.text = lights_text(self.runtime)

    def build_primary(self):
        import omni.ui as ui

        feed = next((feed for feed in self.feeds() if feed["name"] == self.selected), None)
        if feed is None:
            ui.Label("Initialize an encounter to mount the sensors.", alignment=ui.Alignment.CENTER)
            return
        ui.ImageWithProvider(self.provider(feed), fill_policy=ui.IwpFillPolicy.IWP_PRESERVE_ASPECT_FIT)

    def select(self, name: str, track: bool = True):
        """Show one sensor large; with track, the tracker centres the tracked point in it from the next interval."""
        names = {feed["name"]: feed for feed in self.feeds()}
        if name not in names:
            raise ValueError(f"{name} is not a mounted sensor: {sorted(names)}")
        self.selected = name
        if self.primary is not None:
            self.primary.rebuild()
        if names[name]["kind"] == "lwir":
            thermal = self.runtime.thermal()
            thermal.camera_path = names[name]["path"]
        result = None
        if track and getattr(self.runtime, "tracker", None) is not None:
            try:
                result = self.runtime.tracker.request(sensor=name)
            except (RuntimeError, ValueError) as exc:
                self.runtime.activity.emit("sensor_wall.track_refused", sensor=name, message=f"{type(exc).__name__}: {exc}")
        self.runtime.activity.emit("sensor_wall.selected", sensor=name, tracked=result is not None)
        return {"selected": name, "tracking": result}

    def show(self, visible: bool = True):
        self.visible = bool(visible)
        if self.window is not None:
            self.window.visible = self.visible
        if not self.visible:
            self.park()
        return {"visible": self.visible}

    # live feeds

    def paused(self) -> bool:
        """A scientific capture or recording owns the renderer, or a reset, seek or encounter change holds the transport; the wall's render products are not read meanwhile, because a product read across a discontinuity hands back a stale device buffer (sessions 9193ca6d and 54768deb crashed in the readback during the Reset scene's fly-to)."""
        r = self.runtime
        lifecycle = getattr(getattr(r, "encounter", None), "lifecycle", None)
        return (
            bool(getattr(r, "capture_hold", None))
            or bool(getattr(getattr(r, "recording", None), "active", False))
            or bool(getattr(getattr(r, "recorder", None), "busy", False))
            or bool(getattr(getattr(r, "transport", None), "holds", None))
            or lifecycle in ("initializing", "stopping", "recovering")
        )

    def resettle(self, reason: str):
        """After a pause or a recomposed camera, every product renders its settle frames again before it is read."""
        for record in self.products.values():
            record["ready_frame"] = self.frame_index + self.settle_frames()
            record["prim"] = None
        if self.products:
            self.runtime.activity.emit("sensor_wall.resettled", reason=reason, products=len(self.products), ready_frame=self.frame_index + self.settle_frames())

    def ensure_products(self, feeds):
        import omni.replicator.core as rep

        width = int(knob("OBS_WALL_RGB_WIDTH", 616))
        size = (width, max(2, int(round(width * RGB_ASPECT))))
        for feed in feeds:
            if feed["path"] in self.products:
                continue
            started = time.perf_counter()
            product = rep.create.render_product(feed["path"], size, force_new=True, name=f"SensorWall_{feed['name']}")
            # the CUDA readback copies from the annotator's raw device pointer at read time, which dangled after scene discontinuities and crashed Kit three times
            # (jobs 27563, 27600, 27619); a CPU annotator is filled inside the graph's own execution and read from host memory the graph owns
            device = knob("OBS_WALL_RGB_READ_DEVICE", "cpu")
            annotator = rep.AnnotatorRegistry.get_annotator("LdrColor", device=device)
            annotator.attach(product)
            self.products[feed["path"]] = {"feed": feed, "product": product, "annotator": annotator, "device": device, "size": size, "ready_frame": self.frame_index + self.settle_frames(),
                                           "frames": 0, "last": None, "intervals": [], "created_s": time.perf_counter() - started, "prim": None, "declared": None}
            self.runtime.activity.emit("sensor_wall.render_product", sensor=feed["name"], path=str(product.path), size=list(size), device=device, seconds=time.perf_counter() - started)

    def current(self, record) -> bool:
        """The product's camera is the live mounted prim it was settled on; a removed or recomposed camera is settled again, and its declared exposure read again, before it is read."""
        from pxr import UsdGeom

        r = self.runtime
        prim = r.stage.GetPrimAtPath(record["feed"]["path"])
        # a hidden inspector's cameras are no live feed: a stopped encounter hides it while its receipt remains
        if not prim or UsdGeom.Imageable(prim).ComputeVisibility() == UsdGeom.Tokens.invisible:
            record["prim"] = None
            return False
        if record["prim"] is None or not record["prim"].IsValid():
            record["prim"] = prim
            record["declared"] = declared_exposure(r.encounter.receipt, record["feed"]["path"])
            record["ready_frame"] = max(record["ready_frame"], self.frame_index + self.settle_frames())
        return True

    def keep_exposure(self, record):
        """The renderer writes its tonemap exposure into the root-layer exposure of every camera a render product binds, and again whenever that differs (session 31511af9: f/16 over the declared f/8 on all four RGB sensors); the wall pins each mounted camera's declared exposure in the session layer, as the capture contract pins validated calibration, so the composed value stays declared."""
        from pxr import Usd

        stage = self.runtime.stage
        # a camera the automatic lights serve takes that light's declared exposure (the strobe-synchronised telephoto frame, the floodlight shadow frame) while they serve it
        mode, declared = "declared", record["declared"]
        if record["feed"]["path"] in (getattr(self.runtime, "lamp_camera_modes", None) or {}):
            mode, declared = self.runtime.camera_exposure(record["feed"]["path"])
        with Usd.EditContext(stage, stage.GetSessionLayer()):
            changed = restore_exposure(record["prim"], declared, knob("OBS_CAPTURE_CALIBRATION_RTOL", 1e-6))
        if record.get("mode", "declared") != mode:
            self.runtime.activity.emit("sensor_wall.exposure_mode", sensor=record["feed"]["name"], mode=mode, previous=record.get("mode", "declared"), fields=declared)
            record["mode"] = mode
        elif changed:
            self.runtime.activity.emit("sensor_wall.exposure_pinned", sensor=record["feed"]["name"], frame=self.frame_index, layer="session", fields=changed)

    @staticmethod
    def settle_frames() -> int:
        """Frames a new render product renders before its annotator is read; earlier reads see no buffer yet."""
        return int(knob("OBS_WALL_RGB_RENDER_FRAMES", 2))

    def upload(self, record) -> bool:
        device = record["device"]
        data = record["annotator"].get_data(device=device)
        width, height = record["size"]
        if data is None or getattr(data, "shape", None) is None or tuple(data.shape[:2]) != (height, width):
            return False
        if device == "cpu":
            self.provider(record["feed"]).set_data_array(np.ascontiguousarray(data), [width, height])
        else:
            self.provider(record["feed"]).set_bytes_data_from_gpu(data.ptr, [width, height])
        now = time.perf_counter()
        if record["last"] is not None:
            record["intervals"] = (record["intervals"] + [now - record["last"]])[-int(knob("OBS_WALL_RATE_WINDOW", 120)) :]
        record["last"] = now
        record["frames"] += 1
        return True

    def step_rgb(self, feeds):
        """Every RGB render product renders and is read every frame. A product's updates are never switched off and on: each switch rebuilds an RTX viewport, so a per-frame switch exhausts the renderer's resource descriptors (sessions d89a9ca6, 769f5743), and a read after a long switch-off finds the rebuilt viewport's buffer freed and crashes Kit (sessions c3705717, 03e32a4b)."""
        self.ensure_products(feeds)
        for record in self.products.values():
            if not self.current(record):
                continue
            self.keep_exposure(record)
            if self.frame_index >= record["ready_frame"]:
                self.upload(record)

    def park(self):
        """Stop reading the render products and park the thermal feeds; the products keep rendering and stay for the next encounter, because destroying one inside a frame callback stalls the renderer (session 6bd87023)."""
        thermal = getattr(self.runtime, "thermal_window", None)
        if thermal is not None:
            thermal.enabled = False

    def release(self):
        """Destroy the wall's render products, outside the frame loop only: at shutdown or when a different preview size is asked for."""
        self.park()
        for record in self.products.values():
            try:
                record["annotator"].detach()
            except Exception as exc:  # noqa: BLE001 - every product is released even when one annotator refuses
                self.runtime.activity.emit("sensor_wall.release.warning", sensor=record["feed"]["name"], message=f"{type(exc).__name__}: {exc}")
            record["product"].destroy()
        if self.products:
            self.runtime.activity.emit("sensor_wall.released", products=len(self.products))
        self.products = {}

    def update(self):
        """One app frame of the wall: the next RGB render product, the next thermal sensor; nothing while hidden, without sensors or during a capture."""
        self.frame_index += 1
        feeds = self.feeds()
        # an encounter mounting or dropping sensors rebuilds the tiles in place; the window keeps its dock
        if self.window is not None and tuple(feed["path"] for feed in feeds) != self.built_feeds:
            self.build()
        if not self.visible or not feeds:
            self.park()
            self.idle = True
            return
        # a renderer history reset marks a discontinuity (a seek, a reseed, a scene-coordinate jump of a fly-to), as does a large origin shift below the reset's jump; no product is read in a frame that had one
        resets = (getattr(self.runtime, "history_resets", 0), getattr(self.runtime, "origin_jumps", 0))
        if self.paused() or resets != self.history_seen:
            self.history_seen = resets
            self.idle = True
            return
        if self.idle:
            self.idle = False
            self.resettle("resumed after a hold, a capture or a change of mounted sensors")
        started = time.perf_counter()
        self.step_rgb([feed for feed in feeds if feed["kind"] == "rgb"])
        rgb_done = time.perf_counter()
        if any(feed["kind"] == "lwir" for feed in feeds):
            thermal = self.runtime.thermal()
            thermal.enabled = True
            if thermal.camera_path is None:
                thermal.camera_path = next(feed["path"] for feed in feeds if feed["kind"] == "lwir")
            thermal.update()
        # the two halves of the wall's frame cost, for the performance strip and its heartbeat
        self.timing = {"rgb_s": rgb_done - started, "lwir_s": time.perf_counter() - rgb_done}

    # readouts

    def specification(self) -> dict[str, Any]:
        if self.spec is None:
            import yaml

            self.spec = yaml.safe_load(open(self.runtime.thermal().product["sheet"]))
        return self.spec

    def range_reading(self, target: str) -> dict[str, Any]:
        """The lidar-surrogate range along the navigation boresight to the first target surface of the thermal state, with the specification's Gaussian noise and its dropout on mirror returns."""
        from dtlib.lwir_view import first_hit
        from dtlib.sensor_model import range_model

        thermal = self.runtime.thermal()
        model = range_model(self.specification())
        source = next((feed["path"] for feed in self.feeds() if feed["name"].endswith("Navigation")), None)
        lwir = next((feed["path"] for feed in self.feeds() if feed["kind"] == "lwir"), None)
        if source is None or lwir is None:
            return {"available": "missing", "reason": "the vehicle mounts no navigation camera or thermal sensor to carry the range boresight and target surface"}
        _, position, forward, _, _ = thermal.pose(source, target)
        _, cfg = thermal.optics(thermal.runtime.stage.GetPrimAtPath(lwir))
        view = thermal.view(target, lwir, cfg)
        distance, face = first_hit(view, position, forward, float(model["maximum_range_m"]) / view.meters_per_unit)
        if face < 0:
            return {"available": "no return", "maximum_range_m": model["maximum_range_m"]}
        true_m = distance * view.meters_per_unit
        body = view.bodies[int(view.face_body[face])] if view.bodies else "unknown"
        specular = "mirror" in str(body).lower()
        if specular and self.rng.random() < float(model["dropout"]):
            return {"available": "dropout", "surface": body, "true_m": true_m}
        sigma = max(float(model["sigma_floor_m"]), float(model["sigma_fraction_of_range"]) * true_m)
        return {"available": "available", "range_m": true_m + float(self.rng.normal(0.0, sigma)), "sigma_m": sigma, "true_m": true_m, "surface": body,
                "specular_dropout_modelled": any("mirror" in str(name).lower() for name in view.bodies)}

    def inertial_reading(self, packet: dict[str, Any]) -> dict[str, Any]:
        """Body rate and specific force from the solver's accepted state, with the specification's white noise and a per-session bias drawn at its bias instability."""
        model = self.specification()["sensors"]["inertial"]["noise_model"]
        rate = float(self.specification()["sensors"]["inertial"]["sample_rate_hz"]["value"])
        if self.bias is None:
            self.bias = {"gyro": self.rng.normal(0.0, model["gyro_bias_instability"]["value"], 3), "accel": self.rng.normal(0.0, model["accel_bias_instability"]["value"], 3)}
        omega = np.asarray(packet["angular_velocity_body_rad_s"], dtype=float)
        force = np.asarray((packet.get("actuators") or {}).get("actual_force_body_n", [0.0, 0.0, 0.0]), dtype=float)
        specific = force / float(packet["resources"]["mass_kg"])
        gyro_sigma = white_sigma(model["gyro_angle_random_walk"]["value"], rate)
        accel_sigma = white_sigma(model["accel_velocity_random_walk"]["value"], rate)
        return {"rate_rad_s": (omega + self.bias["gyro"] + self.rng.normal(0.0, gyro_sigma, 3)).tolist(), "specific_force_m_s2": (specific + self.bias["accel"] + self.rng.normal(0.0, accel_sigma, 3)).tolist(),
                "gyro_sigma_rad_s": gyro_sigma, "accel_sigma_m_s2": accel_sigma, "sample_rate_hz": rate}

    def attitude_reading(self, packet: dict[str, Any]) -> dict[str, Any]:
        """The inertial attitude quaternion with the specification's small-angle error, tighter across the boresight than about it."""
        from scipy.spatial.transform import Rotation

        model = self.specification()["sensors"]["attitude_estimate"]["noise_model"]
        cross, about = float(model["sigma_cross_boresight_rad"]["value"]), float(model["sigma_about_boresight_rad"]["value"])
        error = np.array([self.rng.normal(0.0, cross), self.rng.normal(0.0, about), self.rng.normal(0.0, cross)])
        truth = Rotation.from_matrix(np.asarray(packet["body_to_inertial"], dtype=float))
        estimate = truth * Rotation.from_rotvec(error)
        return {"quaternion_xyzw": estimate.as_quat().tolist(), "error_arcsec": float(np.linalg.norm(error)) * 206264.806, "sigma_cross_arcsec": cross * 206264.806, "sigma_about_arcsec": about * 206264.806}

    def refresh(self):
        """The readout, telemetry and performance lines, at the Director's refresh rate."""
        if self.window is None or not self.window.visible or not self.built_feeds:
            return
        encounter = getattr(self.runtime, "encounter", None)
        packet = getattr(encounter, "packet", None)
        if packet is None or "body_to_inertial" not in packet:
            return
        target = getattr(encounter, "target", None)
        readout = {"utc": self.runtime.snapshot["clock"]["utc"]}
        try:
            readout["range"] = self.range_reading(target) if target in self.runtime.thermal().product["targets"] else {"available": "missing", "reason": f"no surface state for {target}"}
            readout["inertial"] = self.inertial_reading(packet)
            readout["attitude"] = self.attitude_reading(packet)
        except (RuntimeError, ValueError, KeyError, FileNotFoundError) as exc:
            readout["error"] = f"{type(exc).__name__}: {exc}"
        self.readout = readout
        rng = readout.get("range", {})
        imu, att = readout.get("inertial", {}), readout.get("attitude", {})
        range_text = f"{rng['range_m']:.2f} m (sigma {rng['sigma_m'] * 100:.1f} cm) to {rng['surface']}" if rng.get("available") == "available" else rng.get("available", "unavailable")
        lines = [f"Range (lidar surrogate, navigation boresight): {range_text}"]
        if imu:
            lines.append("IMU: rate " + ", ".join(f"{v * 1e3:+.3f}" for v in imu["rate_rad_s"]) + " mrad/s | specific force " + ", ".join(f"{v * 1e3:+.3f}" for v in imu["specific_force_m_s2"]) + " mm/s2")
        if att:
            lines.append("Attitude estimate: q " + ", ".join(f"{v:+.5f}" for v in att["quaternion_xyzw"]) + f" (xyzw), error {att['error_arcsec']:.1f} arcsec")
        if readout.get("error"):
            lines.append("Readout error: " + readout["error"])
        self.readout_label.text = "\n".join(lines)
        self.telemetry_label.text = telemetry_text(self.runtime, packet)
        self.refresh_lights()
        monitor = getattr(self.runtime, "perf_monitor", None)
        self.performance_label.text = monitor.text() if monitor is not None else ""
        selected = next((feed for feed in self.feeds() if feed["name"] == self.selected), None)
        self.primary_label.text = feed_caption(self, selected) if selected else ""
        for feed in self.feeds():
            if feed["name"] in self.labels:
                self.labels[feed["name"]].text = tile_caption(self, feed)

    def state(self) -> dict[str, Any]:
        """Every feed's kind, size, frame count and achieved rate, for the proofs."""
        feeds = []
        for feed in self.feeds():
            if feed["kind"] == "rgb":
                record = self.products.get(feed["path"], {})
                intervals = record.get("intervals", [])
                feeds.append({**feed, "size": list(record.get("size", ())), "frames": record.get("frames", 0), "rate_hz": 1.0 / float(np.median(intervals)) if intervals else None})
            else:
                last = (getattr(getattr(self.runtime, "thermal_window", None), "last", None) or {}).get(feed["path"]) or {}
                feeds.append({**feed, "size": last.get("array"), "frame": last.get("frame"), "frame_s": last.get("frame_s"), "target": last.get("target")})
        return {"visible": self.visible, "docked_in": "Director", "selected": self.selected, "feeds": feeds, "readout": self.readout, "paused": self.paused(),
                "rgb_updates": "every frame", "lwir_hz": knob("OBS_LWIR_UPDATE_HZ", 30.0)}


def tile_caption(wall: SensorWall, feed: dict[str, str]) -> str:
    if feed["kind"] == "rgb":
        record = wall.products.get(feed["path"], {})
        intervals = record.get("intervals", [])
        return f"{feed['name']} {1.0 / float(np.median(intervals)):.0f} Hz" if intervals else feed["name"]
    last = (getattr(getattr(wall.runtime, "thermal_window", None), "last", None) or {}).get(feed["path"]) or {}
    return f"{feed['name']} {last['frame_s'] * 1e3:.0f} ms" if last.get("frame_s") else feed["name"]


def feed_caption(wall: SensorWall, feed: dict[str, str]) -> str:
    if feed["kind"] == "lwir":
        last = (getattr(getattr(wall.runtime, "thermal_window", None), "last", None) or {}).get(feed["path"]) or {}
        if not last.get("target"):
            return f"{feed['name']}: {last.get('reason', 'no thermal target in view')}"
        lo, hi = last["display_k"]
        return (f"{feed['name']} LWIR {last['lens']} {last['focal_length_mm']:.1f} mm f/{last['f_number']:g}, {last['array'][0]}x{last['array'][1]}, NETD {last['netd_f1_k']:g} K | "
                f"{last['target']} at {last['range_m']:.1f} m | apparent {lo:.0f} K (black) to {hi:.0f} K (white); grey hatching marks surfaces with no sourced temperature")
    record = wall.products.get(feed["path"], {})
    size = record.get("size")
    return f"{feed['name']} RGB render product {size[0]}x{size[1]} of the 2464x2056 sensor, RTX on the live stage" if size else f"{feed['name']} RGB"


def light_label(name: str) -> str:
    """A lamp's caption: Flood or Strobe and where it sits, from LeftTop or UpperPortSpot."""
    if name.endswith("Spot"):
        stem = name[: -len("Spot")]
        level = "upper" if stem.startswith("Upper") else "lower"
        return f"Strobe\n{level} {stem[len(level):].lower()}"
    side = "left" if name.startswith("Left") else "right"
    return f"Flood\n{side} {name[len(side):].lower()}"


def lights_text(runtime) -> str:
    """Why the lights are as they are: what each camera sees in shadow and how much of it the lights make visible, the power against the battery's budget, and the exposure each served camera takes."""
    status = getattr(runtime, "lamp_status", None)
    if not status or not status.get("cameras"):
        reason = (status or {}).get("reason")
        return f"Lights automatic: off, {reason}" if reason else ("Lights automatic: waiting for the first plan" if knob("OBS_LAMP_PLANNER", 1) else "Lights: boresight rule (OBS_LAMP_PLANNER=0)")
    budget = status.get("budget") or {}
    limit = budget.get("budget_w", float("inf"))
    parts = [f"Lights automatic: {len(status['floods'])} floodlights and {len(status['strobes'])} strobe heads on, {status['power_w']:.0f} W"
             + (f" of {limit:.0f} W" if np.isfinite(limit) else "") + f" ({budget.get('tier', '')})"
             + (f", battery {100 * status['battery_fraction']:.1f}%" if status.get("battery_fraction") is not None else "")]
    for name, row in status["cameras"].items():
        served = row.get("served_share")
        parts.append(f"{name} {100 * row['dark_share']:.0f}% in shadow" + (f", {100 * served:.0f}% made visible" if served is not None and row.get("wants_light") else ""))
    modes = status.get("camera_modes") or {}
    exposures = sorted({f"{path.rsplit('/', 1)[-1]} {mode} frame" for path, mode in modes.items()})
    if status.get("viewport_exposure") == "lamp":
        exposures.append("viewport lamp exposure")
    return " | ".join(parts) + ("\nExposure: " + ", ".join(exposures) if exposures else "")


def telemetry_text(runtime, packet: dict[str, Any]) -> str:
    """Battery, speed, clearance, propellant, lamps and the tracker in one line each."""
    resources, safety, operator = packet.get("resources", {}), packet.get("safety", {}), packet.get("operator", {})
    tracking = (packet.get("tracking") or {}).get("status") or {}
    lamps = operator.get("lamps_on") or []
    auto = getattr(runtime, "lamp_auto_state", None)
    lines = [
        f"Battery {100 * resources.get('battery_fraction', float('nan')):.1f}% | speed {safety.get('relative_speed_m_s', float('nan')) * 100:.2f} cm/s | clearance {safety.get('surface_clearance_bound_m', float('nan')):.2f} m | propellant {resources.get('propellant_kg', float('nan')):.3f} kg",
        f"Lamps {'on: ' + ', '.join(lamps) if lamps else 'off'}{' (automatic, target side in shadow)' if auto else ' (automatic, lit)' if auto is False else ''} | phase {packet.get('phase')}",
    ]
    if tracking:
        held = f", held: {tracking['held']}" if tracking.get("held") else ""
        lines.append(f"Tracking {tracking.get('area') or 'whole target'} in {tracking.get('sensor')}: {tracking.get('error_px', float('nan')):.1f} px off centre at {tracking.get('range_m', float('nan')):.1f} m{held}")
    else:
        lines.append("Tracking off: body axis on the target's centre")
    return "\n".join(lines)
