"""Render catalog radiance in camera coordinates without distant scene geometry."""

import json
import time
from pathlib import Path

import carb
import numpy as np
import omni.ui as ui
import warp as wp

from .common import knob, sha256
from .sky_gpu import clear_sky, raster_stars


class AstronomicalSky:
    def __init__(self, runtime):
        self.runtime = runtime
        self.suspended = False
        self.provider = None
        self.settings = carb.settings.get_settings()
        self.keys = [
            "/rtx/background/source/type",
            "/rtx/background/source/texture/path",
            "/rtx/background/source/texture/colorSpace",
            "/rtx/background/source/texture/textureMode",
            "/rtx/background/source/texture/luminanceScale",
        ]
        self.saved = {key: self.settings.get(key) for key in self.keys}
        directory = Path(json.loads((runtime.root / "outputs/sky/radiometry/latest.json").read_text())["directory"])
        self.manifest_path = directory / "manifest.json"
        self.manifest = json.loads(self.manifest_path.read_text())
        self.manifest_sha256 = sha256(self.manifest_path)
        self.constants = self.manifest["constants"]
        runtime.activity.emit("sky.loading", catalog=str(self.manifest_path), rows=self.manifest["rows"])
        parameters = []
        flux = []
        for tile in self.manifest["tiles"]:
            if sha256(tile["path"]) != tile["sha256"] or sha256(tile["motion"]["path"]) != tile["motion"]["sha256"]:
                raise ValueError("sky photometry or motion checksum changed")
            parameters.append(np.load(tile["motion"]["path"], allow_pickle=False))
            data = np.load(tile["path"], allow_pickle=False)
            flux.append(data["rgb_lux"].copy())
        self.device = "cuda:0"
        self.parameters = wp.array(np.concatenate(parameters), dtype=wp.float64, device=self.device)
        self.flux = wp.array(np.concatenate(flux), dtype=wp.float32, device=self.device)
        self.stream = wp.Stream(self.device)
        self.stream.wait_stream(wp.get_stream(self.device))
        self.rows = sum(len(row) for row in parameters)
        if self.rows != self.manifest["rows"]:
            raise ValueError("sky catalog row count differs from manifest")
        self.pixels = None
        self.resolution = None
        self.last_identity = None
        self.duration_s = None
        self.updated = 0
        self.phase_times = {}
        self.name = "observatory_stellar_sky_" + runtime.session
        self.provider = ui.DynamicTextureProvider(self.name)
        runtime.activity.emit("sky.loaded", **self.state())

    def state(self):
        return {
            "catalog": str(self.manifest_path),
            "catalog_sha256": self.manifest_sha256,
            "sources": self.rows,
            "photometry_methods": self.manifest["method_counts"],
            "photometry_definitions": self.manifest["methods"],
            "observer_convention": "geometric ICRS, catalog proper motion and supported parallax",
            "rendered_et": self.last_identity[5] if self.last_identity else None,
            "exposure_gain": knob("OBS_SKY_EDUCATIONAL_GAIN", 20.0) if self.runtime.sky_enhanced else 1.0,
            "last_update_s": self.duration_s,
            "phase_times_s": self.phase_times,
            "synchronization": "sky stream only; same-frame GPU copy; no asynchronous provider fence exposed",
            "updates": self.updated,
            "resolution": self.resolution,
            "radiometry_limitations": self.manifest["limitations"],
            "extended_sky": "registered extended survey radiance pending; decorative panorama excluded from calibrated star layer",
            "optics": "energy-conserving tent reconstruction; physical sensor PSF pending",
        }

    def update(self, force=False, camera_sample=None):
        if self.suspended:
            return
        r = self.runtime
        snapshot = r.snapshot if camera_sample else getattr(r, "display_snapshot", r.snapshot)
        width, height = map(int, camera_sample["resolution"] if camera_sample else r.view.resolution)
        focal = camera_sample["focal_length_usd"] if camera_sample else r.camera.GetFocalLengthAttr().Get()
        horizontal = camera_sample["horizontal_aperture_usd"] if camera_sample else r.camera.GetHorizontalApertureAttr().Get()
        vertical = camera_sample["vertical_aperture_usd"] if camera_sample else r.camera.GetVerticalApertureAttr().Get()
        tan_x = float(horizontal / focal / 2)
        tan_y = float(vertical / focal / 2) if camera_sample else tan_x * height / width
        exposure = float(camera_sample["linear_exposure_scale"] if camera_sample else r.camera.ComputeLinearExposureScale())
        eye = np.asarray(camera_sample["eye_eclipj2000_m"]) if camera_sample else getattr(r, "display_eye", r.eye)
        rotation = np.asarray(camera_sample["camera_to_eclipj2000"]) if camera_sample else getattr(r, "display_rotation", r.rotation)
        gain = knob("OBS_SKY_EDUCATIONAL_GAIN", 20.0) if r.sky_enhanced else 1.0
        identity = (width, height, tan_x, exposure, gain, snapshot["et"], eye.tobytes(), rotation.tobytes(), tan_y)
        if identity == self.last_identity and not force:
            return
        started = time.perf_counter()
        if self.resolution != (width, height):
            with wp.ScopedStream(self.stream):
                self.pixels = wp.empty((height, width, 4), dtype=wp.float32, device=self.device)
            self.resolution = (width, height)
        icrs_to_scene = r.ref.sky_rotation()
        observer = icrs_to_scene.T @ eye / self.constants["au_m"]
        matrix = rotation.T @ icrs_to_scene
        prepared = time.perf_counter()
        year = (snapshot["clock"]["jd_tdb"] - self.constants["j2000_jd"]) / self.constants["jyear_days"] + self.constants["j2000_year"]
        wp.launch(clear_sky, dim=(height, width), inputs=[self.pixels], device=self.device, stream=self.stream)
        wp.launch(
            raster_stars,
            dim=self.rows,
            inputs=[
                self.parameters,
                self.flux,
                wp.float64(year),
                wp.vec3d(*observer),
                wp.float64(self.constants["au_light_time_jyear"]),
                wp.mat33d(matrix.ravel().tolist()),
                wp.float64(tan_x),
                wp.float64(tan_y),
                width,
                height,
                wp.float64(exposure * gain),
                self.pixels,
            ],
            device=self.device,
            stream=self.stream,
        )
        launched = time.perf_counter()
        wp.synchronize_stream(self.stream)
        synchronized = time.perf_counter()
        self.provider.set_bytes_data_from_gpu(self.pixels.ptr, [width, height], format=ui.TextureFormat.RGBA32_SFLOAT, strict=True)
        uploaded = time.perf_counter()
        self.settings.set("/rtx/background/source/texture/colorSpace", 1)
        self.settings.set("/rtx/background/source/texture/textureMode", 2)
        self.settings.set("/rtx/background/source/texture/luminanceScale", 1.0)
        self.settings.set("/rtx/background/source/texture/path", "dynamic://" + self.name)
        self.settings.set("/rtx/background/source/type", 1)
        self.last_identity = identity
        self.updated += 1
        self.duration_s = time.perf_counter() - started
        self.phase_times = {
            "prepare": prepared - started,
            "launch": launched - prepared,
            "stream_wait": synchronized - launched,
            "texture_copy": uploaded - synchronized,
            "total": self.duration_s,
        }

    def close(self):
        for key, value in self.saved.items():
            self.settings.destroy_item(key) if value is None else self.settings.set(key, value)
        self.provider = None
