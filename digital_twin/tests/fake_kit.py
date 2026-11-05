"""A stand-in for the Kit runtime so the container programs' control flow runs on the host: carb settings, SimulationApp, omni.usd, Replicator annotators, NVTX."""

from __future__ import annotations

import sys
import types
from typing import Any

import numpy as np

from programs import nvtxranges

RTX_DEFAULTS: dict[str, Any] = {
    "/rtx/rendermode": "RaytracedLighting",
    "/rtx/post/tonemap/op": 6,
    "/rtx/post/tonemap/filmIso": 100.0,
    "/rtx/post/tonemap/fNumber": 5.0,
    "/rtx/post/tonemap/responsivity": 1.0,
    "/rtx/post/tonemap/enableSrgbToGamma": True,
    "/rtx/post/tonemap/exposureTime": 0.02,
    "/rtx/post/histogram/enabled": False,
    "/rtx/pathtracing/optixDenoiser/enabled": True,
}


def _parse_cli_value(text: str) -> Any:
    lowered = text.lower()
    if lowered in ("true", "false"):
        return lowered == "true"
    try:
        return int(text)
    except ValueError:
        pass
    try:
        return float(text)
    except ValueError:
        return text


class FakeSettings:
    """carb.settings.ISettings with just the surface the programs use."""

    def __init__(self) -> None:
        self.store: dict[str, Any] = dict(RTX_DEFAULTS)

    def get(self, path: str) -> Any:
        return self.store.get(path)

    def set(self, path: str, value: Any) -> None:
        self.store[path] = value

    set_int = set_float = set_bool = set_string = set


class FakeScene:
    """What the fake renderer draws: a centred subject square whose radiance scales with exposure time."""

    def __init__(self, width: int, height: int, radiance: float = 40.0, subject_fraction: float = 0.5, labelled: bool = True, large_ids: bool = False) -> None:
        self.width = width
        self.height = height
        self.radiance = radiance
        self.subject_fraction = subject_fraction
        self.labelled = labelled
        self.large_ids = large_ids
        self.frames_stepped = 0
        self.renders: list[dict[str, Any]] = []

    def subject(self) -> np.ndarray:
        mask = np.zeros((self.height, self.width), dtype=bool)
        half_h = int(self.height * self.subject_fraction / 2)
        half_w = int(self.width * self.subject_fraction / 2)
        mask[self.height // 2 - half_h : self.height // 2 + half_h, self.width // 2 - half_w : self.width // 2 + half_w] = True
        return mask

    def rgb(self, settings: FakeSettings, camera_seed: float) -> np.ndarray:
        if self.frames_stepped == 0:
            return np.zeros((self.height, self.width, 4), dtype=np.uint8)
        exposure = float(settings.get("/rtx/post/tonemap/exposureTime"))
        iso = float(settings.get("/rtx/post/tonemap/filmIso"))
        f_number = float(settings.get("/rtx/post/tonemap/fNumber"))
        value = self.radiance * exposure * iso / 100.0 * 25.0 / (f_number**2)
        rng = np.random.default_rng(int(camera_seed * 1000) % 2**32 + self.frames_stepped)
        luma = np.clip(value + rng.normal(0.0, 0.01, (self.height, self.width)), 0.0, 1.0)
        frame = np.zeros((self.height, self.width, 4), dtype=np.uint8)
        subject = self.subject()
        frame[..., 0][subject] = (luma[subject] * 255).astype(np.uint8)
        frame[..., 1][subject] = (luma[subject] * 255).astype(np.uint8)
        frame[..., 2][subject] = (luma[subject] * 255).astype(np.uint8)
        frame[..., 3] = 255
        return frame

    def depth(self, camera_distance: float) -> np.ndarray:
        depth = np.full((self.height, self.width), np.inf, dtype=np.float32)
        depth[self.subject()] = float(camera_distance)
        return depth

    def normals(self) -> np.ndarray:
        # Subject pixels face the camera as unit world normals; background pixels carry the zero vector.
        buffer = np.zeros((self.height, self.width, 4), dtype=np.float32)
        buffer[..., 2][self.subject()] = 1.0
        return buffer

    def semantic(self) -> tuple[np.ndarray, dict[str, Any]]:
        ids = np.zeros((self.height, self.width), dtype=np.uint32)
        subject = self.subject()
        left = subject.copy()
        left[:, self.width // 2 :] = False
        right = subject & ~left
        if self.labelled:
            ids[left] = 2
            ids[right] = 3
            labels = {"0": {"class": "BACKGROUND"}, "2": {"class": "a"}, "3": {"class": "b"}}
        else:
            ids[subject] = 1
            labels = {"0": {"class": "BACKGROUND"}, "1": {"class": "UNLABELLED"}}
        return ids, labels

    def instance(self) -> tuple[np.ndarray, dict[str, Any]]:
        ids, _ = self.semantic()
        if self.large_ids:
            ids = ids * 40000
        labels = {str(int(i)): f"/World/Prim_{int(i)}" for i in np.unique(ids)}
        return ids.astype(np.uint32), {"idToLabels": labels, "idToSemantics": {k: {"class": "a" if k == "2" else "b"} for k in labels}}


class FakeAnnotator:
    def __init__(self, name: str, init_params: dict[str, Any] | None, kit: FakeKit) -> None:
        self.name = name
        self.init_params = init_params or {}
        self.kit = kit
        self.attached_to: list[Any] = []

    def attach(self, render_products: list[Any]) -> None:
        self.attached_to = list(render_products)

    def detach(self, render_product: Any = None) -> None:
        self.attached_to = [rp for rp in self.attached_to if render_product is not None and rp is not render_product]

    def get_data(self) -> Any:
        scene = self.kit.scene
        camera = self.kit.camera_pose()
        if self.name == "rgb":
            return scene.rgb(self.kit.settings, camera["seed"])
        if self.name == "distance_to_camera":
            return scene.depth(camera["distance"])
        if self.name == "normals":
            return scene.normals()
        if self.name == "semantic_segmentation":
            ids, labels = scene.semantic()
            return {"data": ids, "info": {"idToLabels": labels}}
        if self.name in ("instance_segmentation", "instance_id_segmentation"):
            ids, info = scene.instance()
            return {"data": ids, "info": info}
        if self.name == "bounding_box_2d_tight":
            rows = np.zeros(0, dtype=[("semanticId", "<u4"), ("x_min", "<i4"), ("y_min", "<i4"), ("x_max", "<i4"), ("y_max", "<i4"), ("occlusionRatio", "<f4")])
            return {"data": rows, "info": {"idToLabels": {}, "primPaths": []}}
        if self.name == "camera_params":
            focal, aperture = 50.0, 20.955
            width, height = scene.width, scene.height
            projection = [0.0] * 16
            projection[0] = 2 * focal / aperture
            projection[5] = 2 * focal / (aperture * height / width)
            projection[11] = -1.0
            return {"cameraProjection": np.array(projection), "cameraFocalLength": focal, "cameraAperture": np.array([aperture, aperture * height / width]), "renderProductResolution": np.array([width, height]), "cameraModel": "pinhole"}
        raise KeyError(f"fake annotator has no data for {self.name}")


class FakeRenderProduct:
    def __init__(self, path: str) -> None:
        self.path = path
        self.destroyed = False

    def destroy(self) -> None:
        self.destroyed = True


class FakeKit:
    """Holds the state the fake modules share: settings, stage context, scene, annotators."""

    def __init__(self, scene: FakeScene, *, fail_second_stage: bool = False) -> None:
        self.settings = FakeSettings()
        self.scene = scene
        self.stage = None
        self.stage_path: str | None = None
        self.stages_opened = 0
        self.fail_second_stage = fail_second_stage
        self.launch: dict[str, Any] | None = None
        self.annotators: list[FakeAnnotator] = []
        self.render_products: list[FakeRenderProduct] = []
        self.closed = False
        self.camera_path = "/World/CaptureCamera"
        self.nvtx_ranges: list[str] = []

    def camera_pose(self) -> dict[str, float]:
        from pxr import Gf, UsdGeom

        prim = self.stage.GetPrimAtPath(self.camera_path) if self.stage else None
        if not prim:
            return {"distance": 10.0, "seed": 0.0}
        matrix = UsdGeom.Xformable(prim).ComputeLocalToWorldTransform(0.0)
        position = matrix.ExtractTranslation()
        return {"distance": float((position - Gf.Vec3d(0, 0, 0)).GetLength()), "seed": float(abs(position[0]) + abs(position[1]) * 3 + abs(position[2]) * 7)}

    def install(self) -> dict[str, Any]:
        """Put the fake modules into sys.modules and return the previous entries for restoration."""
        kit = self
        previous = {name: sys.modules.get(name) for name in ("isaacsim", "carb", "carb.settings", "omni", "omni.kit", "omni.kit.app", "omni.usd", "omni.replicator", "omni.replicator.core", "PIL_marker")}

        class SimulationApp:
            def __init__(self, launch: dict[str, Any], experience: str) -> None:
                kit.launch = dict(launch)
                kit.experience = experience
                renderer = launch.get("renderer", "RealTimePathTracing")
                kit.settings.set("/rtx/rendermode", renderer)
                kit.settings.set("/rtx/pathtracing/optixDenoiser/enabled", bool(launch.get("denoiser", True)))
                # the image's SimulationApp pins the per-iteration count, the accumulation limit and its clamp together
                spp = int(launch.get("samples_per_pixel_per_frame", 64))
                for path in ("/rtx/pathtracing/spp", "/rtx/pathtracing/totalSpp", "/rtx/pathtracing/clampSpp"):
                    kit.settings.set(path, spp)
                for arg in launch.get("extra_args", []):
                    if arg.startswith("--/") and "=" in arg:
                        path, _, value = arg[2:].partition("=")
                        kit.settings.set(path, _parse_cli_value(value))

            def update(self) -> None:
                return None

            def close(self) -> None:
                kit.closed = True

        isaacsim = types.ModuleType("isaacsim")
        isaacsim.SimulationApp = SimulationApp

        carb = types.ModuleType("carb")
        carb_settings = types.ModuleType("carb.settings")
        carb_settings.get_settings = lambda: kit.settings
        carb.settings = carb_settings

        class Manager:
            enabled: set[str] = set()

            def is_extension_enabled(self, name: str) -> bool:
                return name in self.enabled

            def set_extension_enabled_immediate(self, name: str, enabled: bool) -> bool:
                if enabled:
                    self.enabled.add(name)
                return enabled

            def get_extensions(self) -> list[dict[str, object]]:
                return [{"id": name, "enabled": True} for name in sorted(self.enabled)]

        class App:
            def get_extension_manager(self) -> Manager:
                return Manager()

        omni = types.ModuleType("omni")
        omni_kit = types.ModuleType("omni.kit")
        omni_kit_app = types.ModuleType("omni.kit.app")
        omni_kit_app.get_app = lambda: App()
        omni_kit.app = omni_kit_app
        omni.kit = omni_kit

        class Context:
            def open_stage(self, path: str) -> bool:
                from pxr import Usd

                kit.stages_opened += 1
                if kit.fail_second_stage and kit.stages_opened > 1:
                    raise RuntimeError("fake Kit refuses a second stage")
                kit.stage = Usd.Stage.Open(path)
                kit.stage_path = path
                kit.scene.frames_stepped = 0
                return True

            def get_stage(self) -> Any:
                return kit.stage

        omni_usd = types.ModuleType("omni.usd")
        omni_usd.get_context = lambda: Context()
        omni.usd = omni_usd

        class Create:
            @staticmethod
            def render_product(camera: str, resolution: tuple[int, int], force_new: bool = False, **_: Any) -> FakeRenderProduct:
                kit.camera_path = str(camera)
                kit.scene.width, kit.scene.height = int(resolution[0]), int(resolution[1])
                if not force_new and kit.render_products and not kit.render_products[-1].destroyed:
                    return kit.render_products[-1]
                product = FakeRenderProduct(f"/Render/RenderProduct_{len(kit.render_products)}")
                kit.render_products.append(product)
                return product

        class AnnotatorRegistry:
            @staticmethod
            def get_annotator(name: str, init_params: dict[str, Any] | None = None, **_: Any) -> FakeAnnotator:
                annotator = FakeAnnotator(name, init_params, kit)
                kit.annotators.append(annotator)
                return annotator

        class Orchestrator:
            @staticmethod
            def step(rt_subframes: int = 1, **_: Any) -> None:
                kit.scene.frames_stepped += max(1, int(rt_subframes))

        omni_replicator = types.ModuleType("omni.replicator")
        omni_replicator_core = types.ModuleType("omni.replicator.core")
        omni_replicator_core.create = Create
        omni_replicator_core.AnnotatorRegistry = AnnotatorRegistry
        omni_replicator_core.orchestrator = Orchestrator
        omni_replicator_core.__version__ = "fake"
        omni_replicator.core = omni_replicator_core
        omni.replicator = omni_replicator

        class FakeNvtxLibrary:
            """The two libnvToolsExt entry points nvtxranges binds; pushed range names land on kit.nvtx_ranges."""

            @staticmethod
            def nvtxRangePushA(name: bytes) -> int:
                kit.nvtx_ranges.append(name.decode("utf-8"))
                return 0

            @staticmethod
            def nvtxRangePop() -> int:
                return 0

        previous["nvtxranges._lib"] = nvtxranges._lib
        nvtxranges._lib = FakeNvtxLibrary()

        for name, module in (("isaacsim", isaacsim), ("carb", carb), ("carb.settings", carb_settings), ("omni", omni), ("omni.kit", omni_kit), ("omni.kit.app", omni_kit_app), ("omni.usd", omni_usd), ("omni.replicator", omni_replicator), ("omni.replicator.core", omni_replicator_core)):
            sys.modules[name] = module
        return previous

    @staticmethod
    def restore(previous: dict[str, Any]) -> None:
        nvtxranges._lib = previous.pop("nvtxranges._lib", nvtxranges._lib)
        for name, module in previous.items():
            if module is None:
                sys.modules.pop(name, None)
            else:
                sys.modules[name] = module
