"""Christian's fast science-camera raster outside his container, with our 10-family labels.

His mission loop renders every science (SCI) frame with the iteration-2 classic raster (CachedRaster around the
published nvdiffrast renderer, runtime root o2/) under oa/sci_fixed2k.py: his FAST scene plus the truth runs' Key and
Opposing distant lights and an unoccluded Lambert dome term, tone-mapped with the frozen Reinhard encoding
(oa/oldstack.py SciCamera, profile 'fixed2k'). This module builds that renderer from the runtime root on the host
(CNAV_O2, default ~/camera-nav-runtime/o2) in any Python with torch, nvdiffrast and usd-core (the raster-nvdiffrast
venv), so it runs on a workstation or AWS GPU without the Isaac Sim container. His files are read, never changed: the
lit scene layer and the dome-patched renderer copy are written to a work folder, from his own sci_fixed2k.py text.

Labels: each covered pixel's mesh instance gives its family through the team's table (interface.group2.component_gt
FINE_TO_FAMILY over the mesh's semantics:labels:class), the Inspector's own meshes (prims under /World/Inspector/) the
inspector family; UNLABELLED meshes give 255 (not scored), uncovered pixels background. An unmapped label stops the
render, as the team's GT writer does.

Poses follow his convention (verified on his fresh-view records): camera_position = body_position + R_body @ MOUNT and
camera_to_world = R_body @ R_BODY_CAMERA, the camera's columns being (right, up, back): it looks along -z.
"""
from __future__ import annotations

import importlib.util
import os
import re
import sys
from pathlib import Path

import numpy as np

CAMERA_NAV = Path(__file__).resolve().parents[1] / "camera_nav"
O2 = Path(os.environ.get("CNAV_O2", Path.home() / "camera-nav-runtime" / "o2"))
INSPECTOR_PREFIX = "/World/Inspector/"
FOCAL_MM = 16.0                       # SciCamera's physical_camera (only sets the aperture/focal ratio)


def _load(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def frozen_constants() -> dict:
    """SCIENCE_K, MOUNT and R_BODY_CAMERA from his oa/oldstack.py, the Reinhard unit scale from o2's sensor_service."""
    old = _load("cnav_oldstack_constants", CAMERA_NAV / "oa" / "oldstack.py")
    text = (O2 / "render" / "sensor_service.py").read_text(encoding="utf-8")
    scale = re.findall(r"^FROZEN_RASTER_UNIT_SCALE\s*=\s*([0-9.eE+-]+)\s*$", text, flags=re.M)
    if len(scale) != 1:
        raise RuntimeError("FROZEN_RASTER_UNIT_SCALE not found once in o2/render/sensor_service.py")
    return {"science_k": dict(old.SCIENCE_K), "mount": np.asarray(old.MOUNT_B, dtype=np.float64),
            "r_body_camera": np.asarray(old.R_B_C, dtype=np.float64), "unit_scale": float(scale[0])}


# ========================================================================================================
# POSES
# ========================================================================================================
def quaternion_wxyz(R: np.ndarray) -> list[float]:
    """Unit quaternion (w, x, y, z) of a rotation matrix (Shepperd's method), w >= 0."""
    R = np.asarray(R, dtype=np.float64)
    trace = np.trace(R)
    if trace > 0:
        s = 2.0 * np.sqrt(trace + 1.0)
        q = [0.25 * s, (R[2, 1] - R[1, 2]) / s, (R[0, 2] - R[2, 0]) / s, (R[1, 0] - R[0, 1]) / s]
    elif R[0, 0] > R[1, 1] and R[0, 0] > R[2, 2]:
        s = 2.0 * np.sqrt(1.0 + R[0, 0] - R[1, 1] - R[2, 2])
        q = [(R[2, 1] - R[1, 2]) / s, 0.25 * s, (R[0, 1] + R[1, 0]) / s, (R[0, 2] + R[2, 0]) / s]
    elif R[1, 1] > R[2, 2]:
        s = 2.0 * np.sqrt(1.0 + R[1, 1] - R[0, 0] - R[2, 2])
        q = [(R[0, 2] - R[2, 0]) / s, (R[0, 1] + R[1, 0]) / s, 0.25 * s, (R[1, 2] + R[2, 1]) / s]
    else:
        s = 2.0 * np.sqrt(1.0 + R[2, 2] - R[0, 0] - R[1, 1])
        q = [(R[1, 0] - R[0, 1]) / s, (R[0, 2] + R[2, 0]) / s, (R[1, 2] + R[2, 1]) / s, 0.25 * s]
    q = np.asarray(q) / np.linalg.norm(q)
    return (q if q[0] >= 0 else -q).tolist()


def rotation(q) -> np.ndarray:
    w, x, y, z = np.asarray(q, dtype=np.float64) / np.linalg.norm(q)
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


def look_rotation(eye, target, up_hint=(0.0, 0.0, 1.0), roll_deg: float = 0.0) -> np.ndarray:
    """Camera-to-world rotation (columns right, up, back) looking from eye at target, up toward up_hint, then rolled
    about the optical axis by roll_deg."""
    forward = np.asarray(target, dtype=np.float64) - np.asarray(eye, dtype=np.float64)
    forward /= np.linalg.norm(forward)
    back = -forward
    hint = np.asarray(up_hint, dtype=np.float64)
    if abs(float(hint @ forward)) > 0.999 * np.linalg.norm(hint):   # looking along the hint: any other axis
        hint = np.array([1.0, 0.0, 0.0]) if abs(forward[0]) < 0.9 else np.array([0.0, 1.0, 0.0])
    right = np.cross(hint, back)
    right /= np.linalg.norm(right)
    up = np.cross(back, right)
    if roll_deg:
        a = np.radians(roll_deg)
        right, up = np.cos(a) * right + np.sin(a) * up, -np.sin(a) * right + np.cos(a) * up
    return np.stack([right, up, back], axis=1)


def pose_row(eye, camera_to_world, constants: dict, K: dict | None = None) -> dict:
    """The capture row CachedRaster takes: the body state that puts the science camera at eye with this rotation."""
    Rwc = np.asarray(camera_to_world, dtype=np.float64)
    R_body = Rwc @ constants["r_body_camera"].T
    body = np.asarray(eye, dtype=np.float64) - R_body @ constants["mount"]
    return {"body_state": {"t_s": 0.0, "actual_position_m": body.tolist(),
                           "actual_quaternion_wxyz": quaternion_wxyz(R_body), "velocity_m_s": [0.0, 0.0, 0.0]},
            "camera_position_m": np.asarray(eye, dtype=np.float64).tolist(), "camera_to_world_rotation": Rwc.tolist(),
            "intrinsics": dict(K or constants["science_k"])}


# ========================================================================================================
# LABELS
# ========================================================================================================
def family_table() -> tuple[dict, dict, int]:
    """(FAMILY_IDS, FINE_TO_FAMILY, IGNORE_ID) of the team's component GT (interface.group2.component_gt)."""
    from interface.group2.component_gt import FAMILY_IDS, FINE_TO_FAMILY, IGNORE_ID
    return dict(FAMILY_IDS), dict(FINE_TO_FAMILY), int(IGNORE_ID)


def instance_families(instances: list[dict]) -> tuple[np.ndarray, dict]:
    """Family id of every renderer instance (index = instance id), and the label -> family record."""
    family_ids, fine_to_family, ignore = family_table()
    lut = np.empty(len(instances), dtype=np.uint8)
    used, unmapped = {}, set()
    for i, inst in enumerate(instances):
        label = inst["class"]
        if inst["prim"].startswith(INSPECTOR_PREFIX):
            family = "inspector"
        elif label in {"UNLABELLED", "unlabelled"}:
            family = None
        elif label in fine_to_family:
            family = fine_to_family[label]
        else:
            unmapped.add(label)
            continue
        lut[i] = ignore if family is None else family_ids[family]
        used.setdefault(label, set()).add(family)
    if unmapped:
        raise ValueError(f"unmapped semantic classes on the target: {sorted(unmapped)}")
    return lut, {label: sorted(str(f) for f in fams) for label, fams in used.items()}


# ========================================================================================================
# RENDERER
# ========================================================================================================
class SciRaster:
    """His SciCamera('fixed2k') renderer, built from the host runtime root; render(row) -> (rgb uint8, family ids)."""

    def __init__(self, work: Path, gain: float = 1.0, dome: float | None = None, device: str = "cuda"):
        work = Path(work)
        work.mkdir(parents=True, exist_ok=True)
        fixed = _load("cnav_sci_fixed2k", CAMERA_NAV / "oa" / "sci_fixed2k.py")
        source = (O2 / "render" / "vendor" / "published_nvdiffrast_capture.py").read_text(encoding="utf-8")
        if source.count(fixed.ANCHOR) != 1:
            raise RuntimeError("renderer anchor changed")
        module = work / "nvdiffrast_capture_fixed2k.py"
        module.write_text(source.replace(fixed.ANCHOR, fixed.PATCH + fixed.ANCHOR), encoding="utf-8")
        if fixed.USDA.count("/root/o2/") != 1:
            raise RuntimeError("sci_fixed2k layer no longer names one /root/o2 sublayer")
        scene = work / "space_supported_fixed2k.usda"
        scene.write_text(fixed.USDA.replace("/root/o2/", f"{O2}/"), encoding="utf-8")
        if str(O2) not in sys.path:
            sys.path.insert(0, str(O2))
        from render.cached_raster import CachedRaster, reinhard

        self.constants = frozen_constants()
        self.reinhard, self.gain = reinhard, float(gain)
        cwd = os.getcwd()
        os.chdir(O2 / "scene")                     # his relative texture paths
        try:
            self.raster = CachedRaster(scene, module, device=device)
            extracted = sys.modules["retained_nvdr"].extract(scene)    # same traversal: same instance order
        finally:
            os.chdir(cwd)
        if len(extracted["instances"]) != self.raster.scene_info["instances"]:
            raise RuntimeError("instance lists differ between the renderer and the label extraction")
        self.lut, self.labels_used = instance_families(extracted["instances"])
        self.dome = fixed.DOME if dome is None else float(dome)
        self.raster.renderer.dome_radiance = self.dome
        self.lights = [light["prim"] for light in self.raster.renderer.lights]
        self.meta = {"scene_layer": str(scene), "renderer_module": str(module), "o2": str(O2), "gain": self.gain,
                     "dome": self.dome, "unit_scale": self.constants["unit_scale"], "lights": self.lights,
                     "instances": int(len(self.lut)), "labels": self.labels_used,
                     "extract_s": self.raster.extract_s, "upload_shadow_s": self.raster.upload_shadow_s}
        del extracted

    def render(self, row: dict) -> tuple[np.ndarray, np.ndarray, dict]:
        K = row["intrinsics"]
        _, result, timing = self.raster.capture(row, K["width"], K["height"], physical_camera={"focal_length_mm": FOCAL_MM})
        rgb = self.reinhard(result["HdrColor"], self.constants["unit_scale"] * self.gain)
        instance = result["instance_id"]
        ids = np.zeros(instance.shape, dtype=np.uint8)
        covered = instance >= 0
        ids[covered] = self.lut[instance[covered]]
        return rgb, ids, {"capture_wall_s": timing["capture_wall_s"], "camera_validation": result["camera_validation"]}
