"""LWIR scene of a combined anomaly scene rebuilt from its sealed record: every triangle takes its CP3 patch temperature, each perforation adds its hot spot, and NVIDIA Warp traces inspector frames, the whole telescope or a radiometric map through it, with the combined run's own contrast and threshold rule."""

from __future__ import annotations

import hashlib
import json
import math
import os
from pathlib import Path

import numpy as np
import pandas as pd
import warp as wp
import yaml
from pxr import Sdf, Usd, UsdGeom

from dtlib import combined_scene as cs
from dtlib import lwir
from dtlib import lwir_sensor as ls
from dtlib import perforation as pf
from programs.anomaly_surface import MeshFaces, world_triangles

RULES = {"cell": {"leaf_temperatures": False, "unsourced_by": "max"}, "leaf": {"leaf_temperatures": True, "unsourced_by": "mean"}}  # micro-triangles at their own CP3 cell judged by the window's largest unknown fraction, or at their replaced host triangle's judged by its mean
RAYS_ACROSS = float(os.environ.get("DT_COMBINED_LWIR_RAYS_ACROSS", "4"))  # rays across a footprint's projected size inside its supersampled block
MAX_SAMPLES = int(os.environ.get("DT_COMBINED_LWIR_MAX_SAMPLES_PER_SIDE", "256"))  # a footprint that needs more is sampling-capped, never measured
DETECT_SIGMA = float(os.environ.get("DT_LWIR_DETECT_SIGMA", os.environ.get("DT_RANGE_DETECT_SIGMA", "3")))  # thermal contrast beyond this many measured NETD
SURROUND_PX = int(os.environ.get("G1_12S_CONTRAST_BAND_PX", "24"))  # surround annulus width of the noise measurement
MAP_SUPERSAMPLE = int(os.environ.get("DT_LWIR_MAP_SUPERSAMPLE", "4"))  # rays per pixel side of a radiometric map outside the site blocks
TILE_RAYS = int(os.environ.get("DT_LWIR_TILE_RAYS", "8000000"))  # rays traced per launch, bounding host memory
T_GRID = (float(os.environ.get("DT_LWIR_T_MIN_K", "2")), float(os.environ.get("DT_LWIR_T_MAX_K", "800")), int(os.environ.get("DT_LWIR_T_STEPS", "40000")))  # apparent-temperature inversion grid of the maps
PORT_TOL_K = float(os.environ.get("DT_LWIR_PORT_TOL_K", "1e-3"))  # largest apparent-temperature difference from a recorded frame that still reproduces it


def run_rule(tables: Path) -> str:
    """The LWIR rule a combined run used, read from its tables: only the leaf rule writes the replaced-host table."""
    return "leaf" if (Path(tables) / "lwir_replaced_hosts.csv").is_file() else "cell"


def recorded_boundaries(case_doc: dict, cp3_root: Path, thermal_config: Path) -> dict:
    """The bus and telescope-side boundaries a combined run recorded, refused unless they are the bracket end and prims its case names."""
    case, recorded = case_doc.get("case", "none"), case_doc.get("boundaries") or {}
    if case == "none":
        if recorded:
            raise RuntimeError(f"case none records boundaries {sorted(recorded)}")
        return {}
    if case not in ("low", "high"):
        raise RuntimeError(f"boundary case {case!r} is not low, high or none")
    bracket_path = Path(cp3_root) / "outputs/tables/bracket.csv"
    sha = hashlib.sha256(bracket_path.read_bytes()).hexdigest()
    if case_doc.get("bracket_sha256") != sha:
        raise RuntimeError(f"the run's bracket sha256 {case_doc.get('bracket_sha256')} is not the CP3 record's {sha}")
    bracket = pd.read_csv(bracket_path)
    pick = (lambda column: float(bracket[column].min())) if case == "low" else (lambda column: float(bracket[column].max()))
    columns = {"spacecraft_bus": ("bus_k", "bus_eps"), "telescope_side": ("cold_k", "cold_eps")}
    expected = {b["name"]: {"prims": b["prims"], "slot": 3 + i, "temperature_k": pick(columns[b["name"]][0]), "emittance": pick(columns[b["name"]][1])}
                for i, b in enumerate(yaml.safe_load(Path(thermal_config).read_text(encoding="utf-8"))["boundaries"])}
    if recorded != expected:
        raise RuntimeError(f"the run recorded boundaries {recorded}, its {case} bracket end gives {expected}")
    return expected


class LwirScene:
    """The healthy and damaged LWIR states of one combined scene folder, built as its run of record built them."""

    def __init__(self, scene_dir: Path, truth: dict, cp3_root: Path, thermal_config: Path, lwir_spec: Path, combined_config: Path, rule: str, run_mode: str = "full", boundaries: dict | None = None):
        self.scene_dir, self.rule = Path(scene_dir), rule
        self.boundaries = boundaries or {}
        leaf_rule, self.unsourced_by = RULES[rule]["leaf_temperatures"], RULES[rule]["unsourced_by"]
        thermal_cfg = yaml.safe_load(Path(thermal_config).read_text(encoding="utf-8"))
        membranes, copies = thermal_cfg["membranes"]["prims"], thermal_cfg["membranes"]["coated_copies"]
        self.layer_of = {prim: i + 1 for i, prim in enumerate(membranes)} | {copies[0]: 1, copies[1]: 2}
        self.unsourced_max = float(os.environ.get("DT_COMBINED_LWIR_UNSOURCED_MAX", str(yaml.safe_load(Path(combined_config).read_text(encoding="utf-8"))["lwir"]["unsourced_window_max"])))
        self.cfg = ls.LwirConfig.from_spec(lwir_spec)
        self.settings = ls.knobs()
        self.knobs = lwir.lwir_knobs(run_mode)
        tables = Path(cp3_root) / "outputs/tables"
        spot_in = pf.cp3_spot_inputs(tables)
        by_slot = sorted(self.boundaries.values(), key=lambda b: b["slot"])
        if [b["slot"] for b in by_slot] != list(range(3, 3 + len(by_slot))):
            raise RuntimeError(f"boundary slots {[b['slot'] for b in by_slot]} do not follow the three surface slots")
        # slots: Si-faced layers 1-2, VDA layers 3-5, unsourced bodies, then the boundaries
        self.eps_sun = [spot_in["si_emittance"], spot_in["vda_emittance"], 1.0, *[b["emittance"] for b in by_slot]]
        self.eps_space = [spot_in["vda_emittance"], spot_in["vda_emittance"], 1.0, *[b["emittance"] for b in by_slot]]
        patch_m = json.loads((Path(cp3_root) / "outputs/figures/layer_maps.sidecar.json").read_text(encoding="utf-8"))["patch_m"]
        self.target_stage = self._target_stage()
        stage = Usd.Stage.Open(str(self.target_stage))
        self.mpu = float(UsdGeom.GetStageMetersPerUnit(stage))
        self.up = np.eye(3)[{"X": 0, "Y": 1, "Z": 2}[str(UsdGeom.GetStageUpAxis(stage))]]
        self.cells = pf.CellTemperatures(str(self.target_stage), membranes, pd.read_parquet(tables / "reference_temperatures.parquet"), patch_m)
        if self.cells.check["patches"] != self.cells.check["table_patches"]:
            raise RuntimeError(f"the CP3 patch numbering does not reproduce: {self.cells.check}")
        self.stack_normal = np.asarray(self.cells.frame[3])
        self.records = {r["anomaly_key"]: r for r in truth["simulator_truth"]["damage_labels"]}
        self.spots = self._hot_spots()
        self.spot_of = {s["key"]: s for s in self.spots}
        self.hosts = self._replaced_hosts(stage)
        self.states = {}
        for state, spots, leaves in (("healthy", [], False), ("combined", self.spots, leaf_rule)):
            faces = self._faces(self.scene_dir / ("healthy_scene.usda" if state == "healthy" else "anomaly_scene.usda"), spots, leaves)
            self.states[state] = (faces, self._warp_mesh(faces))
            print(f"[lwir scene] state={state} rule={rule} leaf_temperatures={leaves} triangles={len(faces['tris'])} known={int(faces['known'].sum())} rise_max_k={faces['rise'].max():.4f}", flush=True)
        self.table_t = np.linspace(*T_GRID)
        self.table_l = pf.planck_band(self.table_t, self.cfg, self.settings["band_nodes"])

    def _target_stage(self) -> Path:
        """The pinned JWST stage the scene roots sublayer, read from the healthy root."""
        layer = Sdf.Layer.FindOrOpen(str(self.scene_dir / "healthy_scene.usda"))
        stages = [p for p in layer.subLayerPaths if p.endswith((".usd", ".usda", ".usdc")) and "cameras" not in p]
        if len(stages) != 1:
            raise RuntimeError(f"{self.scene_dir}/healthy_scene.usda sublayers {list(layer.subLayerPaths)}; expected one pinned stage")
        return Path(stages[0]) if Path(stages[0]).is_absolute() else (self.scene_dir / stages[0]).resolve()

    def layer_value(self, prim_path: str) -> int:
        """The CP3 layer a prim belongs to, 0 for every body outside the sunshield layer roots."""
        return next((v for root, v in self.layer_of.items() if prim_path.startswith(root + "/")), 0)

    def _hot_spots(self) -> list[dict]:
        out = []
        for key, record in self.records.items():
            if "thermal" not in record:
                continue
            profile = pd.read_csv(self.scene_dir / "thermal" / f"hot_spot_{key}.csv")
            deposit = record["footprints"]["deposit"]
            host_root = next(root for root in self.layer_of if deposit["prim"].startswith(root + "/"))
            centre = np.asarray(deposit["centroid_world_m"]) / self.mpu
            out.append({"key": key, "layer": self.layer_of[host_root], "uv": self.cells.uv(centre[None])[0], "rc_m": profile.r_m.to_numpy(), "rise_k": profile.rise_k.to_numpy(), "spot": record["thermal"]["spot"]})
        return out

    def _replaced_hosts(self, stage) -> dict:
        root_layer = Sdf.Layer.FindOrOpen(str(self.scene_dir / "anomaly_scene.usda"))
        sublayers = set(root_layer.subLayerPaths)
        hosts = {}
        for key, record in self.records.items():
            for row in (record.get("combined") or {}).get("layers") or []:
                if f"./{row['scene_file']}" not in sublayers:
                    continue
                f = cs.layer_facts(self.scene_dir / row["scene_file"])
                if f["subtree_root"] and f["host_prim"] and f["holes"].get(f["host_prim"]) and self.layer_value(f["host_prim"]):
                    host = hosts.setdefault(f["host_prim"], {"faces": MeshFaces(stage.GetPrimAtPath(f["host_prim"])), "leaves": []})
                    host["leaves"].append({"key": key, "layer": f["layer"], "subtree_root": f["subtree_root"], "hole_faces": f["holes"][f["host_prim"]]})
        return hosts

    def _faces(self, root: Path, spots: list[dict], leaves: bool) -> dict:
        stage = Usd.Stage.Open(str(root))
        xcache, tris, owners = UsdGeom.XformCache(), [], []
        for prim in stage.Traverse():
            if prim.IsA(UsdGeom.Mesh) and UsdGeom.Imageable(prim).ComputeVisibility() != UsdGeom.Tokens.invisible:
                block = world_triangles(prim, xcache)
                tris.append(block)
                owners.extend([str(prim.GetPath())] * len(block))
        tris, owner_text = np.concatenate(tris), np.asarray(owners, dtype=object).astype(str)
        layer = np.zeros(len(tris), dtype=np.int64)
        for root_path, value in self.layer_of.items():
            layer[np.char.startswith(owner_text, root_path + "/")] = value
        centroid = tris.mean(axis=1)
        temp, known = np.full(len(tris), np.nan), np.zeros(len(tris), dtype=np.int32)
        for value in range(1, max(self.layer_of.values()) + 1):
            m = layer == value
            t, found = self.cells.lookup(value, centroid[m])
            temp[m], known[m] = t, found.astype(np.int32)
        # under the leaf rule each damage micro-triangle takes the temperature of the replaced host triangle beneath it
        for host_prim, host in (self.hosts.items() if leaves else []):
            for leaf in host["leaves"]:
                m = np.char.startswith(owner_text, leaf["subtree_root"] + "/")
                host_tri = host["faces"].tri_world[np.isin(host["faces"].tri_face, leaf["hole_faces"])]
                c0 = host_tri.reshape(-1, 3).mean(axis=0)
                _, _, axes_pca = np.linalg.svd(host_tri.reshape(-1, 3) - c0, full_matrices=False)
                idx = pf.containing_triangle((centroid[m] - c0) @ axes_pca[:2].T, (host_tri - c0) @ axes_pca[:2].T)
                if np.any(idx < 0):
                    raise RuntimeError(f"{int((idx < 0).sum())} micro-triangles of {leaf['layer']} lie over no replaced host triangle of {host_prim}")
                t, found = self.cells.lookup(self.layer_value(host_prim), host_tri.mean(axis=1)[idx])
                temp[m], known[m] = t, found.astype(np.int32)
        rise = np.zeros(len(tris))
        for spot in spots:
            m = layer == spot["layer"]
            r = np.linalg.norm(self.cells.uv(centroid[m]) - spot["uv"], axis=1) * self.mpu
            rise[m] += np.interp(r, spot["rc_m"], spot["rise_k"], right=0.0)
        temp = temp + rise
        normal = np.cross(tris[:, 1] - tris[:, 0], tris[:, 2] - tris[:, 0])
        normal /= np.maximum(np.linalg.norm(normal, axis=1, keepdims=True), 1e-30)
        slot = np.where(layer == 0, 2, np.where(layer <= 2, 0, 1)).astype(np.int32)
        for boundary in self.boundaries.values():
            m = (layer == 0) & np.logical_or.reduce([np.char.startswith(owner_text, prim + "/") | (owner_text == prim) for prim in boundary["prims"]])
            temp[m], known[m], slot[m] = boundary["temperature_k"], 1, boundary["slot"]
        radiance = np.where(known == 1, pf.planck_band(np.nan_to_num(temp, nan=1.0), self.cfg, self.settings["band_nodes"]), 0.0)
        return {"tris": tris * self.mpu, "normal": normal, "slot": slot, "sunward": (normal @ -self.stack_normal > 0).astype(np.int32), "known": known, "radiance": radiance,
                "temperature": temp, "rise": rise, "layer": layer}

    @staticmethod
    def _warp_mesh(f: dict) -> tuple:
        return (wp.Mesh(points=wp.array(f["tris"].reshape(-1, 3).astype(np.float32), dtype=wp.vec3, device="cuda:0"), indices=wp.array(np.arange(len(f["tris"]) * 3, dtype=np.int32), dtype=wp.int32, device="cuda:0")),
                wp.array(f["normal"].astype(np.float32), dtype=wp.vec3, device="cuda:0"), wp.array(f["sunward"], dtype=wp.int32, device="cuda:0"), wp.array(f["slot"], dtype=wp.int32, device="cuda:0"))

    def trace(self, state: str, origins: np.ndarray, dirs: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Band radiance, first face and unknown fraction of each ray through one state, in launches of TILE_RAYS rays."""
        f, mesh = self.states[state]
        parts = [lwir.render(*mesh, self.eps_sun, self.eps_space, f["radiance"], f["known"], origins[i:i + TILE_RAYS], dirs[i:i + TILE_RAYS], self.knobs) for i in range(0, len(origins), TILE_RAYS)]
        return tuple(np.concatenate([p[j] for p in parts]) for j in range(3))

    def site_block(self, key: str, position, look_at, up, width: int, height: int, focal_m: float, pitch_m: float, range_m: float, blur_px: float, psf_px: int) -> dict:
        """Projected site, window radius, supersampling and pixel block of one damage in one camera, by the combined run's rule."""
        record = self.records[key]
        size = record["characteristic_size_m"]
        reach = max(self.spot_of[key]["spot"]["r_tenth_m"], size / 2) if key in self.spot_of else size / 2
        site = np.asarray(record["centroid_world_m"])
        col, row = pf.project(position, look_at, up, site, focal_m, pitch_m, width, height)
        forward = (np.asarray(look_at) - position) / np.linalg.norm(np.asarray(look_at) - position)
        pixel_m = range_m * pitch_m / focal_m
        radius_px = reach / pixel_m + psf_px + math.ceil(blur_px / 2) + 1
        required = max(1, math.ceil(RAYS_ACROSS * pixel_m / size))
        rows_i = np.arange(max(0, math.floor(row - radius_px)), min(height - 1, math.ceil(row + radius_px)) + 1)
        cols_i = np.arange(max(0, math.floor(col - radius_px)), min(width - 1, math.ceil(col + radius_px)) + 1)
        in_front = float((site - position) @ forward) > 0
        return {"key": key, "col": col, "row": row, "pixel_m": pixel_m, "radius_px": radius_px, "samples_required": required, "samples": min(required, MAX_SAMPLES), "rows": rows_i, "cols": cols_i,
                "in_frame": bool(in_front and 0 <= col < width and 0 <= row < height and len(rows_i) and len(cols_i)), "footprint_px": size / pixel_m}

    def sensor_frames(self, state: str, position, look_at, up, range_m: float, blocks: list[dict]) -> dict:
        """The LWIR camera's noise-free and noisy frames of one state at one pose, one ray per pixel with every listed site block supersampled, densest written last."""
        cfg = self.cfg
        origins, dirs = lwir.camera_rays(position, np.asarray(look_at) - position, up, cfg.focal_length_m, cfg.pixel_pitch_m, cfg.width, cfg.height)
        native = self.trace(state, origins, dirs)
        radiance = native[0].reshape(cfg.height, cfg.width).copy()
        unknown = native[2].reshape(cfg.height, cfg.width).copy()
        for b in sorted((b for b in blocks if b["in_frame"]), key=lambda b: b["samples"]):
            sub_o, sub_d = pf.subpixel_rays(position, look_at, up, cfg.focal_length_m, cfg.pixel_pitch_m, cfg.width, cfg.height, b["rows"], b["cols"], b["samples"])
            block = self.trace(state, sub_o, sub_d)
            radiance[np.ix_(b["rows"], b["cols"])] = block[0].reshape(len(b["rows"]), len(b["cols"]), -1).mean(axis=2)
            unknown[np.ix_(b["rows"], b["cols"])] = block[2].reshape(len(b["rows"]), len(b["cols"]), -1).mean(axis=2)
        rendered = (radiance.ravel(), native[1], unknown.ravel())
        return {"clean": ls.camera_frame(ls.LwirSensor(cfg, settings=self.settings), rendered, range_m, noise=False),
                "noisy": ls.camera_frame(ls.LwirSensor(cfg, settings=self.settings), rendered, range_m, noise=True),
                "first_face": native[1].reshape(cfg.height, cfg.width)}

    def verdict(self, frames: dict, b: dict) -> dict:
        """Contrast, measured noise, threshold and status of one site in a pair of frames, by the combined run's rule."""
        cfg = self.cfg
        yy, xx = np.ogrid[:cfg.height, :cfg.width]
        r2 = (xx - b["col"]) ** 2 + (yy - b["row"]) ** 2
        window, annulus = r2 <= b["radius_px"] ** 2, (r2 > b["radius_px"] ** 2) & (r2 <= (b["radius_px"] + SURROUND_PX) ** 2)
        delta = np.asarray(frames["combined"]["clean"]["apparent_k"]) - np.asarray(frames["healthy"]["clean"]["apparent_k"])
        peak = int(np.argmax(np.where(window, np.abs(delta), -1.0)))
        contrast = float(np.abs(delta).ravel()[peak])
        first, f_comb = frames["combined"]["first_face"], self.states["combined"][0]
        sourced = (first >= 0) & (f_comb["known"][np.clip(first, 0, None)] == 1)
        noise_pixels = sourced & annulus
        noisy, clean = np.asarray(frames["combined"]["noisy"]["apparent_k"]), np.asarray(frames["combined"]["clean"]["apparent_k"])
        noise_k = float((noisy - clean)[noise_pixels].std()) if noise_pixels.any() else float("nan")
        threshold = DETECT_SIGMA * noise_k
        unknown_window = np.asarray(frames["combined"]["clean"]["unknown_fraction"])[window]
        unsourced = float(unknown_window.max() if self.unsourced_by == "max" else unknown_window.mean())
        status = "unsourced" if unsourced > self.unsourced_max else ("sampling_capped" if b["samples"] < b["samples_required"] else "measured")
        return {"key": b["key"], "projected_px": [b["col"], b["row"]], "in_frame": b["in_frame"], "pixel_footprint_m": b["pixel_m"], "footprint_px": b["footprint_px"], "window_radius_px": b["radius_px"],
                "samples_per_side": b["samples"], "samples_required": b["samples_required"], "contrast_k": contrast, "signed_contrast_k": float(delta.ravel()[peak]), "threshold_k": threshold,
                "measured_noise_k": noise_k, "noise_pixels": int(noise_pixels.sum()), "window_unknown_mean": float(unknown_window.mean()), "window_unknown_max": float(unknown_window.max()), "status": status,
                "observable": bool(status == "measured" and np.isfinite(threshold) and contrast >= threshold),
                "window_first_face_layers": sorted({int(v) for v in f_comb["layer"][first[window][first[window] >= 0]]})}

    def inspector_view(self, key: str, view: dict) -> tuple[dict, dict]:
        """Both states of one damage's inspector view and its verdict, exactly as the combined run rendered and judged it."""
        cfg = self.cfg
        position, look_at = np.asarray(view["position"]) * self.mpu, np.asarray(view["look_at"]) * self.mpu
        b = self.site_block(key, position, look_at, self.up, cfg.width, cfg.height, cfg.focal_length_m, cfg.pixel_pitch_m, view["range_m"], cfg.defocus_blur_px(view["range_m"]), self.settings["psf_radius_px"])
        b["in_frame"] = bool(len(b["rows"]) and len(b["cols"]))
        frames = {s: self.sensor_frames(s, position, look_at, self.up, view["range_m"], [b]) for s in ("healthy", "combined")}
        return frames, self.verdict(frames, b)

    def whole_telescope_pose(self, sidecar: dict) -> dict:
        """The LWIR camera on an RGB capture's line of sight, backed off until its narrower field covers what the RGB frame covers at the look-at point."""
        c2w = np.asarray(sidecar["camera_to_world"], dtype=float)
        k, cfg = sidecar["camera_intrinsics"], self.cfg
        eye, look_at = c2w[3, :3] * self.mpu, np.asarray(sidecar["look_at"], dtype=float) * self.mpu
        rgb_range = float(np.linalg.norm(look_at - eye))
        half_rgb = np.array([k["width"] / 2 / k["fx"], k["height"] / 2 / k["fy"]])
        half_lwir = np.array([cfg.width / 2, cfg.height / 2]) * cfg.pixel_pitch_m / cfg.focal_length_m
        range_m = rgb_range * float(np.max(half_rgb / half_lwir))
        forward = (look_at - eye) / rgb_range
        return {"position": look_at - forward * range_m, "look_at": look_at, "up": c2w[1, :3], "range_m": range_m, "rgb_range_m": rgb_range, "rgb_eye": eye}

    def whole_telescope(self, sidecar: dict, keys: list[str]) -> dict:
        """The LWIR camera's view of the whole telescope along an RGB capture's line of sight, both states, every listed site supersampled and judged."""
        cfg, pose = self.cfg, self.whole_telescope_pose(sidecar)
        blocks = []
        for key in keys:
            site_range = float(np.linalg.norm(np.asarray(self.records[key]["centroid_world_m"]) - pose["position"]))
            blocks.append(self.site_block(key, pose["position"], pose["look_at"], pose["up"], cfg.width, cfg.height, cfg.focal_length_m, cfg.pixel_pitch_m, site_range,
                                          cfg.defocus_blur_px(pose["range_m"]), self.settings["psf_radius_px"]))
        frames = {s: self.sensor_frames(s, pose["position"], pose["look_at"], pose["up"], pose["range_m"], blocks) for s in ("healthy", "combined")}
        return {"pose": pose, "frames": frames, "verdicts": [self.verdict(frames, b) if b["in_frame"] else {"key": b["key"], "in_frame": False, "status": "out_of_frame", "observable": False} for b in blocks]}

    def radiometric_map(self, state: str, sidecar: dict, keys: list[str], supersample: int = MAP_SUPERSAMPLE) -> dict:
        """Noise-free apparent temperature at an RGB capture's own pose and intrinsics, no lens or array: every pixel supersampled, each listed site's block at the footprint rule."""
        c2w = np.asarray(sidecar["camera_to_world"], dtype=float)
        k = sidecar["camera_intrinsics"]
        width, height, pitch_m = int(k["width"]), int(k["height"]), 1e-5
        focal_m = float(k["fx"]) * pitch_m
        position, up = c2w[3, :3] * self.mpu, c2w[1, :3]
        look_at = position - c2w[2, :3]
        radiance, unknown, hit = np.zeros((height, width)), np.zeros((height, width)), np.zeros((height, width))
        rows_per = max(1, TILE_RAYS // (width * supersample * supersample))
        for r0 in range(0, height, rows_per):
            rows_i = np.arange(r0, min(height, r0 + rows_per))
            o, d = pf.subpixel_rays(position, look_at, up, focal_m, pitch_m, width, height, rows_i, np.arange(width), supersample)
            rad, first, unk = self.trace(state, o, d)
            radiance[rows_i] = rad.reshape(len(rows_i), width, -1).mean(axis=2)
            unknown[rows_i] = unk.reshape(len(rows_i), width, -1).mean(axis=2)
            hit[rows_i] = (first >= 0).reshape(len(rows_i), width, -1).mean(axis=2)
        blocks = [self.site_block(key, position, look_at, up, width, height, focal_m, pitch_m, float(np.linalg.norm(np.asarray(self.records[key]["centroid_world_m"]) - position)), 0.0, 1) for key in keys]
        for b in sorted((b for b in blocks if b["in_frame"] and b["samples"] > supersample), key=lambda b: b["samples"]):
            o, d = pf.subpixel_rays(position, look_at, up, focal_m, pitch_m, width, height, b["rows"], b["cols"], b["samples"])
            rad, _, unk = self.trace(state, o, d)
            radiance[np.ix_(b["rows"], b["cols"])] = rad.reshape(len(b["rows"]), len(b["cols"]), -1).mean(axis=2)
            unknown[np.ix_(b["rows"], b["cols"])] = unk.reshape(len(b["rows"]), len(b["cols"]), -1).mean(axis=2)
        return {"apparent_k": np.interp(radiance, self.table_l, self.table_t), "unknown": unknown, "hit": hit, "blocks": [{k2: v for k2, v in b.items() if k2 not in ("rows", "cols")} for b in blocks],
                "supersample": supersample, "position_m": position, "fx": float(k["fx"])}


def port_check(scene: LwirScene, lwir_dir: Path, recorded: pd.DataFrame, views: list[dict]) -> list[dict]:
    """Every recorded inspector window re-rendered and re-judged under the scene's rule, a rule reproducing its run of record only when every window does: the largest apparent-temperature difference from the recorded frames per state, and the recorded against reproduced contrast, threshold and status."""
    by_name = {(v["anomaly_key"], v["source_view"]): v for v in views if v.get("anomaly_key")}
    out = []
    for rec in recorded.to_dict(orient="records"):
        z = np.load(lwir_dir / f"lwir_{rec['key']}_{rec['view']}.npz")
        frames, got = scene.inspector_view(rec["key"], by_name[(rec["key"], rec["view"])])
        row = {"key": rec["key"], "view": rec["view"], "rule": scene.rule}
        for state in ("healthy", "combined"):
            mine, ref = np.asarray(frames[state]["clean"]["apparent_k"]), z[f"{state}_clean"]
            row[f"{state}_max_abs_k"] = float(np.nanmax(np.abs(mine - ref)))
            row[f"{state}_nan_mismatch"] = int((np.isnan(mine) != np.isnan(ref)).sum())
        for k in ("contrast_k", "threshold_k", "status", "observable"):
            row[f"{k}_recorded"], row[k] = rec[k], got[k]
        row["reproduces"] = bool(row["healthy_max_abs_k"] <= PORT_TOL_K and row["combined_max_abs_k"] <= PORT_TOL_K and row["healthy_nan_mismatch"] == 0 and row["combined_nan_mismatch"] == 0 and rec["status"] == got["status"])
        out.append(row)
        print(f"[lwir port] key={rec['key']} view={rec['view']} rule={scene.rule} healthy_max_k={row['healthy_max_abs_k']:.3g} combined_max_k={row['combined_max_abs_k']:.3g} "
              f"contrast {rec['contrast_k']:.4g} vs {got['contrast_k']:.4g} threshold {rec['threshold_k']:.4g} vs {got['threshold_k']:.4g} status {rec['status']} vs {got['status']} reproduces={row['reproduces']}", flush=True)
    return out
