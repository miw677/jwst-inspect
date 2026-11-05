#!/usr/bin/env python
"""Run the Autonomous team's scripted inspection controller against the published scene's zones and record the downstream smoke.

Adapted from the frozen Group 3 sources, copied rather than imported because a frozen tree may not be imported:
  /data/groups/autonomous/jwst_inspect/autonomous/src/free_flyer_env.py  (FreeFlyerConfig, _fib_sphere, FreeFlyerVecEnv)
  /data/groups/autonomous/jwst_inspect/autonomous/src/scripted_policy.py (ScriptedInspector, rollout)
Their sha256 at copy time is held in ADAPTED_FROM and written into every report, next to the sha256 measured at run
time when the frozen files are readable. The dynamics, controller gains and the coverage maths are unchanged; what
changed is that the configuration is a dataclass filled from CLI flags, the keep-out, standoff and corridor radii
come from the scene's zone spheres, the rollout keeps per-episode metrics, and an abort can be injected at a chosen
step to prove the abort boundary fires. The environment runs in target-centred coordinates, so a position of zero
is the centre of the target's world bounding box, not the scene origin.

Host program: numpy only at import time; pxr is imported inside the zone reader so the module stays importable
where the scene reader is not needed.
"""

from __future__ import annotations

import argparse
import dataclasses
import datetime as dt
import getpass
import hashlib
import json
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

REPORT_SCHEMA = "downstream_smoke_records_v1"
ADAPTED_FROM = (
    {"path": "/data/groups/autonomous/jwst_inspect/autonomous/src/free_flyer_env.py", "sha256_at_copy": "dda41cf47bc7d676582a34e030b50687ef15571baac3e164ffa19b28b8b08e76"},
    {"path": "/data/groups/autonomous/jwst_inspect/autonomous/src/scripted_policy.py", "sha256_at_copy": "9f05130d9a6e48f731c60ea679dfcb5f8e63c4ed87941079bcf40e932ff81b41"},
)


@dataclass
class EpisodeConfig:
    """Free-flyer dynamics, safety geometry and controller gains; defaults are the frozen Group 3 defaults, radii come from the scene."""

    dt: float = 0.1
    mass: float = 12.0
    inertia: float = 0.8
    max_thrust: float = 0.5
    max_torque: float = 0.05
    keepout_m: float = 8.0
    standoff_m: float = 15.0
    standoff_band_m: float = 3.0
    abort_m: float = 6.0
    max_range_m: float = 40.0
    vel_limit_mps: float = 0.5
    episode_len: int = 2400
    n_patches: int = 64
    cover_fov_deg: float = 40.0
    latency_steps: int = 1
    sensor_noise: float = 0.0
    w_cover: float = 10.0
    w_standoff: float = 0.5
    w_fuel: float = 0.05
    w_safety: float = 50.0
    script_kp: float = 0.3
    script_kd: float = 2.0
    script_lat_cycles: float = 0.5
    script_vel_frac: float = 0.6


def fib_sphere(n: int) -> np.ndarray:
    """n approximately-uniform unit vectors on a sphere (target viewpoint patches)."""
    i = np.arange(n) + 0.5
    phi = np.arccos(1 - 2 * i / n)
    theta = np.pi * (1 + 5**0.5) * i
    return np.stack([np.cos(theta) * np.sin(phi), np.sin(theta) * np.sin(phi), np.cos(phi)], 1)


class InspectorEnv:
    """Minimal vectorised zero-g env (reset/step) in target-centred coordinates; obs_dim=13, act_dim=6."""

    def __init__(self, num_envs: int = 1, cfg: EpisodeConfig | None = None, seed: int = 0) -> None:
        self.cfg = cfg if cfg is not None else EpisodeConfig()
        self.n = int(num_envs)
        self.rng = np.random.default_rng(seed)
        self.patches = fib_sphere(self.cfg.n_patches)
        self.obs_dim, self.act_dim = 13, 6
        self.resets = np.zeros(self.n, int)
        self._alloc()
        self.reset()

    def _alloc(self) -> None:
        n = self.n
        self.pos = np.zeros((n, 3))
        self.vel = np.zeros((n, 3))
        self.ang = np.zeros((n, 3))
        self.cover = np.zeros((n, self.cfg.n_patches), bool)
        self.t = np.zeros(n, int)
        self._act_buf = [np.zeros((n, 6)) for _ in range(max(1, self.cfg.latency_steps))]

    def reset(self, mask: np.ndarray | None = None) -> np.ndarray:
        c = self.cfg
        idx = np.arange(self.n) if mask is None else np.where(mask)[0]
        for i in idx:
            # spawn on the standoff shell, within the approach corridor, at rest-ish
            r = c.standoff_m + self.rng.uniform(-c.standoff_band_m, c.standoff_band_m)
            d = self.rng.normal(size=3)
            d /= np.linalg.norm(d) + 1e-9
            self.pos[i] = d * r
            self.vel[i] = self.rng.normal(scale=0.02, size=3)
            self.ang[i] = 0.0
            self.cover[i] = False
            self.t[i] = 0
        return self._obs()

    def _dist(self) -> np.ndarray:
        return np.linalg.norm(self.pos, axis=1)

    def _update_coverage(self) -> np.ndarray:
        # a patch is seen when the inspector is within the standoff band and its line of sight to the target
        # centre aligns with the patch normal within the FOV; the normal points outward, so seen means view ~ -normal
        view = -self.pos / (np.linalg.norm(self.pos, axis=1, keepdims=True) + 1e-9)
        cosang = -(view @ self.patches.T)
        thresh = np.cos(np.radians(self.cfg.cover_fov_deg))
        near = (np.abs(self._dist() - self.cfg.standoff_m) < self.cfg.standoff_band_m * 1.5)[:, None]
        newly = (cosang > thresh) & near
        gained = (newly & ~self.cover).sum(1)
        self.cover |= newly
        return gained

    def _obs(self) -> np.ndarray:
        c = self.cfg
        d = self._dist()
        cov_frac = self.cover.mean(1)
        standoff_err = (d - c.standoff_m) / c.standoff_m
        speed = np.linalg.norm(self.vel, axis=1)
        obs = np.concatenate(
            [self.pos / c.max_range_m, self.vel / c.vel_limit_mps, self.ang, standoff_err[:, None], cov_frac[:, None], (speed / c.vel_limit_mps)[:, None], (d / c.max_range_m)[:, None]],
            axis=1,
        ).astype(np.float32)
        if c.sensor_noise > 0:
            obs = obs + self.rng.normal(scale=c.sensor_noise, size=obs.shape).astype(np.float32)
        return obs

    def step(self, action: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict[str, np.ndarray]]:
        c = self.cfg
        action = np.clip(np.asarray(action, np.float32), -1, 1).reshape(self.n, 6)
        # control/comms latency: apply a delayed action
        self._act_buf.append(action.copy())
        applied = self._act_buf.pop(0)
        force = applied[:, :3] * c.max_thrust
        tau = applied[:, 3:] * c.max_torque
        self.vel += (force / c.mass) * c.dt
        self.pos += self.vel * c.dt
        self.ang += (tau / c.inertia) * c.dt
        self.t += 1

        d = self._dist()
        speed = np.linalg.norm(self.vel, axis=1)
        gained = self._update_coverage()
        standoff_err = np.abs(d - c.standoff_m)
        fuel = np.abs(applied).sum(1)

        in_keepout = d < c.keepout_m
        abort = (d < c.abort_m) | (d > c.max_range_m) | (speed > c.vel_limit_mps * 2.0)
        vel_viol = speed > c.vel_limit_mps

        reward = (
            c.w_cover * gained - c.w_standoff * standoff_err - c.w_fuel * fuel - c.w_safety * (in_keepout | abort).astype(np.float32) - 0.5 * vel_viol.astype(np.float32)
        ).astype(np.float32)

        timeout = self.t >= c.episode_len
        done = abort | timeout
        info = {
            "coverage": self.cover.mean(1).copy(),
            "standoff_err": standoff_err.copy(),
            "in_keepout": in_keepout.copy(),
            "abort": abort.copy(),
            "speed": speed.copy(),
            "timeout": timeout.copy(),
            "distance": d.copy(),
        }
        obs = self._obs()
        if done.any():
            self.resets += done.astype(int)
            self.reset(mask=done)
        return obs, reward, done, info


class ScriptedInspector:
    """PD station-keeping plus a slow orbit on full state: a known-safe expert whose commanded speed is capped below the limit."""

    def __init__(self, cfg: EpisodeConfig) -> None:
        self.cfg = cfg
        self.kp = cfg.script_kp
        self.kd = cfg.script_kd
        self.lat_cycles = cfg.script_lat_cycles
        self.vel_frac = cfg.script_vel_frac

    def act(self, env: InspectorEnv) -> np.ndarray:
        """Desired velocity toward a reference point sweeping the standoff sphere, capped, tracked by a force command, pushed outward near the keep-out shell."""
        c = self.cfg
        pos, vel, t = env.pos, env.vel, env.t.astype(np.float64)
        d = np.linalg.norm(pos, axis=1, keepdims=True) + 1e-9
        radial = pos / d
        w = self.vel_frac * c.vel_limit_mps * c.dt / c.standoff_m
        az = w * t
        frac = np.clip(t / max(1, c.episode_len), 0.0, 1.0)
        elev = (np.pi / 2.0) * np.sin(2.0 * np.pi * self.lat_cycles * frac)
        ref = np.stack([np.cos(elev) * np.cos(az), np.cos(elev) * np.sin(az), np.sin(elev)], 1)
        target_pos = ref * c.standoff_m
        des_vel = self.kp * (target_pos - pos)
        sp = np.linalg.norm(des_vel, axis=1, keepdims=True) + 1e-9
        cap = self.vel_frac * c.vel_limit_mps
        des_vel = np.where(sp > cap, des_vel * cap / sp, des_vel)
        too_close = d[:, 0] < c.keepout_m * 1.3
        des_vel[too_close] = radial[too_close] * (0.5 * c.vel_limit_mps)
        cmd = self.kd * (des_vel - vel)
        force = np.clip(cmd / c.max_thrust, -1, 1)
        return np.concatenate([force, np.zeros((env.n, 3), np.float32)], axis=1).astype(np.float32)


def rollout(
    env: InspectorEnv,
    policy: ScriptedInspector,
    steps: int,
    *,
    abort_inject_step: int = 0,
    abort_inject_env: int = 0,
    abort_inject_depth: float = 0.5,
    trace_every: int = 100,
    coverage_min: float = 0.0,
) -> list[dict[str, Any]]:
    """Run every env for `steps` steps and return one metrics record per env, with an optional injected abort on one env."""
    c = env.cfg
    n = env.n
    if steps < 1:
        raise ValueError(f"steps must be positive, got {steps}")
    if abort_inject_step < 0 or abort_inject_step > steps:
        raise ValueError(f"abort_inject_step must be in [0, steps={steps}], got {abort_inject_step}")
    if abort_inject_step and not (0 <= abort_inject_env < n):
        raise ValueError(f"abort_inject_env must index one of {n} envs, got {abort_inject_env}")
    if abort_inject_step and not (0.0 < abort_inject_depth < 1.0):
        raise ValueError(f"abort_inject_depth must be in (0, 1) so the teleport lands strictly inside the abort boundary, got {abort_inject_depth}")
    keepout_entries = np.zeros(n, int)
    standoff_abs_err = np.zeros(n)
    counted_steps = np.zeros(n, int)
    max_speed = np.zeros(n)
    coverage_max = np.zeros(n)
    abort_steps: list[list[int]] = [[] for _ in range(n)]
    traces: list[list[dict[str, Any]]] = [[] for _ in range(n)]
    injected_distance_m: float | None = None
    started = time.perf_counter()
    for step in range(1, steps + 1):
        injected_now = abort_inject_step == step
        if injected_now:
            radial = env.pos[abort_inject_env] / (np.linalg.norm(env.pos[abort_inject_env]) + 1e-9)
            env.pos[abort_inject_env] = radial * c.abort_m * abort_inject_depth
            injected_distance_m = float(np.linalg.norm(env.pos[abort_inject_env]))
        action = policy.act(env)
        _, _, _, info = env.step(action)
        counted = np.ones(n, bool)
        if injected_now:
            counted[abort_inject_env] = False
            if not bool(info["abort"][abort_inject_env]):
                raise RuntimeError(
                    f"injected abort did not fire: step={step} env={abort_inject_env} distance_m={float(info['distance'][abort_inject_env]):.3f} abort_m={c.abort_m:.3f}"
                )
        keepout_entries += (info["in_keepout"] & counted).astype(int)
        standoff_abs_err += np.where(counted, info["standoff_err"], 0.0)
        counted_steps += counted.astype(int)
        max_speed = np.maximum(max_speed, info["speed"])
        coverage_max = np.maximum(coverage_max, info["coverage"])
        for index in np.where(info["abort"])[0]:
            abort_steps[int(index)].append(step)
        if step % trace_every == 0 or step == steps:
            for index in range(n):
                traces[index].append(
                    {"step": step, "distance_m": float(info["distance"][index]), "speed_mps": float(info["speed"][index]), "coverage": float(info["coverage"][index]), "in_keepout": bool(info["in_keepout"][index])}
                )
            print(
                f"[EPISODE step] step={step}/{steps} distance_m={float(info['distance'].mean()):.3f} speed_mps={float(info['speed'].max()):.4f} "
                f"coverage={float(info['coverage'].mean()):.4f} keepout_entries={int(keepout_entries.sum())} aborts={sum(len(a) for a in abort_steps)} elapsed_s={time.perf_counter() - started:.2f}",
                flush=True,
            )
    records: list[dict[str, Any]] = []
    for index in range(n):
        expected_aborts = [abort_inject_step] if abort_inject_step and index == abort_inject_env else []
        fired = abort_steps[index]
        abort_correct = fired == expected_aborts
        coverage_final = float(info["coverage"][index])
        record = {
            "episode_index": index,
            "steps": steps,
            "keepout_entries": int(keepout_entries[index]),
            "keepout_entries_exclude_injected_step": bool(abort_inject_step and index == abort_inject_env),
            "standoff_mae_fraction": float(standoff_abs_err[index] / counted_steps[index] / c.standoff_m) if counted_steps[index] else None,
            "max_speed_mps": float(max_speed[index]),
            "vel_limit_mps": float(c.vel_limit_mps),
            "coverage_fraction": float(coverage_max[index]),
            "coverage_fraction_final": coverage_final,
            "coverage_min": float(coverage_min),
            "abort_injected_step": abort_inject_step if (abort_inject_step and index == abort_inject_env) else None,
            "abort_injected_distance_m": injected_distance_m if (abort_inject_step and index == abort_inject_env) else None,
            "abort_fired_step": fired[0] if fired else None,
            "abort_steps": fired,
            "abort_correct": bool(abort_correct),
            "resets": int(env.resets[index]),
            "trace": traces[index],
        }
        record["pass"] = bool(record["keepout_entries"] == 0 and record["max_speed_mps"] <= c.vel_limit_mps and abort_correct and record["coverage_fraction"] >= coverage_min)
        records.append(record)
    return records


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(1 << 20):
            digest.update(chunk)
    return digest.hexdigest()


def read_zones(
    scene: Path,
    *,
    zones_scope: str,
    keepout_prim: str,
    standoff_prim: str,
    corridor_prim: str,
    world_prim: str,
    centre_exclude: tuple[str, ...],
    relative_tolerance: float,
) -> dict[str, Any]:
    """Zone radii from the scene's Sphere prims (world scale applied, cross-checked against zone:derivedRadiusMeters) and the target's world AABB centre."""
    # pxr is imported here so the env and controller above stay importable without a USD runtime
    from pxr import Gf, Usd, UsdGeom

    stage = Usd.Stage.Open(str(scene))
    if stage is None:
        raise FileNotFoundError(f"stage did not open: {scene}")
    zones: dict[str, Any] = {}
    for role, prim_name in (("keepout", keepout_prim), ("standoff", standoff_prim), ("corridor", corridor_prim)):
        path = f"{zones_scope}/{prim_name}"
        prim = stage.GetPrimAtPath(path)
        if not prim or not prim.IsA(UsdGeom.Sphere):
            raise ValueError(f"zone {role} expected a UsdGeom.Sphere at {path}; found {'nothing' if not prim else prim.GetTypeName()}")
        sphere = UsdGeom.Sphere(prim)
        authored = float(sphere.GetRadiusAttr().Get())
        transform = UsdGeom.Xformable(prim).ComputeLocalToWorldTransform(Usd.TimeCode.Default())
        scales = [transform.GetRow3(i).GetLength() for i in range(3)]
        if max(scales) - min(scales) > relative_tolerance * max(scales):
            raise ValueError(f"zone {role} at {path} has a non-uniform world scale {scales}; a sphere radius is undefined under it")
        world_radius = authored * scales[0]
        derived_attr = prim.GetAttribute("zone:derivedRadiusMeters")
        if not derived_attr or derived_attr.Get() is None:
            raise ValueError(f"zone {role} at {path} has no zone:derivedRadiusMeters to cross-check against")
        derived = float(derived_attr.Get())
        relative_error = abs(world_radius - derived) / derived
        if relative_error > relative_tolerance:
            raise ValueError(f"zone {role} at {path}: world radius {world_radius:.6f} m disagrees with zone:derivedRadiusMeters {derived:.6f} m (relative error {relative_error:.2e} > {relative_tolerance})")
        translation = transform.ExtractTranslation()
        zones[role] = {
            "prim": path,
            "radius_authored": authored,
            "world_scale": scales[0],
            "radius_m": world_radius,
            "derived_radius_m": derived,
            "relative_error": relative_error,
            "world_centre": [float(translation[i]) for i in range(3)],
        }
    root = stage.GetPrimAtPath(world_prim)
    if not root:
        raise ValueError(f"world prim {world_prim} is absent from {scene}")
    cache = UsdGeom.BBoxCache(Usd.TimeCode.Default(), [UsdGeom.Tokens.default_])
    bounds = Gf.Range3d()
    included: list[str] = []
    for child in root.GetChildren():
        if child.GetName() in centre_exclude:
            continue
        child_range = cache.ComputeWorldBound(child).ComputeAlignedRange()
        if child_range.IsEmpty():
            continue
        included.append(str(child.GetPath()))
        bounds.UnionWith(child_range)
    if bounds.IsEmpty():
        raise ValueError(f"no bounded geometry under {world_prim} outside {list(centre_exclude)}; cannot place the target centre")
    centre = bounds.GetMidpoint()
    size = bounds.GetSize()
    return {
        "keepout_m": zones["keepout"]["radius_m"],
        "standoff_m": zones["standoff"]["radius_m"],
        "corridor_m": zones["corridor"]["radius_m"],
        "target_centre": [float(centre[i]) for i in range(3)],
        "target_aabb_size_m": [float(size[i]) for i in range(3)],
        "target_aabb_prims": included,
        "centre_exclude": list(centre_exclude),
        "zone_centre_offset_m": {role: float(np.linalg.norm(np.asarray(block["world_centre"]) - np.asarray([centre[i] for i in range(3)]))) for role, block in zones.items()},
        "details": zones,
    }


def count_labelled_frames(frames_dir: Path) -> list[dict[str, Any]]:
    """Sidecars under frames_dir whose semantic segmentation .npy sits beside them, as the labelled-frame evidence."""
    frames: list[dict[str, Any]] = []
    for sidecar_path in sorted(frames_dir.glob("*.sidecar.json")):
        sidecar = json.loads(sidecar_path.read_text(encoding="utf-8"))
        buffers = sidecar.get("buffers", {})
        semantic = buffers.get("semantic_segmentation")
        if not semantic or not (frames_dir / str(semantic.get("path", ""))).is_file():
            continue
        frames.append({"view": sidecar.get("view", sidecar_path.name.removesuffix(".sidecar.json")), "buffers": sorted(buffers), "sidecar": sidecar_path.name})
    return frames


def write_json(path: Path, payload: dict[str, Any]) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    temporary.replace(path)
    return path


def adapted_from_records() -> list[dict[str, Any]]:
    records = []
    for entry in ADAPTED_FROM:
        source = Path(entry["path"])
        now = sha256_file(source) if source.is_file() else None
        records.append({"path": entry["path"], "sha256": entry["sha256_at_copy"], "sha256_now": now, "unchanged": None if now is None else now == entry["sha256_at_copy"]})
    return records


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--scene", type=Path, required=True, help="published root .usd to read zones and the target bound from")
    parser.add_argument("--zones-scope", default="/World/Zones")
    parser.add_argument("--keepout-prim", default="KeepOutShell")
    parser.add_argument("--standoff-prim", default="StandoffShell")
    parser.add_argument("--corridor-prim", default="ApproachCorridor")
    parser.add_argument("--world-prim", default="/World")
    parser.add_argument("--centre-exclude", default="Zones,Environment,Looks", help="comma-separated children of the world prim left out of the target bound")
    parser.add_argument("--zone-tolerance", type=float, default=1e-3, help="relative tolerance between the sphere radius and zone:derivedRadiusMeters")
    parser.add_argument("--episodes", type=int, default=1)
    parser.add_argument("--steps", type=int, default=None, help="steps per episode; default is the env episode length")
    parser.add_argument("--episode-len", type=int, default=EpisodeConfig.episode_len)
    parser.add_argument("--seed", type=int, default=50)
    parser.add_argument("--abort-inject-step", type=int, default=0, help="teleport episode 0 inside the abort boundary at this step and require the abort to fire; 0 disables")
    parser.add_argument("--abort-inject-depth", type=float, default=0.5, help="teleport radius as a fraction of abort_m")
    parser.add_argument("--abort-fraction", type=float, default=0.9, help="abort_m = keepout_m * fraction")
    parser.add_argument("--standoff-band-m", type=float, default=EpisodeConfig.standoff_band_m)
    parser.add_argument("--coverage-min", type=float, default=0.0, help="an episode passes only at or above this coverage fraction")
    parser.add_argument("--trace-every", type=int, default=100)
    parser.add_argument("--dt", type=float, default=EpisodeConfig.dt)
    parser.add_argument("--mass-kg", type=float, default=EpisodeConfig.mass)
    parser.add_argument("--inertia", type=float, default=EpisodeConfig.inertia)
    parser.add_argument("--max-thrust-n", type=float, default=EpisodeConfig.max_thrust)
    parser.add_argument("--max-torque-nm", type=float, default=EpisodeConfig.max_torque)
    parser.add_argument("--vel-limit-mps", type=float, default=EpisodeConfig.vel_limit_mps)
    parser.add_argument("--coverage-patches", type=int, default=EpisodeConfig.n_patches)
    parser.add_argument("--cover-fov-deg", type=float, default=EpisodeConfig.cover_fov_deg)
    parser.add_argument("--latency-steps", type=int, default=EpisodeConfig.latency_steps)
    parser.add_argument("--sensor-noise", type=float, default=EpisodeConfig.sensor_noise)
    parser.add_argument("--script-kp", type=float, default=EpisodeConfig.script_kp)
    parser.add_argument("--script-kd", type=float, default=EpisodeConfig.script_kd)
    parser.add_argument("--script-lat-cycles", type=float, default=EpisodeConfig.script_lat_cycles)
    parser.add_argument("--script-vel-frac", type=float, default=EpisodeConfig.script_vel_frac)
    parser.add_argument("--out", type=Path, default=Path("downstream_smoke_records.json"))
    parser.add_argument("--executed-by", default=getpass.getuser())
    parser.add_argument("--frames-dir", type=Path, default=None, help="capture directory whose labelled frames are counted into the record")
    parser.add_argument("--frames-required", type=int, default=10)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    started = time.perf_counter()
    exclude = tuple(part.strip() for part in str(args.centre_exclude).split(",") if part.strip())
    print(f"[EPISODE start] scene={args.scene} episodes={args.episodes} seed={args.seed} abort_inject_step={args.abort_inject_step} abort_fraction={args.abort_fraction} out={args.out}", flush=True)
    if not args.scene.is_file():
        raise FileNotFoundError(f"scene {args.scene} does not exist")
    scene_sha256 = sha256_file(args.scene)
    zones = read_zones(
        args.scene,
        zones_scope=args.zones_scope,
        keepout_prim=args.keepout_prim,
        standoff_prim=args.standoff_prim,
        corridor_prim=args.corridor_prim,
        world_prim=args.world_prim,
        centre_exclude=exclude,
        relative_tolerance=args.zone_tolerance,
    )
    print(
        f"[EPISODE step] zones keepout_m={zones['keepout_m']:.3f} standoff_m={zones['standoff_m']:.3f} corridor_m={zones['corridor_m']:.3f} "
        f"target_centre={[round(c, 3) for c in zones['target_centre']]} aabb_prims={len(zones['target_aabb_prims'])}",
        flush=True,
    )
    if not (zones["keepout_m"] < zones["standoff_m"] < zones["corridor_m"]):
        raise ValueError(f"zone order violated: keepout={zones['keepout_m']} standoff={zones['standoff_m']} corridor={zones['corridor_m']}")
    cfg = EpisodeConfig(
        dt=args.dt,
        mass=args.mass_kg,
        inertia=args.inertia,
        max_thrust=args.max_thrust_n,
        max_torque=args.max_torque_nm,
        keepout_m=zones["keepout_m"],
        standoff_m=zones["standoff_m"],
        standoff_band_m=args.standoff_band_m,
        abort_m=zones["keepout_m"] * args.abort_fraction,
        max_range_m=zones["corridor_m"],
        vel_limit_mps=args.vel_limit_mps,
        episode_len=args.episode_len,
        n_patches=args.coverage_patches,
        cover_fov_deg=args.cover_fov_deg,
        latency_steps=args.latency_steps,
        sensor_noise=args.sensor_noise,
        script_kp=args.script_kp,
        script_kd=args.script_kd,
        script_lat_cycles=args.script_lat_cycles,
        script_vel_frac=args.script_vel_frac,
    )
    steps = args.steps if args.steps is not None else cfg.episode_len
    if args.episodes < 1 or steps < 1:
        raise ValueError(f"episodes and steps must be positive, got episodes={args.episodes} steps={steps}")
    env = InspectorEnv(num_envs=args.episodes, cfg=cfg, seed=args.seed)
    policy = ScriptedInspector(cfg)
    episodes = rollout(
        env,
        policy,
        steps,
        abort_inject_step=args.abort_inject_step,
        abort_inject_env=0,
        abort_inject_depth=args.abort_inject_depth,
        trace_every=args.trace_every,
        coverage_min=args.coverage_min,
    )
    for record in episodes:
        print(
            f"[EPISODE step] episode={record['episode_index']} pass={record['pass']} keepout_entries={record['keepout_entries']} max_speed_mps={record['max_speed_mps']:.4f} "
            f"standoff_mae_fraction={record['standoff_mae_fraction']:.4f} coverage={record['coverage_fraction']:.4f} abort_injected={record['abort_injected_step']} abort_fired={record['abort_fired_step']} abort_correct={record['abort_correct']}",
            flush=True,
        )
    frames = count_labelled_frames(args.frames_dir) if args.frames_dir is not None else []
    frames_ok = args.frames_dir is None or len(frames) >= args.frames_required
    all_pass = all(record["pass"] for record in episodes)
    report = {
        "schema": REPORT_SCHEMA,
        "executed_by": args.executed_by,
        "executed_at_utc": dt.datetime.now(dt.UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "scene": str(args.scene),
        "scene_sha256": scene_sha256,
        "benchmark_labelled_frames": len(frames),
        "frames_dir": None if args.frames_dir is None else str(args.frames_dir),
        "frames_required": args.frames_required,
        "frames_sufficient": None if args.frames_dir is None else frames_ok,
        "frames": frames,
        "autonomous_scripted_episodes": len(episodes),
        "episodes_passed": sum(1 for record in episodes if record["pass"]),
        "all_episodes_pass": all_pass,
        "episodes": episodes,
        "zones": zones,
        "adapted_from": adapted_from_records(),
        "config": dataclasses.asdict(cfg) | {"steps": steps, "seed": args.seed, "episodes": args.episodes, "abort_inject_step": args.abort_inject_step, "abort_inject_depth": args.abort_inject_depth, "abort_fraction": args.abort_fraction, "coverage_min": args.coverage_min},
        "cli": vars(args) | {"scene": str(args.scene), "out": str(args.out), "frames_dir": None if args.frames_dir is None else str(args.frames_dir)},
        "pass": bool(all_pass and frames_ok),
        "slots": {"benchmark_team_record": None, "autonomous_team_record": None},
        "elapsed_s": time.perf_counter() - started,
    }
    write_json(args.out, report)
    status = "MEASURED" if report["pass"] else "FAILED"
    print(
        f"[EPISODE done] status={status} episodes={len(episodes)} episodes_passed={report['episodes_passed']} labelled_frames={len(frames)} frames_required={args.frames_required} "
        f"report={args.out} elapsed_s={report['elapsed_s']:.2f}",
        flush=True,
    )
    return 0 if report["pass"] else 1


if __name__ == "__main__":
    sys.exit(main())
