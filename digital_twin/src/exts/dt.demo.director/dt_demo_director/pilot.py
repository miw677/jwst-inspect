"""Live Maneuver branch: a session-layer rigid body carrying the calibrated mass and inertia, the same geometry asset, and the reference pose at arm time; thrusters and wheel couples act through the PhysX force API, the reference replay stays visible as a ghost, and history is view-only playback of recorded states."""
from __future__ import annotations

import json
import math
import os
import time
from pathlib import Path

import carb
import numpy as np
import omni.physx
import omni.timeline
import omni.usd
from pxr import Gf, PhysxSchema, Sdf, Usd, UsdGeom, UsdPhysics


def knob(name: str, default: str) -> str:
    return os.environ.get(name, default)


CALIBRATION_DIR = Path(knob("DT_CALIBRATION_DIR", str(Path(__file__).resolve().parents[4] / "data" / "calibration")))
MAX_FORCE_N = float(knob("DT_PILOT_MAX_FORCE_N", "50"))
MAX_TORQUE_NM = float(knob("DT_PILOT_MAX_TORQUE_NM", "5"))
MAX_RATE_DEG_S = float(knob("DT_PILOT_MAX_RATE_DEG_S", "0.5"))
RATE_GAIN = float(knob("DT_PILOT_RATE_GAIN_NM_PER_RAD_S", "15000"))
PILOT_ROOT = "/Demo/Pilot"


class Pilot:
    """State of one armed maneuver branch."""

    def __init__(self, director, craft: str) -> None:
        self.d = director
        self.craft = craft
        self.path = f"{PILOT_ROOT}/{craft}"
        self.timeline = omni.timeline.get_timeline_interface()
        self.calibration = json.loads((CALIBRATION_DIR / f"mission_frames_{craft.lower()}.json").read_text(encoding="utf-8"))
        self.mass = float(self.calibration["mass_kg"])
        self.inertia = np.asarray(self.calibration["inertia_kg_m2"], dtype=np.float64).reshape(3, 3)
        self.view = None
        self.body_view = None
        self.burn = None
        self.rate_target = np.zeros(3)
        self.delta_v = 0.0
        self.wheel_momentum = np.zeros(3)
        self.history: list[dict] = []
        self.checkpoint = None
        self.armed_at = time.time()
        self.physics_time_s = 0.0
        self.playback = None
        self.last = {}
        self._prev_pose = None
        self._step_sub = None
        self._step_index = 0
        self.history_stride = int(knob("DT_PILOT_HISTORY_STRIDE_STEPS", "2"))
        self._poses: list = []
        self.rate_window = int(knob("DT_PILOT_RATE_WINDOW_STEPS", "4"))
        self._v = np.zeros(3)
        self._w_deg = np.zeros(3)

    # ------------------------------------------------------------------ arming
    def arm(self) -> dict:
        stage = omni.usd.get_context().get_stage()
        state = stage.GetPrimAtPath(f"/World/Spacecraft/{self.craft}/State")
        if not state:
            raise ValueError(f"no state root for {self.craft}")
        code = Usd.TimeCode(self.timeline.get_current_time() * self.d.tcps)
        pose = UsdGeom.Xformable(state).ComputeLocalToWorldTransform(code)
        quat = pose.ExtractRotationQuat()
        translation = pose.ExtractTranslation()
        alignment = stage.GetPrimAtPath(f"/World/Spacecraft/{self.craft}/State/GeometryAlignment")
        asset = stage.GetPrimAtPath(f"/World/Spacecraft/{self.craft}/State/GeometryAlignment/Asset")
        references = asset.GetMetadata("references") if asset else None
        eigenvalues, eigenvectors = np.linalg.eigh(self.inertia)
        if np.linalg.det(eigenvectors) < 0:
            eigenvectors[:, 2] *= -1.0
        # principal axes as columns of eigenvectors: a row-vector Gf matrix holds them as rows
        rotation = Gf.Matrix3d(*[float(v) for v in eigenvectors.T.flatten()])
        principal = Gf.Matrix4d(rotation, Gf.Vec3d(0.0, 0.0, 0.0)).ExtractRotationQuat()
        with Usd.EditContext(stage, stage.GetSessionLayer()):
            root = UsdGeom.Xform.Define(stage, self.path)
            root.GetPrim().CreateAttribute("demo:owner", Sdf.ValueTypeNames.String).Set("dt.demo.director Live Maneuver branch; session layer only")
            xf = UsdGeom.Xformable(root.GetPrim())
            xf.ClearXformOpOrder()
            xf.AddTranslateOp(UsdGeom.XformOp.PrecisionDouble).Set(translation)
            xf.AddOrientOp(UsdGeom.XformOp.PrecisionDouble).Set(quat)
            align = UsdGeom.Xform.Define(stage, f"{self.path}/GeometryAlignment")
            src_xf = UsdGeom.Xformable(alignment)
            for op in src_xf.GetOrderedXformOps():
                value = op.Get()
                if op.GetOpType() == UsdGeom.XformOp.TypeOrient:
                    align.AddOrientOp(UsdGeom.XformOp.PrecisionDouble).Set(value)
                elif op.GetOpType() == UsdGeom.XformOp.TypeTranslate:
                    align.AddTranslateOp(UsdGeom.XformOp.PrecisionDouble).Set(value)
            pilot_asset = stage.DefinePrim(f"{self.path}/GeometryAlignment/Asset", "Xform")
            if references:
                for ref in references.GetAddedOrExplicitItems():
                    pilot_asset.GetReferences().AddReference(ref.assetPath, ref.primPath)
            else:
                # true-scale scenes reference the whole GeometryAlignment subtree from the flight stage; the Asset prim's own
                # references live inside that referenced layer, so the branch references the same subtree instead
                alignment_refs = alignment.GetMetadata("references") if alignment else None
                if alignment_refs:
                    for ref in alignment_refs.GetAddedOrExplicitItems():
                        align.GetPrim().GetReferences().AddReference(ref.assetPath, ref.primPath)
                    stage.RemovePrim(f"{self.path}/GeometryAlignment/Asset")
            for child in ("Environment", "PhysicsScene"):
                composed = stage.GetPrimAtPath(f"{self.path}/GeometryAlignment/Asset/{child}")
                if composed and composed.IsActive():
                    composed.SetActive(False)
            body = root.GetPrim()
            rb = UsdPhysics.RigidBodyAPI.Apply(body)
            rb.CreateRigidBodyEnabledAttr(True)
            rb.CreateKinematicEnabledAttr(False)
            rb.CreateVelocityAttr(Gf.Vec3f(0, 0, 0))
            rb.CreateAngularVelocityAttr(Gf.Vec3f(0, 0, 0))
            mass = UsdPhysics.MassAPI.Apply(body)
            mass.CreateMassAttr(self.mass)
            mass.CreateCenterOfMassAttr(Gf.Vec3f(0, 0, 0))
            mass.CreateDiagonalInertiaAttr(Gf.Vec3f(*[float(v) for v in eigenvalues]))
            mass.CreatePrincipalAxesAttr(Gf.Quatf(principal))
            px = PhysxSchema.PhysxRigidBodyAPI.Apply(body)
            px.CreateLinearDampingAttr(0.0)
            px.CreateAngularDampingAttr(0.0)
            px.CreateSleepThresholdAttr(0.0)
            px.CreateStabilizationThresholdAttr(0.0)
            px.CreateEnableGyroscopicForcesAttr(True)
            px.CreateRetainAccelerationsAttr(False)
            loads = PhysxSchema.PhysxForceAPI.Apply(body)
            loads.CreateModeAttr("force")
            loads.CreateWorldFrameEnabledAttr(False)
            loads.CreateForceAttr(Gf.Vec3f(0, 0, 0))
            loads.CreateTorqueAttr(Gf.Vec3f(0, 0, 0))
            loads.CreateForceEnabledAttr(True)
            # the reference stays as a translucent ghost so the divergence is visible
            UsdGeom.Imageable(state).CreatePurposeAttr().Set(UsdGeom.Tokens.guide)
            # the asset carries a collider per mesh and the branch spawns exactly on the ghost: contacts would kick it
            self._collision_overrides = []
            for root_path in (self.path, f"/World/Spacecraft/{self.craft}/State"):
                for prim in Usd.PrimRange(stage.GetPrimAtPath(root_path)):
                    if prim.HasAPI(UsdPhysics.CollisionAPI):
                        UsdPhysics.CollisionAPI(prim).GetCollisionEnabledAttr().Set(False)
                        self._collision_overrides.append(str(prim.GetPath()))
        self.d.mode = "Live Maneuver"
        self.d.playing = False
        self._step_sub = omni.physx.get_physx_interface().subscribe_physics_step_events(self._on_physics_step)
        self.timeline.play()
        self.checkpoint = self._snapshot(label="armed")
        carb.log_warn(f"[dt.demo.director] pilot armed {self.craft} mass={self.mass:.1f} kg inertia_eig={eigenvalues.round(1).tolist()} colliders_disabled={len(self._collision_overrides)} at epoch {self.d._tdb_string_from_jd(self.d.jd)}")
        return self.state()

    def _prim(self):
        return omni.usd.get_context().get_stage().GetPrimAtPath(self.path)

    def _pose(self):
        """Pose from the physics engine while it runs (the USD attributes lag or hold the authored value), else from USD."""
        result = omni.physx.get_physx_interface().get_rigidbody_transformation(self.path) if self.timeline.is_playing() else None
        if isinstance(result, dict) and result.get("ret_val"):
            x, y, z, w = (float(v) for v in result["rotation"])
            return np.array([float(v) for v in result["position"]]), Gf.Quatd(w, Gf.Vec3d(x, y, z))
        prim = self._prim()
        m = UsdGeom.Xformable(prim).ComputeLocalToWorldTransform(Usd.TimeCode.Default())
        return np.array(m.ExtractTranslation()), m.ExtractRotationQuat()

    def _rotation_matrix(self) -> np.ndarray:
        """R_IB of the pilot body from the engine pose: columns are the body axes in the world frame."""
        _, q = self._pose()
        w, (x, y, z) = q.GetReal(), q.GetImaginary()
        return np.array([
            [1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
            [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
            [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)],
        ])

    def _velocities(self):
        """Linear and angular rates from consecutive engine poses, kept by tick; zero until two poses exist."""
        return np.array(self._v, dtype=np.float64), np.array(self._w_deg, dtype=np.float64)

    def _update_rates(self, dt_s: float) -> None:
        """Rates over a short window of engine poses: the engine advances every few update ticks, so a one-tick difference alternates between a value and zero."""
        p, q = self._pose()
        self._poses.append((p, q, dt_s))
        if len(self._poses) > self.rate_window:
            self._poses.pop(0)
        if len(self._poses) >= 2:
            p0, q0, _ = self._poses[0]
            span = sum(row[2] for row in self._poses[1:])
            if span > 0.0:
                self._v = (p - p0) / span
                dq = q * q0.GetInverse()
                dq.Normalize()
                w = max(-1.0, min(1.0, dq.GetReal()))
                angle = 2.0 * math.acos(w)
                axis = np.array(dq.GetImaginary())
                norm = np.linalg.norm(axis)
                self._w_deg = np.degrees(angle / span) * (axis / norm) if norm > 1e-12 and angle > 1e-12 else np.zeros(3)
        self._prev_pose = (p, q)

    def _snapshot(self, label: str) -> dict:
        p, q = self._pose()
        v, w = self._velocities()
        return {"label": label, "t_s": self.physics_time_s, "position_m": p.tolist(), "orient_wxyz": [q.GetReal(), *q.GetImaginary()], "velocity_m_s": v.tolist(), "angular_velocity_deg_s": w.tolist(), "delta_v_m_s": self.delta_v, "wheel_momentum_nms": self.wheel_momentum.tolist(), "epoch_tdb": self.d._tdb_string_from_jd(self.d.jd)}

    # ------------------------------------------------------------------ commands
    def thrust(self, frame: str, direction, newtons: float, seconds: float) -> dict:
        direction = np.asarray(direction, dtype=np.float64)
        if np.linalg.norm(direction) == 0.0:
            raise ValueError("thrust direction must be nonzero")
        if newtons > MAX_FORCE_N:
            raise ValueError(f"requested {newtons} N exceeds the clamp {MAX_FORCE_N} N; refused, not saturated")
        if frame not in ("body", "inertial"):
            raise ValueError("frame must be body or inertial")
        self.burn = {"frame": frame, "direction": (direction / np.linalg.norm(direction)).tolist(), "newtons": float(newtons), "until_s": self.physics_time_s + float(seconds), "started_s": self.physics_time_s}
        return self.state()

    def attitude(self, delta_w_deg_s) -> dict:
        target = np.asarray(delta_w_deg_s, dtype=np.float64)
        if np.linalg.norm(target) > MAX_RATE_DEG_S:
            raise ValueError(f"requested rate {np.linalg.norm(target):.3f} deg/s exceeds the clamp {MAX_RATE_DEG_S} deg/s; refused")
        self.rate_target = target
        return self.state()

    def cancel(self) -> dict:
        self.burn = None
        self.rate_target = np.zeros(3)
        self._set_loads(np.zeros(3), np.zeros(3))
        return self.state()

    def _set_loads(self, force_body: np.ndarray, torque_body: np.ndarray, world_frame: bool = False) -> None:
        prim = self._prim()
        if not prim:
            return
        loads = PhysxSchema.PhysxForceAPI(prim)
        stage = omni.usd.get_context().get_stage()
        with Usd.EditContext(stage, stage.GetSessionLayer()):
            loads.GetWorldFrameEnabledAttr().Set(bool(world_frame))
            loads.GetForceAttr().Set(Gf.Vec3f(*[float(v) for v in force_body]))
            loads.GetTorqueAttr().Set(Gf.Vec3f(*[float(v) for v in torque_body]))

    def tick(self, dt_s: float) -> None:
        """Presentation tick: history playback only; the physics-step callback owns loads, clock, and rates."""
        if self.playback is not None:
            self._tick_playback(dt_s)

    def _on_physics_step(self, dt_s: float) -> None:
        """Runs once per engine step before the solver: apply this step's loads, advance the physics clock, read rates."""
        if self.playback is not None or not self.timeline.is_playing():
            return
        try:
            self.physics_time_s += dt_s
            self._update_rates(dt_s)
            force = np.zeros(3)
            world = False
            if self.burn is not None:
                if self.physics_time_s <= self.burn["until_s"]:
                    force = np.asarray(self.burn["direction"]) * self.burn["newtons"]
                    world = self.burn["frame"] == "inertial"
                    self.delta_v += self.burn["newtons"] / self.mass * dt_s
                else:
                    self.burn = None
            _, w_deg = self._velocities()
            r_ib = self._rotation_matrix()
            w_body = r_ib.T @ w_deg
            rate_error = np.radians(self.rate_target - w_body)
            torque_body = np.clip(RATE_GAIN * rate_error, -MAX_TORQUE_NM, MAX_TORQUE_NM)
            if not np.any(self.rate_target) and np.linalg.norm(w_body) < 1e-5:
                torque_body = np.zeros(3)
            self.wheel_momentum = self.wheel_momentum - torque_body * dt_s
            force_world = force if world else r_ib @ force
            torque_world = r_ib @ torque_body
            self._set_loads(force_world, torque_world, world_frame=True)
            if self._step_index % self.history_stride == 0:
                snap = self._snapshot(label="step")
                snap["torque_body_nm"] = torque_body.tolist()
                snap["force_body_n"] = (force if not world else (r_ib.T @ force)).tolist()
                snap["force_world_n"] = force_world.tolist()
                self.history.append(snap)
                self.last = snap
            self._step_index += 1
        except Exception as exc:
            self.d.last_error = f"pilot step: {type(exc).__name__}: {exc}"
            carb.log_error(f"[dt.demo.director] pilot step failed: {exc}")

    # ------------------------------------------------------------------ history, checkpoint, release
    def start_history(self, seconds: float) -> dict:
        if len(self.history) < 2:
            raise ValueError("no recorded history yet")
        self.timeline.pause()
        self._set_loads(np.zeros(3), np.zeros(3))
        self.playback = {"t": 0.0, "duration_s": float(seconds), "frames": len(self.history)}
        self.d.mode = "Recorded History"
        return self.state()

    def _tick_playback(self, dt_s: float) -> None:
        pb = self.playback
        pb["t"] += dt_s
        fraction = min(pb["t"] / pb["duration_s"], 1.0)
        index = int(round((1.0 - fraction) * (len(self.history) - 1)))
        snap = self.history[index]
        stage = omni.usd.get_context().get_stage()
        with Usd.EditContext(stage, stage.GetSessionLayer()):
            xf = UsdGeom.Xformable(self._prim())
            ops = {op.GetOpType(): op for op in xf.GetOrderedXformOps()}
            ops[UsdGeom.XformOp.TypeTranslate].Set(Gf.Vec3d(*snap["position_m"]))
            w, x, y, z = snap["orient_wxyz"]
            ops[UsdGeom.XformOp.TypeOrient].Set(Gf.Quatd(w, Gf.Vec3d(x, y, z)))
        pb["index"] = index
        if fraction >= 1.0:
            self.playback = None

    def pose_from_history(self, path: Path, fraction: float) -> dict:
        """View-only: place the branch at the recorded state nearest the given fraction of a saved history, physics paused."""
        if not hasattr(self, "_loaded_history") or self._loaded_history_path != str(path):
            self._loaded_history = json.loads(Path(path).read_text(encoding="utf-8"))["frames"]
            self._loaded_history_path = str(path)
        frames = self._loaded_history
        if not frames:
            raise ValueError("saved history has no frames")
        self.playback = None
        self.timeline.pause()
        index = int(round(max(0.0, min(1.0, fraction)) * (len(frames) - 1)))
        snap = frames[index]
        stage = omni.usd.get_context().get_stage()
        with Usd.EditContext(stage, stage.GetSessionLayer()):
            xf = UsdGeom.Xformable(self._prim())
            ops = {op.GetOpType(): op for op in xf.GetOrderedXformOps()}
            ops[UsdGeom.XformOp.TypeTranslate].Set(Gf.Vec3d(*snap["position_m"]))
            w, x, y, z = snap["orient_wxyz"]
            ops[UsdGeom.XformOp.TypeOrient].Set(Gf.Quatd(w, Gf.Vec3d(x, y, z)))
        self.d.mode = "Recorded History"
        return {"index": index, "frames": len(frames), "t_s": snap.get("t_s"), "delta_v_m_s": snap.get("delta_v_m_s"), "speed_m_s": float(np.linalg.norm(snap.get("velocity_m_s", [0, 0, 0]))), "angular_velocity_deg_s": snap.get("angular_velocity_deg_s"), "wheel_momentum_nms": snap.get("wheel_momentum_nms"), "position_m": snap["position_m"]}

    def restore(self) -> dict:
        if self.checkpoint is None:
            raise ValueError("no checkpoint")
        self.playback = None
        self.timeline.stop()
        stage = omni.usd.get_context().get_stage()
        snap = self.checkpoint
        with Usd.EditContext(stage, stage.GetSessionLayer()):
            prim = self._prim()
            xf = UsdGeom.Xformable(prim)
            ops = {op.GetOpType(): op for op in xf.GetOrderedXformOps()}
            ops[UsdGeom.XformOp.TypeTranslate].Set(Gf.Vec3d(*snap["position_m"]))
            w, x, y, z = snap["orient_wxyz"]
            ops[UsdGeom.XformOp.TypeOrient].Set(Gf.Quatd(w, Gf.Vec3d(x, y, z)))
            rb = UsdPhysics.RigidBodyAPI(prim)
            rb.GetVelocityAttr().Set(Gf.Vec3f(*snap["velocity_m_s"]))
            rb.GetAngularVelocityAttr().Set(Gf.Vec3f(*snap["angular_velocity_deg_s"]))
        self.burn = None
        self.rate_target = np.zeros(3)
        self.delta_v = 0.0
        self.wheel_momentum = np.zeros(3)
        self.history = []
        self.physics_time_s = 0.0
        self._prev_pose = None
        self._poses = []
        self._v = np.zeros(3)
        self._w_deg = np.zeros(3)
        self._set_loads(np.zeros(3), np.zeros(3))
        self.d.mode = "Live Maneuver"
        self.timeline.play()
        return self.state()

    def release(self) -> dict:
        self.playback = None
        self._step_sub = None
        self.timeline.stop()
        stage = omni.usd.get_context().get_stage()
        session = stage.GetSessionLayer()
        with Usd.EditContext(stage, session):
            state = stage.GetPrimAtPath(f"/World/Spacecraft/{self.craft}/State")
            if state:
                UsdGeom.Imageable(state).CreatePurposeAttr().Set(UsdGeom.Tokens.default_)
            for path in getattr(self, "_collision_overrides", []):
                if path.startswith(f"/World/Spacecraft/{self.craft}"):
                    prim = stage.GetPrimAtPath(path)
                    if prim:
                        UsdPhysics.CollisionAPI(prim).GetCollisionEnabledAttr().Clear()
            # the branch lives only in the session layer, so removing it there removes it entirely
            stage.RemovePrim(self.path)
            if stage.GetPrimAtPath(PILOT_ROOT) and not stage.GetPrimAtPath(PILOT_ROOT).GetChildren():
                stage.RemovePrim(PILOT_ROOT)
        self.d.mode = "Epoch Inspection" if self.d.samples <= 1 else "Reference Replay"
        self.d.pilot = None
        return {"released": True, "craft": self.craft, "history_frames": len(self.history), "delta_v_m_s": self.delta_v}

    def pointing_error_deg(self) -> float:
        stage = omni.usd.get_context().get_stage()
        ref = stage.GetPrimAtPath(f"/World/Spacecraft/{self.craft}/State")
        code = Usd.TimeCode(self.timeline.get_current_time() * self.d.tcps)
        z_ref = np.array(UsdGeom.Xformable(ref).ComputeLocalToWorldTransform(code).TransformDir(Gf.Vec3d(0, 0, 1)))
        z_pilot = np.array(UsdGeom.Xformable(self._prim()).ComputeLocalToWorldTransform(Usd.TimeCode.Default()).TransformDir(Gf.Vec3d(0, 0, 1)))
        return float(math.degrees(math.acos(max(-1.0, min(1.0, float(np.dot(z_ref / np.linalg.norm(z_ref), z_pilot / np.linalg.norm(z_pilot))))))))

    def state(self) -> dict:
        p, q = self._pose()
        v, w = self._velocities()
        return {"craft": self.craft, "path": self.path, "mode": self.d.mode, "physics_playing": self.timeline.is_playing(), "physics_time_s": self.physics_time_s, "mass_kg": self.mass, "position_m": p.tolist(), "velocity_m_s": v.tolist(), "speed_m_s": float(np.linalg.norm(v)), "angular_velocity_deg_s": w.tolist(), "delta_v_m_s": self.delta_v, "wheel_momentum_nms": self.wheel_momentum.tolist(), "pointing_error_deg": self.pointing_error_deg() if self._prim() else None, "burn": self.burn, "rate_target_deg_s": self.rate_target.tolist(), "history_frames": len(self.history), "playback": self.playback, "checkpoint": self.checkpoint["label"] if self.checkpoint else None, "clamps": {"max_force_n": MAX_FORCE_N, "max_torque_nm": MAX_TORQUE_NM, "max_rate_deg_s": MAX_RATE_DEG_S}, "semantics": "thrust and wheel couples act through PhysxForceAPI on a session-layer rigid body; the reference replay is the guide-purpose ghost; history is view-only playback of recorded states, never negative physics steps"}


def command(d, params: dict) -> dict:
    """Dispatch one pilot action; arming requires a close stage with the focus craft."""
    action = str(params.get("action") or "state")
    if action == "arm":
        if d.kind not in ("close", "truescale") or not d.focus or d.focus not in d.crafts:
            raise ValueError("pilot mode needs an open flight or true-scale stage with a spacecraft focus")
        if d.kind == "truescale" and getattr(d, "dynamics", None) is not None and d.dynamics.enabled:
            raise ValueError("switch forward dynamics off before arming the PhysX pilot; the two branches would both own the craft")
        if d.pilot is not None:
            return d.pilot.state()
        d.pilot = Pilot(d, d.focus)
        try:
            return d.pilot.arm()
        except Exception:
            d.pilot = None
            raise
    if d.pilot is None:
        if action == "state":
            return {"armed": False}
        raise ValueError("pilot is not armed; send action=arm first")
    if action == "state":
        return d.pilot.state()
    if action == "thrust":
        return d.pilot.thrust(str(params.get("frame") or "body"), params.get("direction") or [1, 0, 0], float(params.get("newtons") or 0.0), float(params.get("seconds") or 0.0))
    if action == "attitude":
        return d.pilot.attitude(params.get("delta_w_deg_s") or [0, 0, 0])
    if action == "cancel":
        return d.pilot.cancel()
    if action == "checkpoint":
        d.pilot.checkpoint = d.pilot._snapshot(label=str(params.get("label") or "checkpoint"))
        return d.pilot.state()
    if action == "history":
        return d.pilot.start_history(float(params.get("seconds") or 4.0))
    if action == "restore":
        return d.pilot.restore()
    if action == "release":
        return d.pilot.release()
    if action == "export_history":
        path = Path(str(params.get("path") or ""))
        if not path.parent.is_dir():
            raise ValueError(f"export directory missing: {path.parent}")
        payload = {"craft": d.pilot.craft, "epoch_tdb": d._tdb_string_from_jd(d.jd), "mass_kg": d.pilot.mass, "clamps": d.pilot.state()["clamps"], "frames": d.pilot.history, "checkpoint": d.pilot.checkpoint}
        tmp = path.with_suffix(".tmp")
        tmp.write_text(json.dumps(payload, default=str))
        tmp.replace(path)
        return {"exported": str(path), "frames": len(d.pilot.history)}
    if action == "pose_from_history":
        return d.pilot.pose_from_history(Path(str(params["path"])), float(params.get("fraction", 0.0)))
    raise ValueError(f"unknown pilot action {action!r}")
