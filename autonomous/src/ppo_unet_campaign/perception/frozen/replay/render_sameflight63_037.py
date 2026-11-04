"""Graphics-only frozen-flight pairs; no collision cooking or body simulation."""
import argparse
import hashlib
import importlib.util
import json
import math
import os
from pathlib import Path
import sys
import time
from appearance_state_008 import snapshot


def sha(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def load_file(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def persist(path, value):
    pending = path.with_suffix(path.suffix + ".pending")
    pending.write_text(json.dumps(value, indent=2, allow_nan=False), encoding="utf-8")
    pending.replace(path)


def diagnostic(value):
    if isinstance(value, dict):
        return {key: diagnostic(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [diagnostic(item) for item in value]
    if isinstance(value, float) and not math.isfinite(value):
        return str(value)
    return value


def disable_replay_physics(stage):
    from pxr import Usd, UsdPhysics
    paths = {"collision": [], "rigid_body": [], "joint": []}
    with Usd.EditContext(stage, stage.GetSessionLayer()):
        for prim in stage.Traverse():
            path = str(prim.GetPath())
            if prim.HasAPI(UsdPhysics.CollisionAPI):
                UsdPhysics.CollisionAPI(prim).CreateCollisionEnabledAttr(False)
                paths["collision"].append(path)
            if prim.HasAPI(UsdPhysics.RigidBodyAPI):
                UsdPhysics.RigidBodyAPI(prim).CreateRigidBodyEnabledAttr(False)
                paths["rigid_body"].append(path)
            if prim.IsA(UsdPhysics.Joint):
                UsdPhysics.Joint(prim).CreateJointEnabledAttr(False)
                paths["joint"].append(path)
    return {"scope": "Owned USD session layer only; no xform, mesh, camera, material or visibility changes",
            "disabled_counts": {name: len(values) for name, values in paths.items()},
            "disabled_paths_sha256": hashlib.sha256(json.dumps(paths, sort_keys=True).encode()).hexdigest(),
            "disabled_paths": paths}


def main():
    parser = argparse.ArgumentParser()
    for key in ("poses", "output", "scene", "spec", "native-source", "live-helper", "canonical-source"):
        parser.add_argument("--" + key, type=Path, required=True)
    parser.add_argument("--frames", type=int, default=int(os.getenv("PAIR_FRAMES", "12")))
    parser.add_argument("--fast-renderer", choices=("RealTimePathTracing",), default=os.getenv("PAIR_FAST_RENDERER", "RealTimePathTracing"))
    parser.add_argument("--reference-renderer", choices=("PathTracing",), default=os.getenv("PAIR_REFERENCE_RENDERER", "PathTracing"))
    parser.add_argument("--pt-spp", type=int, default=int(os.getenv("PAIR_PT_SPP", "128")))
    parser.add_argument("--acquisition-steps", type=int, default=int(os.getenv("PAIR_ACQUISITION_STEPS", "4")))
    parser.add_argument("--rt-subframes", type=int, default=int(os.getenv("PAIR_RT_SUBFRAMES", "4")))
    parser.add_argument("--aa-mode", type=int, default=int(os.getenv("PAIR_AA_MODE", "4")))
    parser.add_argument("--repeat-pairs", type=int, default=int(os.getenv("PAIR_REPEAT_PAIRS", "2")))
    parser.add_argument("--startup-updates", type=int, default=int(os.getenv("PAIR_STARTUP_UPDATES", "8")))
    parser.add_argument("--graph-warmup-steps", type=int, default=int(os.getenv("PAIR_GRAPH_WARMUP_STEPS", "8")))
    parser.add_argument("--stage-max-updates", type=int, default=int(os.getenv("PAIR_STAGE_MAX_UPDATES", "2000")))
    parser.add_argument("--pt-max-bounces", type=int, default=int(os.getenv("PAIR_PT_MAX_BOUNCES", "8")))
    parser.add_argument("--evaluation-gate", type=Path, required=True)
    parser.add_argument("--evaluation-gate-sha256", required=True)
    args = parser.parse_args()
    from case_eval_gate_sameflight037 import verify
    verify(args, "render")
    if args.output.exists():
        raise FileExistsError(args.output)
    poses = json.loads(args.poses.read_text())
    if poses.get("dataset_role") != "descriptive_same_flight" or not 1 <= args.frames <= len(poses["pairs"]):
        raise ValueError("Explicit frozen descriptive showcase poses and valid bounded frame count required")
    if min(args.pt_spp, args.acquisition_steps, args.rt_subframes) < 1 or args.repeat_pairs < 0:
        raise ValueError("Render settings must be positive; repeats nonnegative")
    args.output.mkdir(parents=True)
    sys.path.insert(0, str(args.native_source.resolve()))
    sys.path.insert(0, str((args.canonical_source / "autonomous/src/jwst_code").resolve()))
    helper = load_file("recorded_live_capture_helpers", args.live_helper)
    from isaacsim import SimulationApp

    app = SimulationApp({"headless": True, "renderer": args.fast_renderer, "multi_gpu": False})
    started = time.monotonic()
    manifest = {"schema": "unet-frozen-flight-pairs-v1", "completed": False, "dataset_role": "descriptive_same_flight",
                "claim_scope": "Perception on frozen PPO poses; no closed-loop or physical transfer claim",
                "metric": "renderer_fidelity_gap", "not_r2p": "Fast and reference arms are path tracers; no rasterization claim",
                "pose_manifest_sha256": sha(args.poses), "script_sha256": sha(__file__),
                "scene_sha256": sha(args.scene), "spec_sha256": sha(args.spec),
                "live_helper_sha256": sha(args.live_helper), "checkpoint_sha256": poses["checkpoint_sha256"],
                "requested_arms": {"rt": args.fast_renderer, "pt": args.reference_renderer}, "arms": {},
                "known_legacy_alias": {"requested": "RaytracedLighting", "effective": "RealTimePathTracing",
                                       "evidence": "preserved campaign smoke 002 diagnostic_rt.json; camera gate passed"},
                "rt_is_verified_rasterization": False, "physics_execution": "Collision, rigid-body and joint enable flags disabled in owned session layer before playback; exact frozen poses; no time integration during pairs",
                "frames": [], "requested_frames": args.frames, "repeated_pairs": args.repeat_pairs}
    persist(args.output / "render-manifest.json", manifest)

    def progress(phase, **details):
        event = {"phase": phase, "wall_s": time.monotonic() - started, **details}
        manifest["last_progress"] = event
        persist(args.output / "render-manifest.json", diagnostic(manifest))
        print(json.dumps(event), flush=True)

    try:
        import numpy as np
        from PIL import Image
        from pxr import Gf, Usd, UsdGeom
        import carb
        import omni.replicator.core as rep
        import omni.timeline
        import native_scene
        from isaacsim.core.utils.stage import is_stage_loading
        from interface.group2.component_gt import ComponentSemanticLayer, write_component_gt

        native_scene.SCENE = args.scene.resolve()
        native_scene.SPEC = args.spec.resolve()
        first = poses["pairs"][0]
        state = first["body_state"]
        progress("stage_compose_begin")
        stage, spec, translate, orient, _ = native_scene.compose(app, args.output, state["actual_position_m"], state["actual_quaternion_wxyz"])
        progress("stage_compose_complete")
        progress("disable_replay_physics_begin")
        manifest["graphics_only_session"] = disable_replay_physics(stage)
        progress("disable_replay_physics_complete", counts=manifest["graphics_only_session"]["disabled_counts"])
        light_keys = ("condition_id", "main_intensity", "main_rotation", "opposing_intensity", "opposing_rotation", "dome_intensity")
        light = {key: first["lighting"][key] for key in light_keys}
        lighting = helper.configure_lighting(stage, light)
        camera, mount = native_scene.mount_camera(stage, spec)
        k = first["intrinsics"]
        resolution = (k["width"], k["height"])
        settings = carb.settings.get_settings()
        settings.set_bool("/renderer/multiGpu/enabled", False)
        settings.set_bool("/omni/replicator/captureOnPlay", False)
        settings.set_int("/rtx/post/aa/op", args.aa_mode)
        with Usd.EditContext(stage, stage.GetSessionLayer()):
            expanded = 0
            while True:
                instances = [p for p in stage.Traverse() if p.IsInstance()]
                if not instances:
                    break
                for prim in instances:
                    prim.SetInstanceable(False)
                    expanded += 1
        progress("semantic_layer_begin")
        manifest["graphics_only_session_after_instance_expansion"] = disable_replay_physics(stage)
        semantic_layer = ComponentSemanticLayer(stage, "/World")
        progress("semantic_layer_complete")
        product = rep.create.render_product(str(camera.GetPath()), resolution)
        rgb = rep.AnnotatorRegistry.get_annotator("rgb")
        params = rep.AnnotatorRegistry.get_annotator("CameraParams")
        semantic = rep.AnnotatorRegistry.get_annotator("semantic_segmentation", init_params={"colorize": True})
        for annotator in (rgb, params, semantic):
            annotator.attach([product])
        timeline = omni.timeline.get_timeline_interface()
        progress("timeline_stop_commit_begin")
        timeline.stop()
        timeline.commit()
        progress("timeline_stop_commit_complete")
        progress("startup_updates_begin", updates=args.startup_updates)
        for index in range(args.startup_updates):
            app.update()
            progress("startup_update", update=index + 1, updates=args.startup_updates)
        progress("startup_updates_complete")
        stage_updates = 0
        while is_stage_loading() and stage_updates < args.stage_max_updates:
            app.update()
            stage_updates += 1
            progress("stage_dependency_update", update=stage_updates)
        if is_stage_loading():
            raise RuntimeError("Stage dependencies did not finish loading within the bounded startup updates")
        product.hydra_texture.set_updates_enabled(True)
        rep.orchestrator.set_capture_on_play(False)
        progress("timeline_play_commit_begin")
        timeline.play()
        timeline.commit()
        progress("timeline_play_commit_complete", timeline_s=timeline.get_current_time(), playing=timeline.is_playing())
        graph_time_before = timeline.get_current_time()
        for index in range(args.graph_warmup_steps):
            progress("graph_warmup_step_begin", step=index + 1, steps=args.graph_warmup_steps)
            rep.orchestrator.step(rt_subframes=args.rt_subframes, delta_time=0., pause_timeline=False, wait_for_render=True)
            print(json.dumps({"phase": "graph_warmup", "step": index + 1, "steps": args.graph_warmup_steps,
                              "timeline_s": timeline.get_current_time(), "playing": timeline.is_playing()}), flush=True)
        graph_parameters = helper.serial(params.get_data())
        manifest["startup"] = {"stage_loading_updates": stage_updates, "graph_warmup_steps": args.graph_warmup_steps,
                               "timeline_before_s": graph_time_before, "timeline_after_s": timeline.get_current_time(),
                               "timeline_playing": timeline.is_playing(), "camera_parameters_after_warmup": graph_parameters}
        persist(args.output / "render-manifest.json", diagnostic(manifest))
        if timeline.get_current_time() != graph_time_before or not timeline.is_playing():
            raise RuntimeError("Zero-time graph startup advanced or paused the timeline")
        settings_keys = ("/rtx/rendermode", "/rtx/post/aa/op", "/rtx/post/dlss/execMode",
                         "/rtx/pathtracing/spp", "/rtx/pathtracing/totalSpp", "/rtx/pathtracing/maxBounces",
                         "/rtx/pathtracing/optixDenoiser/enabled", "/rtx/post/tonemap", "/rtx/post/histogram")
        fast_pathtracing_settings = {key: settings.get(key) for key in (
            "/rtx/pathtracing/spp", "/rtx/pathtracing/totalSpp", "/rtx/pathtracing/maxBounces",
            "/rtx/pathtracing/optixDenoiser/enabled")}
        manifest.update(resolution=list(resolution), lighting=lighting, mount=mount,
                        native_scene_sha256=sha(native_scene.__file__),
                        component_gt_sha256=sha(Path(sys.modules["interface.group2.component_gt"].__file__)),
                        instances_expanded_in_session=expanded,
                        temporal_history_policy="Camera pose or renderer changes trigger renderer accumulation reset; explicit fixed acquisition steps retained; repeated poses reverse arm order",
                        acquisition_steps=args.acquisition_steps, rt_subframes=args.rt_subframes,
                        PT_denoiser=False, pt_spp=args.pt_spp,
                        fast_pathtracing_settings_restored_each_fast_arm=fast_pathtracing_settings)
        selected = poses["pairs"][:args.frames]
        work = [(row, 0) for row in selected] + [(row, 1) for row in selected[:args.repeat_pairs]]
        for sequence, (row, repetition) in enumerate(work):
            if row["intrinsics"] != k or {key: row["lighting"][key] for key in light_keys} != light:
                raise ValueError("Flight camera or lighting changed; separate capture configuration required")
            frame_dir = args.output / f"capture_{row['capture_index']:06d}_repeat{repetition}"
            frame_dir.mkdir()
            state = row["body_state"]
            native_scene.set_pose(translate, orient, state["actual_position_m"], state["actual_quaternion_wxyz"])
            # Author the recorded world camera matrix directly in double precision.
            # Preserve the frozen body and calibration; compensate only hierarchy rounding.
            desired_world = np.eye(4, dtype=np.float64)
            desired_world[:3, :3] = np.asarray(row["camera_to_world_rotation"], dtype=np.float64).T
            desired_world[3, :3] = np.asarray(row["camera_position_m"], dtype=np.float64)
            original_world = np.asarray(UsdGeom.Xformable(camera).ComputeLocalToWorldTransform(Usd.TimeCode.Default()), dtype=np.float64)
            correction = float(np.max(np.abs(original_world - desired_world)))
            if correction > 1e-4:
                raise RuntimeError("Recorded body/mount and camera pose disagree beyond existing view tolerance")
            parent_world = np.asarray(UsdGeom.Xformable(camera.GetPrim().GetParent()).ComputeLocalToWorldTransform(Usd.TimeCode.Default()), dtype=np.float64)
            local_matrix = desired_world @ np.linalg.inv(parent_world)
            with Usd.EditContext(stage, stage.GetSessionLayer()):
                UsdGeom.Xformable(camera).MakeMatrixXform().Set(Gf.Matrix4d(*local_matrix.reshape(-1).tolist()))
            authored_world = np.asarray(UsdGeom.Xformable(camera).ComputeLocalToWorldTransform(Usd.TimeCode.Default()), dtype=np.float64)
            if float(np.max(np.abs(authored_world - desired_world))) > 1e-10:
                raise RuntimeError("Double-precision recorded camera matrix did not round trip")
            manifest["camera_pose_authoring"] = {"method": "recorded_camera_world_matrix_double_precision_compensates_parent_rounding",
                "body_pose_unchanged": True, "recorded_camera_pose_unchanged": True,
                "existing_camera_validation_tolerances_unchanged": True, "last_hierarchy_rounding_correction_max": correction}
            transform_before = np.asarray(UsdGeom.Xformable(camera).ComputeLocalToWorldTransform(Usd.TimeCode.Default())).tolist()
            time_before = timeline.get_current_time()
            order = ("rt", "pt") if (row["capture_index"] + repetition) % 2 == 0 else ("pt", "rt")
            entry = {"pair_id": row["pair_id"], "capture_index": row["capture_index"], "repetition": repetition,
                     "sim_time_s": row["sim_time_s"], "source_sidecar_sha256": row["source_sidecar_sha256"],
                     "body_state": state, "camera_position_m": row["camera_position_m"],
                     "camera_to_world_rotation": row["camera_to_world_rotation"], "intrinsics": k,
                     "order": list(order), "arms": {}}
            for arm in order:
                arm_started = time.monotonic()
                mode = args.fast_renderer if arm == "rt" else args.reference_renderer
                settings.set("/rtx/rendermode", mode)
                if arm == "rt":
                    for key, value in fast_pathtracing_settings.items():
                        settings.set(key, value)
                if arm == "pt":
                    settings.set_int("/rtx/pathtracing/spp", args.pt_spp)
                    settings.set_int("/rtx/pathtracing/totalSpp", args.pt_spp)
                    settings.set_int("/rtx/pathtracing/maxBounces", args.pt_max_bounces)
                    settings.set_bool("/rtx/pathtracing/optixDenoiser/enabled", False)
                for acquisition_index in range(args.acquisition_steps):
                    progress("arm_acquisition_step_begin", pair_id=row["pair_id"], repetition=repetition,
                             arm=arm, step=acquisition_index + 1, steps=args.acquisition_steps)
                    rep.orchestrator.step(rt_subframes=args.rt_subframes, delta_time=0., pause_timeline=False, wait_for_render=True)
                if timeline.get_current_time() != time_before or not timeline.is_playing():
                    raise RuntimeError("Paired replay advanced or paused the zero-time playing timeline")
                if np.asarray(UsdGeom.Xformable(camera).ComputeLocalToWorldTransform(Usd.TimeCode.Default())).tolist() != transform_before:
                    raise RuntimeError("Paired replay changed the camera transform")
                camera_params = helper.serial(params.get_data())
                with np.errstate(divide="ignore", invalid="ignore"):
                    validation = helper.validate_camera_parameters(camera_params, np.asarray(row["camera_position_m"]), np.asarray(row["camera_to_world_rotation"]), k)
                persist(frame_dir / f"diagnostic_{arm}.json", diagnostic({
                    "pair_id": row["pair_id"], "requested_renderer": mode, "effective_renderer": settings.get("/rtx/rendermode"),
                    "camera_parameters": camera_params, "camera_validation": validation,
                    "expected_position_m": row["camera_position_m"], "expected_camera_to_world_rotation": row["camera_to_world_rotation"],
                    "expected_intrinsics": k, "camera_transform_usd": transform_before,
                    "timeline_before_s": time_before, "timeline_after_s": timeline.get_current_time(), "timeline_playing": timeline.is_playing(),
                    "RGB_shape": list(np.asarray(rgb.get_data()).shape),
                    "settings": {key: helper.serial(settings.get(key)) for key in settings_keys}}))
                if not validation["passed"] or settings.get("/rtx/rendermode") != mode:
                    raise RuntimeError("Effective renderer or exact recorded camera calibration differs")
                effective_mode = settings.get("/rtx/rendermode")
                if arm in manifest["arms"] and manifest["arms"][arm] != effective_mode:
                    raise RuntimeError("Effective renderer changed across the frozen paired set")
                manifest["arms"][arm] = effective_mode
                pixels = np.asarray(rgb.get_data()).copy()
                if pixels.shape[:2] != (resolution[1], resolution[0]) or pixels.dtype != np.uint8 or pixels.shape[2] < 3:
                    raise RuntimeError("Malformed renderer RGB")
                image_path = frame_dir / f"rgb_{arm}.png"
                Image.fromarray(np.ascontiguousarray(pixels[..., :3])).save(image_path)
                nonblack = float(np.mean(np.any(pixels[..., :3] != 0, axis=2)))
                if nonblack == 0:
                    raise RuntimeError("Blank renderer RGB")
                entry["arms"][arm] = {"renderer": effective_mode, "requested_renderer": mode, "rgb": image_path.relative_to(args.output).as_posix(),
                    "rgb_sha256": sha(image_path), "nonblack_fraction": nonblack, "camera_validation": validation,
                    "camera_parameters": camera_params, "settings": {key: helper.serial(settings.get(key)) for key in settings_keys},
                    "wall_s": time.monotonic() - arm_started}
                snapshot(stage, settings, args.output / f"state-pairing-{row['capture_index']:06d}-repeat{repetition}-{arm}.json", {"capture_index":row["capture_index"],"arm":arm,"camera_validation":validation})
                if arm == "rt":
                    gt_dir = frame_dir / "gt_shared"
                    gt_dir.mkdir()
                    data = semantic.get_data()
                    gt = write_component_gt(gt_dir, data["data"], data["info"]["idToLabels"], frame_id=row["capture_index"], resolution=resolution)
                    if not sum(v for name, v in gt["visible_pixel_count"].items() if name not in ("background", "inspector")):
                        raise RuntimeError("No labelled target pixels; semantic coverage smoke failed")
                    entry["shared_GT"] = {
                        "semantic_gt_renderer": args.fast_renderer,
                        "alignment": "Both arm CameraParams passed frozen-pose/K validation; same stage, camera transform and simulation time",
                        "files": {name: {"path": path.relative_to(args.output).as_posix(), "sha256": sha(path)} for name, path in gt["files"].items()},
                        "visible_pixel_count": gt["visible_pixel_count"], "ignore_pixel_count": gt["ignore_pixel_count"]}
            persist(frame_dir / "pair.json", entry)
            manifest["frames"].append(entry)
            manifest["wall_s"] = time.monotonic() - started
            persist(args.output / "render-manifest.json", manifest)
            print(json.dumps({"phase": "pair_complete", "pair_id": row["pair_id"], "repeat": repetition,
                              "pairs_done": len(manifest["frames"]), "pairs_total": len(work), "wall_s": manifest["wall_s"]}), flush=True)
        semantic_layer.close()
        manifest.update(completed=True, wall_s=time.monotonic() - started)
        persist(args.output / "render-manifest.json", manifest)
    except BaseException as exc:
        manifest.update(error=f"{type(exc).__name__}: {exc}", wall_s=time.monotonic() - started)
        persist(args.output / "render-manifest.json", manifest)
        raise
    finally:
        app.close()


if __name__ == "__main__":
    main()
