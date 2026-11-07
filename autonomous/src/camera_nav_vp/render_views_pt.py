"""Path-traced science images of chosen views of Christian's scene, rendered as his fresh-view confirmation rendered
its 12 test views (render_fresh_eval016_023.py in his archive), with the team's family truth from the same stage.

Per view, two arms from one registered camera: rt, real-time path tracing with his flights' settings (64 samples,
3 bounces, denoiser), and pt, 128-sample path tracing (8 bounces, no denoiser); the same scene (his
mission_scene_flat.usdc), inspector spec, science camera (2464 x 2056) and fixed_2k lights as his 12 views, which the
first lines of --like (his FRESH12-POSES.json) supply and every row must match. The camera's world matrix is authored
from the row in double precision after the body is placed, and it must agree with the body and mount within his
tolerance (1e-4); the renderer's camera parameters must pass his validation on every arm.

Input rows (make_poses.py, e.g. poses_atlas192.jsonl): view_id, body_state, camera_position_m,
camera_to_world_rotation, intrinsics. Output per view, OUT/frames/<view_id>/: rgb_rt.png, rgb_pt.png,
component_ids.png and component_labels.json (interface.group2.component_gt.write_component_gt on the real-time arm, as
his truth was, with the semantic image and class mapping), diagnostic_<arm>.json, and frame.json last: a view with
frame.json is finished and skipped,
so a part cut by its time limit is completed by running it again. --part k/n renders every n-th view from the k-th.
Each part appends OUT/index-part<k>of<n>.jsonl and writes OUT/report-part<k>of<n>.json (seconds per view and arm,
the process's peak GPU memory from nvidia-smi).

Runs in his Isaac Sim 6.1 container (/root/isaacpy.sh); cnav_pt_views.sbatch sets up the mounts.
"""
import argparse
import hashlib
import importlib.util
import json
import os
import subprocess
import sys
import threading
import time
from pathlib import Path

LIGHT_KEYS = ("condition_id", "main_intensity", "main_rotation", "opposing_intensity", "opposing_rotation",
              "dome_intensity")
SETTINGS_KEYS = ("/rtx/rendermode", "/rtx/post/aa/op", "/rtx/pathtracing/spp", "/rtx/pathtracing/totalSpp",
                 "/rtx/pathtracing/maxBounces", "/rtx/pathtracing/optixDenoiser/enabled", "/rtx/post/tonemap")


def sha(path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def load_file(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def write_json(path: Path, value) -> None:
    pending = path.with_suffix(path.suffix + ".pending")
    pending.write_text(json.dumps(value, indent=1, default=str) + "\n", encoding="utf-8")
    pending.replace(path)


class GpuPeak(threading.Thread):
    """Peak GPU memory of this process (nvidia-smi --query-compute-apps), sampled every 2 s."""

    def __init__(self):
        super().__init__(daemon=True)
        self.pid, self.peak_mib, self.samples, self.stop = os.getpid(), 0, 0, threading.Event()

    def run(self):
        while not self.stop.is_set():
            try:
                out = subprocess.run(["nvidia-smi", "--query-compute-apps=pid,used_memory", "--format=csv,noheader,nounits"],
                                     capture_output=True, text=True, timeout=20).stdout
                for line in out.splitlines():
                    pid, used = (part.strip() for part in line.split(","))
                    if int(pid) == self.pid:
                        self.peak_mib, self.samples = max(self.peak_mib, int(used)), self.samples + 1
            except Exception:  # noqa: BLE001 - a missing sample must not stop a render
                pass
            self.stop.wait(2.0)


def load_rows(path: Path) -> list[dict]:
    """Capture rows from a jsonl (make_poses.py), or his FRESH12-POSES.json (view_id capture_<index>), so his 12
    recorded views can be re-rendered here and compared with his images."""
    text = path.read_text(encoding="utf-8")
    if path.suffix == ".json":
        rows = []
        for pair in json.loads(text)["pairs"]:
            rows.append({"view_id": f"capture_{int(pair['capture_index']):06d}", "split": "fresh12",
                         "atlas_view": pair.get("source_atlas_view"), "body_state": pair["body_state"],
                         "camera_position_m": pair["camera_position_m"],
                         "camera_to_world_rotation": pair["camera_to_world_rotation"],
                         "intrinsics": pair["intrinsics"]})
        return rows
    return [json.loads(line) for line in text.splitlines() if line.strip()]


def disable_physics(stage) -> dict:
    """His graphics-only session: collision, rigid-body and joint flags off in the session layer."""
    from pxr import Usd, UsdPhysics
    counts = {"collision": 0, "rigid_body": 0, "joint": 0}
    with Usd.EditContext(stage, stage.GetSessionLayer()):
        for prim in stage.Traverse():
            if prim.HasAPI(UsdPhysics.CollisionAPI):
                UsdPhysics.CollisionAPI(prim).CreateCollisionEnabledAttr(False)
                counts["collision"] += 1
            if prim.HasAPI(UsdPhysics.RigidBodyAPI):
                UsdPhysics.RigidBodyAPI(prim).CreateRigidBodyEnabledAttr(False)
                counts["rigid_body"] += 1
            if prim.IsA(UsdPhysics.Joint):
                UsdPhysics.Joint(prim).CreateJointEnabledAttr(False)
                counts["joint"] += 1
    return counts


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("out", type=Path)
    parser.add_argument("--poses", type=Path, required=True)
    parser.add_argument("--like", type=Path, required=True, help="his FRESH12-POSES.json: lights and camera to match")
    for key in ("scene", "spec", "native-source", "live-helper", "canonical-source"):
        parser.add_argument("--" + key, type=Path, required=True)
    parser.add_argument("--arms", default="rt,pt")
    parser.add_argument("--max-background", type=float, default=10.0,
                        help="largest mean 8-bit RGB allowed on the truth's background (his views: 0.1-0.3); above "
                             "it the fill dome, not the star map, is the visible dome and the run stops")
    parser.add_argument("--fill-dome", choices=("on", "off"), default="on",
                        help="off deactivates the fixed_2k fill dome (CampaignFixedFill) after the lights are set")
    parser.add_argument("--part", default="0/1")
    parser.add_argument("--limit", type=int, default=None, help="render only the first N views of this part (a smoke)")
    parser.add_argument("--pt-spp", type=int, default=128)
    parser.add_argument("--pt-max-bounces", type=int, default=8)
    parser.add_argument("--acquisition-steps", type=int, default=4)
    parser.add_argument("--rt-subframes", type=int, default=4)
    parser.add_argument("--aa-mode", type=int, default=4)
    parser.add_argument("--startup-updates", type=int, default=8)
    parser.add_argument("--graph-warmup-steps", type=int, default=8)
    parser.add_argument("--stage-max-updates", type=int, default=2000)
    args = parser.parse_args()
    arms = tuple(args.arms.split(","))
    if not arms or any(arm not in ("rt", "pt") for arm in arms):
        raise SystemExit("--arms takes rt, pt or both")
    truth_arm = "rt" if "rt" in arms else arms[0]          # his truth was taken on the real-time arm

    like = json.loads(args.like.read_text(encoding="utf-8"))["pairs"][0]
    light = {key: like["lighting"][key] for key in LIGHT_KEYS}
    k_like = like["intrinsics"]
    part_k, part_n = map(int, args.part.split("/"))
    rows = load_rows(args.poses)
    for row in rows:
        if row["intrinsics"] != k_like:
            raise SystemExit(f"{row['view_id']}: intrinsics differ from his science camera {k_like}")
    mine = [row for i, row in enumerate(rows) if i % part_n == part_k][:args.limit]
    frames = args.out / "frames"
    todo = [row for row in mine if not (frames / row["view_id"] / "frame.json").exists()]
    print(f"{len(mine)} views in part {args.part}, {len(todo)} to render", flush=True)
    if not todo:
        return
    session = args.out / f"session-part{part_k}of{part_n}"
    session.mkdir(parents=True, exist_ok=True)
    frames.mkdir(parents=True, exist_ok=True)

    sys.path.insert(0, str(args.native_source.resolve()))
    sys.path.insert(0, str((args.canonical_source / "autonomous/src/jwst_code").resolve()))
    helper = load_file("recorded_live_capture_helpers", args.live_helper)
    from isaacsim import SimulationApp

    app = SimulationApp({"headless": True, "renderer": "RealTimePathTracing", "multi_gpu": False})
    started = time.monotonic()
    gpu = GpuPeak()
    gpu.start()
    report_path = args.out / f"report-part{part_k}of{part_n}.json"
    report = {"schema": "g3-cnav-pt-views-v1", "part": args.part, "arms": list(arms), "poses": str(args.poses),
              "poses_sha256": sha(args.poses), "like_sha256": sha(args.like), "script_sha256": sha(__file__),
              "scene_sha256": sha(args.scene), "spec_sha256": sha(args.spec),
              "live_helper_sha256": sha(args.live_helper), "lighting": light, "intrinsics": k_like,
              "pt_spp": args.pt_spp, "pt_max_bounces": args.pt_max_bounces, "acquisition_steps": args.acquisition_steps,
              "rt_subframes": args.rt_subframes, "aa_mode": args.aa_mode, "views_rendered": 0, "completed": False}
    write_json(report_path, report)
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
        first = todo[0]["body_state"]
        stage, spec, translate, orient, _ = native_scene.compose(app, session, first["actual_position_m"],
                                                                 first["actual_quaternion_wxyz"])
        report["physics_disabled"] = disable_physics(stage)
        report["lighting_applied"] = helper.configure_lighting(stage, light)
        report["fill_dome"] = args.fill_dome
        if args.fill_dome == "off":
            fill = stage.GetPrimAtPath("/World/CampaignFixedFill")
            if not fill:
                raise RuntimeError("no /World/CampaignFixedFill to deactivate")
            with Usd.EditContext(stage, stage.GetSessionLayer()):
                fill.SetActive(False)
        report["dome_lights"] = [{"path": str(p.GetPath()), "active": p.IsActive()} for p in stage.TraverseAll()
                                 if p.GetTypeName() == "DomeLight"]
        camera, mount = native_scene.mount_camera(stage, spec)
        report["mount"] = mount
        resolution = (k_like["width"], k_like["height"])
        settings = carb.settings.get_settings()
        settings.set_bool("/renderer/multiGpu/enabled", False)
        settings.set_bool("/omni/replicator/captureOnPlay", False)
        settings.set_int("/rtx/post/aa/op", args.aa_mode)
        with Usd.EditContext(stage, stage.GetSessionLayer()):
            while True:
                instances = [p for p in stage.Traverse() if p.IsInstance()]
                if not instances:
                    break
                for prim in instances:
                    prim.SetInstanceable(False)
        report["physics_disabled_after_instances"] = disable_physics(stage)
        semantic_layer = ComponentSemanticLayer(stage, "/World")
        product = rep.create.render_product(str(camera.GetPath()), resolution)
        rgb = rep.AnnotatorRegistry.get_annotator("rgb")
        params = rep.AnnotatorRegistry.get_annotator("CameraParams")
        semantic = rep.AnnotatorRegistry.get_annotator("semantic_segmentation", init_params={"colorize": True})
        for annotator in (rgb, params, semantic):
            annotator.attach([product])
        timeline = omni.timeline.get_timeline_interface()
        timeline.stop()
        timeline.commit()
        for _ in range(args.startup_updates):
            app.update()
        updates = 0
        while is_stage_loading() and updates < args.stage_max_updates:
            app.update()
            updates += 1
        if is_stage_loading():
            raise RuntimeError("stage dependencies did not finish loading")
        product.hydra_texture.set_updates_enabled(True)
        rep.orchestrator.set_capture_on_play(False)
        timeline.play()
        timeline.commit()
        clock = timeline.get_current_time()
        for _ in range(args.graph_warmup_steps):
            rep.orchestrator.step(rt_subframes=args.rt_subframes, delta_time=0., pause_timeline=False,
                                  wait_for_render=True)
        if timeline.get_current_time() != clock or not timeline.is_playing():
            raise RuntimeError("zero-time startup advanced or paused the timeline")
        rt_settings = {key: settings.get(key) for key in ("/rtx/pathtracing/spp", "/rtx/pathtracing/totalSpp",
                                                          "/rtx/pathtracing/maxBounces",
                                                          "/rtx/pathtracing/optixDenoiser/enabled")}
        report.update(setup_s=time.monotonic() - started, stage_loading_updates=updates, rt_settings=rt_settings)
        write_json(report_path, report)
        print(f"ready in {report['setup_s']:.1f} s; real-time settings {rt_settings}", flush=True)

        walls = {arm: [] for arm in arms}
        index = open(args.out / f"index-part{part_k}of{part_n}.jsonl", "a", encoding="utf-8")
        for m, row in enumerate(todo):
            view_started = time.monotonic()
            folder = frames / row["view_id"]
            folder.mkdir(parents=True, exist_ok=True)
            state = row["body_state"]
            native_scene.set_pose(translate, orient, state["actual_position_m"], state["actual_quaternion_wxyz"])
            desired = np.eye(4, dtype=np.float64)
            desired[:3, :3] = np.asarray(row["camera_to_world_rotation"], dtype=np.float64).T
            desired[3, :3] = np.asarray(row["camera_position_m"], dtype=np.float64)
            placed = np.asarray(UsdGeom.Xformable(camera).ComputeLocalToWorldTransform(Usd.TimeCode.Default()),
                                dtype=np.float64)
            correction = float(np.max(np.abs(placed - desired)))
            if correction > 1e-4:
                raise RuntimeError(f"{row['view_id']}: body and mount put the camera {correction:.2e} from the row")
            parent = np.asarray(UsdGeom.Xformable(camera.GetPrim().GetParent()).ComputeLocalToWorldTransform(
                Usd.TimeCode.Default()), dtype=np.float64)
            local = desired @ np.linalg.inv(parent)
            with Usd.EditContext(stage, stage.GetSessionLayer()):
                UsdGeom.Xformable(camera).MakeMatrixXform().Set(Gf.Matrix4d(*local.reshape(-1).tolist()))
            authored = np.asarray(UsdGeom.Xformable(camera).ComputeLocalToWorldTransform(Usd.TimeCode.Default()),
                                  dtype=np.float64)
            if float(np.max(np.abs(authored - desired))) > 1e-10:
                raise RuntimeError(f"{row['view_id']}: the camera matrix did not round trip")
            order = arms if m % 2 == 0 else arms[::-1]          # his order alternation between views
            entry = {"view_id": row["view_id"], "split": row.get("split"), "atlas_view": row.get("atlas_view"),
                     "order": list(order), "mount_correction_max": correction, "arms": {}}
            for arm in order:
                arm_started = time.monotonic()
                mode = "RealTimePathTracing" if arm == "rt" else "PathTracing"
                settings.set("/rtx/rendermode", mode)
                if arm == "rt":
                    for key, value in rt_settings.items():
                        settings.set(key, value)
                else:
                    settings.set_int("/rtx/pathtracing/spp", args.pt_spp)
                    settings.set_int("/rtx/pathtracing/totalSpp", args.pt_spp)
                    settings.set_int("/rtx/pathtracing/maxBounces", args.pt_max_bounces)
                    settings.set_bool("/rtx/pathtracing/optixDenoiser/enabled", False)
                for _ in range(args.acquisition_steps):
                    rep.orchestrator.step(rt_subframes=args.rt_subframes, delta_time=0., pause_timeline=False,
                                          wait_for_render=True)
                camera_params = helper.serial(params.get_data())
                with np.errstate(divide="ignore", invalid="ignore"):
                    validation = helper.validate_camera_parameters(
                        camera_params, np.asarray(row["camera_position_m"]),
                        np.asarray(row["camera_to_world_rotation"]), k_like)
                write_json(folder / f"diagnostic_{arm}.json", {
                    "view_id": row["view_id"], "requested_renderer": mode,
                    "effective_renderer": settings.get("/rtx/rendermode"), "camera_validation": validation,
                    "camera_parameters": camera_params,
                    "settings": {key: helper.serial(settings.get(key)) for key in SETTINGS_KEYS}})
                if not validation["passed"] or settings.get("/rtx/rendermode") != mode:
                    raise RuntimeError(f"{row['view_id']} {arm}: renderer or camera calibration differs")
                pixels = np.asarray(rgb.get_data()).copy()
                if pixels.shape[:2] != (resolution[1], resolution[0]) or pixels.dtype != np.uint8:
                    raise RuntimeError(f"{row['view_id']} {arm}: malformed RGB {pixels.shape} {pixels.dtype}")
                Image.fromarray(np.ascontiguousarray(pixels[..., :3])).save(folder / f"rgb_{arm}.png", compress_level=1)
                nonblack = float(np.mean(np.any(pixels[..., :3] != 0, axis=2)))
                if nonblack == 0:
                    raise RuntimeError(f"{row['view_id']} {arm}: blank RGB")
                if arm == truth_arm:
                    data = semantic.get_data()
                    gt = write_component_gt(folder, data["data"], data["info"]["idToLabels"], frame_id=row["view_id"],
                                            resolution=resolution)
                    entry["visible_pixel_count"] = gt["visible_pixel_count"]
                    entry["ignore_pixel_count"] = gt["ignore_pixel_count"]
                    entry["gt_renderer"] = mode
                entry["arms"][arm] = {"renderer": mode, "rgb_sha256": sha(folder / f"rgb_{arm}.png"),
                                      "nonblack_fraction": nonblack, "rgb_mean": float(pixels[..., :3].mean()),
                                      "wall_s": time.monotonic() - arm_started}
                walls[arm].append(entry["arms"][arm]["wall_s"])
            # His images show the star map behind the target (background 0.1-0.3). A first start of the container has
            # once given the fill dome as the visible dome instead (white background, washed-out target): refuse it.
            background = np.asarray(Image.open(folder / "component_ids.png")) == 0
            for arm in order:
                rgb_arm = np.asarray(Image.open(folder / f"rgb_{arm}.png").convert("RGB"))
                value = float(rgb_arm[background].mean()) if background.any() else None
                entry["arms"][arm]["background_mean"] = value
                if value is not None and value > args.max_background:
                    raise RuntimeError(f"{row['view_id']} {arm}: background mean {value:.1f} > {args.max_background} "
                                       f"(the fill dome is the visible dome); re-run, or --fill-dome off")
            entry["wall_s"] = time.monotonic() - view_started
            write_json(folder / "frame.json", {**row, "render": {key: entry[key] for key in entry if key != "view_id"}})
            index.write(json.dumps(entry) + "\n")
            index.flush()
            report.update(views_rendered=m + 1, wall_s=time.monotonic() - started, gpu_peak_mib=gpu.peak_mib,
                          gpu_samples=gpu.samples,
                          seconds_per_view_arm={arm: {"median": float(np.median(v)), "max": float(np.max(v))}
                                                for arm, v in walls.items() if v})
            write_json(report_path, report)
            print(f"{m + 1}/{len(todo)} {row['view_id']}: " + ", ".join(
                f"{arm} {entry['arms'][arm]['wall_s']:.1f} s" for arm in order) + f"; GPU peak {gpu.peak_mib} MiB",
                flush=True)
        index.close()
        semantic_layer.close()
        report.update(completed=True, wall_s=time.monotonic() - started, gpu_peak_mib=gpu.peak_mib)
        write_json(report_path, report)
    except BaseException as exc:
        report.update(error=f"{type(exc).__name__}: {exc}", wall_s=time.monotonic() - started, gpu_peak_mib=gpu.peak_mib)
        write_json(report_path, report)
        raise
    finally:
        gpu.stop.set()
        app.close()


if __name__ == "__main__":
    main()
