"""Host-side orchestration for the rasterization study: the stage and views each lane renders, and the in-allocation probe step that renders them."""

from __future__ import annotations

import hashlib
import json
import os
import shlex
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from dtlib import container, lanes, materialvariant, renderstage, report, run, stormstage, threads

LANE_PROBE_TRACE = "vulkan,vulkan-annotations,nvtx,cuda"
STORM_TRACE = "opengl,opengl-annotations,nvtx"
# the image's USD build, which carries Storm; python.sh puts it on the path only inside a running Kit app
STORM_TEXTURE_CACHE = Path(os.environ.get("DT_STORM_TEXTURE_CACHE", f"/data/scratch/{os.environ.get('USER', 'unknown')}/digital_twin/derived/storm_textures"))
STORM_USD_ROOT = os.environ.get("DT_STORM_USD_ROOT", "/isaac-sim/extscache/omni.usd.libs-1.0.3+00c488ae.lx64.r.cp312")


def retained_views(report_path: Path, *, count: int, names: tuple[str, ...] = ()) -> list[dict[str, Any]]:
    """The retained validation cameras with their calibrated exposure, in retained order or by name."""
    payload = json.loads(Path(report_path).read_text(encoding="utf-8"))
    captures = payload["captures"]
    if names:
        by_name = {capture["view"]: capture for capture in captures}
        missing = [name for name in names if name not in by_name]
        if missing:
            raise ValueError(f"retained report {report_path} has no views {missing}; available {sorted(by_name)}")
        captures = [by_name[name] for name in names]
    else:
        captures = captures[:count]
    views = []
    for capture in captures:
        views.append({
            "name": capture["view"],
            "position": capture["position"],
            "look_at": capture["look_at"],
            **({"up": capture["up"]} if capture.get("up") else {}),
            "focal_length_mm": float(capture["focal_length_mm"]),
            "horizontal_aperture_mm": float(capture["horizontal_aperture_mm"]),
            "exposure_time_s": float(capture["exposure"]["exposure_time_s"]),
        })
    return views


def stage_for(lane: lanes.Lane, release: Path, work_dir: Path) -> tuple[Path, dict[str, Any]]:
    """The stage a lane renders: the release for MDL, a preview-variant wrapper otherwise, and for Storm a further wrapper rebinding what its image reader cannot open."""
    if lane.material_model == "mdl":
        return release, {"path": str(release), "release": str(release), "selection": "mdl (release default)"}
    work_dir.mkdir(parents=True, exist_ok=True)
    name = f"release_{lane.material_model}" + {"drop": "", "keep": "_normals", "detail": "_detail"}[lane.preview_normal_inputs]
    wrapper = work_dir / f"{name}.usda"
    record_path = work_dir / f"{name}.json"
    release_sha256 = run.sha256_file(release)
    record = json.loads(record_path.read_text(encoding="utf-8")) if wrapper.exists() and record_path.exists() else None
    # a wrapper is reused only over the same stage bytes it was authored on, since a lighting wrapper keeps its path when its release changes
    reused = record is not None and record.get("release") == str(release) and record.get("release_sha256") == release_sha256
    if not reused:
        if record is not None:
            print(f"[WRAPPER reauthor] wrapper={wrapper} held_release={record.get('release')} held_sha256={str(record.get('release_sha256'))[:16]} release={release} sha256={release_sha256[:16]}", flush=True)
        record = {**materialvariant.author_wrapper(release, wrapper, selection=lane.material_model, drop_normal_inputs=lane.preview_normal_inputs == "drop", detail_normals=lane.preview_normal_inputs == "detail"), "release_sha256": release_sha256}
        record_path.write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
    if lane.backend != "storm":
        return wrapper, record
    storm = work_dir / f"{name}_storm.usda"
    storm_record_path = work_dir / f"{name}_storm.json"
    if reused and storm.exists() and storm_record_path.exists():
        return storm, json.loads(storm_record_path.read_text(encoding="utf-8"))
    storm_record = {**stormstage.author_storm_stage(wrapper, storm, cache_dir=STORM_TEXTURE_CACHE), "material_wrapper": record}
    storm_record_path.write_text(json.dumps(storm_record, indent=2) + "\n", encoding="utf-8")
    return storm, storm_record


@dataclass
class ProbeResult:
    """One lane probe: its status, report and profile."""

    lane: str
    status: str
    out_dir: Path
    report_path: Path
    payload: dict[str, Any] = field(default_factory=dict)
    nsys_rep: Path | None = None
    elapsed_s: float = 0.0
    reason: str = ""
    log_path: Path | None = None

    @property
    def ok(self) -> bool:
        return self.status == "MEASURED"


def probe_rtx_lane(
    lane: lanes.Lane,
    *,
    stage: Path,
    views: list[dict[str, Any]],
    out_dir: Path,
    knobs: dict[str, Any],
    width: int,
    height: int,
    capture_frames: tuple[int, ...],
    annotators: str = "rgb,HdrColor,distance_to_camera",
    nsys: bool = True,
    nsys_trace: str = LANE_PROBE_TRACE,
    nsys_vulkan_workload: str = "individual",
    timeout_s: float = 3600.0,
    cache_name: str | None = None,
    samples_per_pixel_per_frame: int | None = None,
) -> ProbeResult:
    """Run programs.lane_probe for one RTX lane as a container step, under Nsight Systems when asked."""
    started = time.perf_counter()
    out_dir.mkdir(parents=True, exist_ok=True)
    views_path = out_dir / "views.json"
    views_path.write_text(json.dumps(views, indent=2) + "\n", encoding="utf-8")
    report_path = out_dir / "lane_probe.json"
    exposure_time_s = float(views[0].get("exposure_time_s", knobs.get("EXPOSURE_TIME_S", 0.02)))
    contract = renderstage.lane_contract(knobs, exposure_time_s=exposure_time_s, renderer=str(lane.mode), fast_render_mode=str(lane.mode), lane=lane, samples_per_pixel_per_frame=samples_per_pixel_per_frame)
    contract_path = out_dir / "kit_contract.json"
    contract_path.write_text(json.dumps(contract, indent=2) + "\n", encoding="utf-8")
    argv = [
        container.PYTHON, "-m", "programs.lane_probe",
        "--stage", str(stage), "--views", str(views_path), "--out-dir", str(out_dir), "--report", str(report_path),
        "--contract", str(contract_path), "--width", str(width), "--height", str(height),
        "--capture-frames", ",".join(str(frame) for frame in capture_frames), "--annotators", annotators,
        "--reassert" if lane.runtime_settings else "--no-reassert",
        "--warmup-steps", str(int(knobs.get("KIT_WARMUP_STEPS", 2))),
    ]
    stage_report = report.start(f"LANE PROBE {lane.id}", mode=lane.mode, stage=stage.name, views=len(views), px=f"{width}x{height}", frames=",".join(map(str, capture_frames)), nsys=nsys)
    nsys_base = out_dir / f"{lane.id}_profile" if nsys else None
    step = container.run_step(
        argv,
        log_path=out_dir / "lane_probe.log",
        timeout_s=timeout_s,
        env={"DT_KIT_CONTRACT": str(contract_path), "DT_KIT_PROFILER_BACKEND": "nvtx" if nsys else ""},
        check=False,
        cache_name=cache_name or f"raster_{str(lane.mode).lower()}",
        nsys_report=nsys_base,
        nsys_trace=nsys_trace if nsys else None,
        nsys_vulkan_workload=nsys_vulkan_workload if nsys else None,
    )
    payload = json.loads(report_path.read_text(encoding="utf-8")) if report_path.exists() else {}
    rep = nsys_base.with_suffix(".nsys-rep") if nsys_base is not None else None
    if payload.get("schema") != "lane_probe_v1":
        stage_report.done("FAILED", returncode=step.returncode, log=str(step.log_path))
        return ProbeResult(lane.id, "FAILED", out_dir, report_path, payload, rep if rep is not None and rep.exists() else None, time.perf_counter() - started, f"no lane_probe_v1 report, returncode={step.returncode}", step.log_path)
    if nsys and (rep is None or not rep.exists()):
        stage_report.done("FAILED", reason="profile absent", log=str(step.log_path))
        return ProbeResult(lane.id, "FAILED", out_dir, report_path, payload, None, time.perf_counter() - started, "nsys profile requested but not written", step.log_path)
    stage_report.done("MEASURED", held=payload.get("held_mode"), mode_held=payload.get("mode_held"), elapsed_s=step.elapsed_s)
    return ProbeResult(lane.id, "MEASURED", out_dir, report_path, payload, rep, time.perf_counter() - started, "", step.log_path)


def capture_storm(
    lane: lanes.Lane,
    *,
    stage: Path,
    views: list[dict[str, Any]],
    out_dir: Path,
    width: int,
    height: int,
    clipping: tuple[float, float],
    radiance_scale: float = 1.0,
    usd_root: str = STORM_USD_ROOT,
    nsys: bool = False,
    nsys_trace: str = STORM_TRACE,
    timeout_s: float = 3600.0,
) -> ProbeResult:
    """Render views through Hydra Storm as a container step, the image's own USD on the path because python.sh does not carry it outside Kit."""
    if lane.backend != "storm":
        raise lanes.LaneError(f"lane {lane.id!r} is not a Storm lane")
    started = time.perf_counter()
    out_dir.mkdir(parents=True, exist_ok=True)
    views_path = out_dir / "views.json"
    views_path.write_text(json.dumps(views, indent=2) + "\n", encoding="utf-8")
    report_path = out_dir / "storm_capture.json"
    program = [
        "--stage", str(stage), "--views", str(views_path), "--out-dir", str(out_dir), "--report", str(report_path),
        "--width", str(width), "--height", str(height), "--clipping", f"{clipping[0]},{clipping[1]}",
        "--radiance-scale", repr(float(radiance_scale)),
    ]
    # python.sh appends to both paths, so the image's USD reaches the interpreter without touching any Kit step's environment
    argv = ["/bin/bash", "-c", f"export PYTHONPATH={container.SOURCE_ROOT}:{usd_root}; export LD_LIBRARY_PATH={usd_root}/bin; exec {container.PYTHON} -m programs.storm_capture {shlex.join(program)}"]
    stage_report = report.start(f"STORM {lane.id}", stage=stage.name, views=len(views), px=f"{width}x{height}", clipping=f"{clipping[0]},{clipping[1]}", nsys=nsys)
    nsys_base = out_dir / f"{lane.id}_profile" if nsys else None
    step = container.run_step(
        argv,
        log_path=out_dir / "storm_capture.log",
        timeout_s=timeout_s,
        check=False,
        cache_name="raster_storm",
        nsys_report=nsys_base,
        nsys_trace=nsys_trace if nsys else None,
        nsys_vulkan_workload="" if nsys else None,
    )
    payload = json.loads(report_path.read_text(encoding="utf-8")) if report_path.exists() else {}
    rep = nsys_base.with_suffix(".nsys-rep") if nsys_base is not None else None
    if payload.get("schema") != "storm_capture_v1" or payload.get("status") != "MEASURED":
        stage_report.done("FAILED", returncode=step.returncode, log=str(step.log_path))
        return ProbeResult(lane.id, "FAILED", out_dir, report_path, payload, rep if rep is not None and rep.exists() else None, time.perf_counter() - started, f"no storm_capture_v1 report, returncode={step.returncode}", step.log_path)
    stage_report.done("MEASURED", views=len(payload.get("captures", [])), gl=payload.get("egl", {}).get("device", {}).get("renderer"), elapsed_s=step.elapsed_s)
    return ProbeResult(lane.id, "MEASURED", out_dir, report_path, payload, rep if rep is not None and rep.exists() else None, time.perf_counter() - started, "", step.log_path)


NVDR_PYTHON = os.environ.get("DT_RASTER_ENV_PYTHON", f"/data/scratch/{os.environ.get('USER', 'unknown')}/envs/raster-nvdiffrast/bin/python")
NVDR_TRACE = "cuda,nvtx"
HOST_STALL_S = float(os.environ.get("DT_RASTER_HOST_STALL_S", "900"))


def run_host_step(argv: list[str], *, log_path: Path, env: dict[str, str], stall_s: float = HOST_STALL_S) -> int:
    """Run a host program inside the allocation, streaming to a log, bounded by a stall window with a liveness probe before any stop."""
    import subprocess

    log_path.parent.mkdir(parents=True, exist_ok=True)
    child_env = {**os.environ, **env}
    print(f"[HOST start] log={log_path} stall_s={stall_s:,.0f} cmd={shlex.join(argv)}", flush=True)
    last = [time.monotonic()]
    with log_path.open("w", encoding="utf-8") as sink:
        process = subprocess.Popen(argv, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, env=child_env)

        def pump() -> None:
            assert process.stdout is not None
            for line in process.stdout:
                sink.write(line)
                sink.flush()
                last[0] = time.monotonic()
                if line.startswith("[NVDR"):
                    print(line.rstrip(), flush=True)

        reader = threads.spawn(pump, name="raster-stdout")
        while process.poll() is None:
            time.sleep(5)
            silent = time.monotonic() - last[0]
            if silent > stall_s:
                state = Path(f"/proc/{process.pid}/status").read_text().split("State:")[1].split("\n")[0].strip() if Path(f"/proc/{process.pid}/status").exists() else "absent"
                print(f"[HOST stall] pid={process.pid} state={state} silent_s={silent:,.0f} log_bytes={log_path.stat().st_size:,} stall_s={stall_s:,.0f}; stopping", flush=True)
                process.terminate()
                break
        process.wait()
        reader.join(timeout=10)
    print(f"[HOST done] returncode={process.returncode} log={log_path}", flush=True)
    return int(process.returncode)


def capture_nvdiffrast(
    lane: lanes.Lane,
    *,
    stage: Path,
    views: list[dict[str, Any]],
    out_dir: Path,
    width: int,
    height: int,
    clipping: tuple[float, float],
    python: str = NVDR_PYTHON,
    nsys: bool = False,
    nsys_trace: str = NVDR_TRACE,
    extra_env: dict[str, str] | None = None,
) -> ProbeResult:
    """Render views through nvdiffrast in the pinned raster environment on the allocated device, under the CUDA trace when asked."""
    if lane.backend != "nvdiffrast":
        raise lanes.LaneError(f"lane {lane.id!r} is not an nvdiffrast lane")
    started = time.perf_counter()
    out_dir.mkdir(parents=True, exist_ok=True)
    views_path = out_dir / "views.json"
    views_path.write_text(json.dumps(views, indent=2) + "\n", encoding="utf-8")
    report_path = out_dir / "nvdiffrast_capture.json"
    argv = [python, "-m", "programs.nvdiffrast_capture", "--stage", str(stage), "--views", str(views_path), "--out-dir", str(out_dir), "--report", str(report_path), "--width", str(width), "--height", str(height), "--clipping", f"{clipping[0]},{clipping[1]}"]
    rep_base = out_dir / f"{lane.id}_profile"
    if nsys:
        binary = container.NSYS_HOST_ROOT / "bin" / "nsys"
        binary = binary if binary.exists() else Path("/usr/local/cuda/bin/nsys")
        argv = [str(binary), "profile", f"--output={rep_base}", "--force-overwrite=true", f"--trace={nsys_trace}", "--sample=none", "--cpuctxsw=none", *argv]
    stage_report = report.start(f"NVDR {lane.id}", stage=stage.name, views=len(views), px=f"{width}x{height}", nsys=nsys)
    returncode = run_host_step(argv, log_path=out_dir / "nvdiffrast_capture.log", env={"PYTHONPATH": str(container.SOURCE_ROOT), "PYTHONUNBUFFERED": "1", **(extra_env or {})})
    payload = json.loads(report_path.read_text(encoding="utf-8")) if report_path.exists() else {}
    rep = rep_base.with_suffix(".nsys-rep")
    if payload.get("schema") != "nvdiffrast_capture_v1" or payload.get("status") != "MEASURED":
        stage_report.done("FAILED", returncode=returncode, log=str(out_dir / "nvdiffrast_capture.log"))
        return ProbeResult(lane.id, "FAILED", out_dir, report_path, payload, rep if rep.exists() else None, time.perf_counter() - started, f"no nvdiffrast_capture_v1 report, returncode={returncode}", out_dir / "nvdiffrast_capture.log")
    stage_report.done("MEASURED", views=len(payload.get("captures", [])), elapsed_s=time.perf_counter() - started)
    return ProbeResult(lane.id, "MEASURED", out_dir, report_path, payload, rep if rep.exists() else None, time.perf_counter() - started, "", out_dir / "nvdiffrast_capture.log")


def capture_lane(
    lane: lanes.Lane,
    *,
    release: Path,
    views: list[dict[str, Any]],
    out_dir: Path,
    work_dir: Path,
    knobs: dict[str, Any],
    width: int,
    height: int,
    total_spp: int,
    clipping: tuple[float, float],
    annotators: str = "rgb,HdrColor,distance_to_camera,semantic_segmentation,instance_segmentation",
    require_semantic_classes: int = 2,
    timeout_s: float = 7200.0,
    cache: Any = None,
    nsys: bool = False,
    repeat: int = 0,
    resume: bool = True,
    extra_flags: list[str] | None = None,
    samples_per_pixel_per_frame: int | None = None,
    cache_lane: int = 0,
) -> ProbeResult:
    """Render a view list through one lane of any backend; the stage is the release, or its preview and Storm wrappers, as the lane needs.

    RTX lanes resume through the capture cache the caller passes, one per repeat, and mount the Kit shader cache of `cache_lane`, so concurrent RTX launches each write their own; Storm and nvdiffrast resume from their identity marker.
    """
    stage, record = stage_for(lane, release, work_dir)
    if lane.backend in ("storm", "nvdiffrast"):
        identity = probe_identity(lane, stage=stage, views=views, width=width, height=height, extra={"purpose": "capture", "repeat": repeat, "clipping": list(clipping), "nsys": nsys})
        if resume:
            hit = resumed(lane, out_dir, identity)
            if hit is not None:
                return hit
        if lane.backend == "storm":
            result = capture_storm(lane, stage=stage, views=views, out_dir=out_dir, width=width, height=height, clipping=clipping, radiance_scale=float(record["radiance_scale"]), nsys=nsys, timeout_s=timeout_s)
        else:
            result = capture_nvdiffrast(lane, stage=stage, views=views, out_dir=out_dir, width=width, height=height, clipping=clipping, nsys=nsys)
        if result.ok:
            (out_dir / PROBE_IDENTITY).write_text(json.dumps({**identity, "elapsed_s": result.elapsed_s}, indent=2, default=str) + "\n", encoding="utf-8")
        return result
    started = time.perf_counter()
    result = renderstage.capture(
        name=lane.id, stage_path=stage, views=views, out_dir=out_dir, log_path=out_dir / "capture.log", width=width, height=height,
        total_spp=total_spp, knobs=knobs, exposure_mode="fixed", exposure_time_s=float(views[0]["exposure_time_s"]), render_category="controlled_variation", annotators=annotators,
        renderer=str(lane.mode), fast_render_mode=str(lane.mode), require_semantic_classes=require_semantic_classes, timeout_s=timeout_s,
        cache=cache, lane=lane, extra_flags=["--no-exposure-probe", "--png", "none", *(extra_flags or [])], nsys=nsys, nsys_trace=LANE_PROBE_TRACE if nsys else None,
        nsys_vulkan_workload="individual" if nsys else None, cache_family=f"raster_{str(lane.mode).lower()}", cache_lane=cache_lane,
        samples_per_pixel_per_frame=samples_per_pixel_per_frame,
    )
    return ProbeResult(lane.id, "MEASURED" if result.ok else "FAILED", out_dir, result.report_path, result.report, result.nsys_rep, time.perf_counter() - started, result.reason, result.log_path)


def load_view(lane: lanes.Lane, result: ProbeResult, view: str, *, gain: float, encoding: str = "linear") -> dict[str, Any]:
    """One view of one lane as the metrics read it: the eight-bit display frame, distance, labels where the lane writes them, timing and readback; a radiance lane's frame is written in `encoding`, which is the encoding the RTX reference it is compared with recorded."""
    import numpy as np

    from dtlib import lanemetrics

    captures = {capture["view"]: capture for capture in result.payload.get("captures", [])}
    if view not in captures:
        raise KeyError(f"lane {lane.id} has no capture of view {view!r}; it has {sorted(captures)}")
    capture = captures[view]
    buffers = capture["buffers"]

    def load(name: str) -> Any:
        if name not in buffers:
            return None
        path = result.out_dir / buffers[name]["path"]
        return np.load(path)["array"] if path.suffix == ".npz" else np.load(path)

    if lane.backend == "rtx":
        rgba = load("rgb")
        semantic = load("semantic_segmentation")
        labels = json.loads((result.out_dir / capture["labels_json"]).read_text(encoding="utf-8")) if capture.get("labels_json") else {}
        id_to_labels = labels.get("annotators", {}).get("semantic_segmentation", {}).get("idToLabels", {})
        timing = capture.get("timing", {})
        return {"rgba": rgba, "encoding": (capture.get("rgb_encoding") or {}).get("encoding"), "hdr": load("HdrColor"), "distance": load("distance_to_camera"), "semantic": semantic, "class_names": lanemetrics.semantic_names(semantic, id_to_labels) if semantic is not None else {}, "renderer_s": timing.get("render_s"), "delivered_s": timing.get("view_total_s"), "settle_frames": timing.get("settle_frames"), "exposure_settle_steps": timing.get("exposure_settle_steps"), "readback": capture.get("renderer_readback", {}), "intrinsics": capture.get("camera_intrinsics")}
    linear = load("HdrColor")
    frame = {"rgba": lanemetrics.display_from_linear(linear, gain, encoding), "encoding": encoding, "linear": linear, "distance": load("distance_to_camera"), "intrinsics": capture.get("intrinsics"), "readback": {}}
    if lane.backend == "storm":
        labels = capture.get("labels")
        names = {int(v): k for k, v in labels["classes"].items()} if labels else {}
        if labels:
            names[0] = "BACKGROUND"
        frame.update({"semantic": load("semantic_id"), "class_names": names, "labels": labels, "renderer_s": capture["timing"]["median_render_s"], "delivered_s": None})
    else:
        classes = {int(v): k for k, v in result.payload["scene"]["classes"].items()}
        classes[0] = "BACKGROUND"
        frame.update({"semantic": load("semantic_id"), "class_names": classes, "renderer_s": capture["timing"]["median_total_ms"] / 1e3, "delivered_s": None})
    return frame


BACKEND_PROGRAM = {"rtx": "lane_probe.py", "storm": "storm_capture.py", "nvdiffrast": "nvdiffrast_capture.py"}
BACKEND_REPORT = {"rtx": ("lane_probe.json", "lane_probe_v1"), "storm": ("storm_capture.json", "storm_capture_v1"), "nvdiffrast": ("nvdiffrast_capture.json", "nvdiffrast_capture_v1")}
PROBE_IDENTITY = "probe_identity.json"


def probe_identity(lane: lanes.Lane, *, stage: Path, views: list[dict[str, Any]], width: int, height: int, extra: dict[str, Any]) -> dict[str, Any]:
    """Every input that changes a lane's probe: the lane, its stage bytes, the views, the frame, the program bytes and the image."""
    program = container.SOURCE_ROOT / "programs" / BACKEND_PROGRAM[lane.backend]
    identity = {
        "lane": lane.identity(), "stage": str(stage), "stage_sha256": run.sha256_file(stage), "views": views, "width": width, "height": height,
        "program": program.name, "program_sha256": run.sha256_file(program), "image": str(container.DEFAULT_IMAGE), **extra,
    }
    identity["key"] = hashlib.sha256(json.dumps(identity, sort_keys=True, default=str).encode()).hexdigest()
    return identity


def resumed(lane: lanes.Lane, out_dir: Path, identity: dict[str, Any]) -> ProbeResult | None:
    """A finished probe of this exact identity read back from disk, or None with the reason printed."""
    marker = out_dir / PROBE_IDENTITY
    name, schema = BACKEND_REPORT[lane.backend]
    report_path = out_dir / name
    if not marker.exists() or not report_path.exists():
        print(f"[RESUME miss] lane={lane.id} key={identity['key'][:12]} reason=no finished probe at {out_dir}", flush=True)
        return None
    held = json.loads(marker.read_text(encoding="utf-8"))
    if held.get("key") != identity["key"]:
        changed = sorted(k for k in identity if k != "key" and held.get(k) != identity[k])
        print(f"[RESUME miss] lane={lane.id} key={identity['key'][:12]} reason=identity changed in {changed}", flush=True)
        return None
    payload = json.loads(report_path.read_text(encoding="utf-8"))
    if payload.get("schema") != schema:
        print(f"[RESUME miss] lane={lane.id} reason=report schema {payload.get('schema')!r} is not {schema}", flush=True)
        return None
    reps = sorted(out_dir.glob("*_profile.nsys-rep"))
    age_s = time.time() - marker.stat().st_mtime
    print(f"[RESUME hit] lane={lane.id} key={identity['key'][:12]} path={report_path} age_s={age_s:,.0f} probe_s_saved={held.get('elapsed_s', 0):,.1f}", flush=True)
    return ProbeResult(lane.id, "MEASURED", out_dir, report_path, payload, reps[0] if reps else None, 0.0, "resumed", None)


def probe_lane(
    lane: lanes.Lane,
    *,
    release: Path,
    views: list[dict[str, Any]],
    out_dir: Path,
    work_dir: Path,
    knobs: dict[str, Any],
    width: int,
    height: int,
    capture_frames: tuple[int, ...],
    clipping: tuple[float, float],
    samples_per_pixel_per_frame: int | None,
    nsys: bool = True,
    resume: bool = True,
    timeout_s: float = 3600.0,
) -> ProbeResult:
    """Probe one lane of any backend under its trace, resuming a finished probe of the identical identity."""
    stage, record = stage_for(lane, release, work_dir)
    extra = {"nsys": nsys, "clipping": list(clipping)}
    if lane.backend == "rtx":
        extra.update({"capture_frames": list(capture_frames), "knobs": knobs, "samples_per_pixel_per_frame": samples_per_pixel_per_frame})
    identity = probe_identity(lane, stage=stage, views=views, width=width, height=height, extra=extra)
    if resume:
        hit = resumed(lane, out_dir, identity)
        if hit is not None:
            return hit
    if lane.backend == "rtx":
        result = probe_rtx_lane(lane, stage=stage, views=views, out_dir=out_dir, knobs=knobs, width=width, height=height, capture_frames=capture_frames, nsys=nsys, timeout_s=timeout_s, samples_per_pixel_per_frame=samples_per_pixel_per_frame)
    elif lane.backend == "storm":
        result = capture_storm(lane, stage=stage, views=views, out_dir=out_dir, width=width, height=height, clipping=clipping, radiance_scale=float(record["radiance_scale"]), nsys=nsys, timeout_s=timeout_s)
    else:
        result = capture_nvdiffrast(lane, stage=stage, views=views, out_dir=out_dir, width=width, height=height, clipping=clipping, nsys=nsys)
    if result.ok:
        (out_dir / PROBE_IDENTITY).write_text(json.dumps({**identity, "elapsed_s": result.elapsed_s}, indent=2, default=str) + "\n", encoding="utf-8")
    return result
