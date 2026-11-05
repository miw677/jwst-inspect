"""One render stage: views, Kit contract, cache lookup, the in-allocation capture step, and the cache store."""

from __future__ import annotations

import atexit
import hashlib
import json
import math
import os
import queue
import shutil
import threading
import time
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from pxr import Usd

from dtlib import cache as cache_lib
from dtlib import container, kitcontract, lanes, report, run, threads
from dtlib.render_category import DEFAULT_RENDER_CATEGORY, RenderCategory, validate_render_category
from programs.exposure import ExposureSettings

PROGRAM_FILES = ("capture_suite.py", "kit_app.py", "exposure.py", "imagestats.py", "devicemem.py", "lod_sweep.py", "nvtxranges.py", "rendermode_probe.py", "lane_probe.py")
SOURCE_ROOT = Path(__file__).resolve().parents[1]


def rig_views(path: Path, *, names: tuple[str, ...] = ()) -> list[dict[str, Any]]:
    """Load the published canonical camera rig, optionally selecting named views in the given order, so every stage captures through the same transforms."""
    views = json.loads(Path(path).read_text())
    if not isinstance(views, list) or not views:
        raise ValueError(f"rig views file {path} must be a non-empty list of view objects")
    if not names:
        return views
    by_name = {view["name"]: view for view in views}
    missing = [name for name in names if name not in by_name]
    if missing:
        raise ValueError(f"rig views file {path} has no views named {missing}; available {sorted(by_name)}")
    return [by_name[name] for name in names]


def exposure_from_knobs(values: dict[str, Any], *, exposure_time_s: float) -> ExposureSettings:
    """Build the exposure settings a stage declares from its resolved knobs."""
    return ExposureSettings(
        tonemap_op=int(values["EXPOSURE_TONEMAP_OP"]),
        film_iso=float(values["EXPOSURE_FILM_ISO"]),
        f_number=float(values["EXPOSURE_F_NUMBER"]),
        responsivity=float(values["EXPOSURE_RESPONSIVITY"]),
        srgb_to_gamma=bool(values["EXPOSURE_SRGB_TO_GAMMA"]),
        exposure_time_s=float(exposure_time_s),
    )


def exposure_flags(values: dict[str, Any], *, mode: str, exposure_time_s: float, calibration_view: str | None = None, scope: str | None = "set") -> list[str]:
    """Translate the stage's exposure knobs into capture_suite flags; scope None omits the scope and calibration flags that lod_sweep does not take."""
    flags = [
        "--exposure-mode", mode,
        "--exposure-time-s", str(exposure_time_s),
        "--tonemap-op", str(int(values["EXPOSURE_TONEMAP_OP"])),
        "--film-iso", str(float(values["EXPOSURE_FILM_ISO"])),
        "--f-number", str(float(values["EXPOSURE_F_NUMBER"])),
        "--responsivity", str(float(values["EXPOSURE_RESPONSIVITY"])),
        "--srgb-to-gamma" if bool(values["EXPOSURE_SRGB_TO_GAMMA"]) else "--no-srgb-to-gamma",
        "--exposure-ladder", str(values["EXPOSURE_LADDER"]),
        "--exposure-ladder-spp", str(int(values["EXPOSURE_LADDER_SPP"])),
        "--exposure-band", f"{float(values['EXPOSURE_BAND_LOW'])},{float(values['EXPOSURE_BAND_HIGH'])}",
        "--exposure-target-median", str(float(values["EXPOSURE_TARGET_MEDIAN"])),
        "--exposure-clipped-max", str(float(values["EXPOSURE_CLIPPED_MAX"])),
        "--exposure-subject-min-fraction", str(float(values["EXPOSURE_SUBJECT_MIN_FRACTION"])),
        "--exposure-depth-background-factor", str(float(values["EXPOSURE_DEPTH_BACKGROUND_FACTOR"])),
        "--exposure-probe-stops", str(float(values["EXPOSURE_PROBE_STOPS"])),
        "--exposure-settle-steps", str(int(values["EXPOSURE_SETTLE_STEPS"])),
    ]
    if scope is not None:
        flags += ["--exposure-scope", scope]
        if calibration_view:
            flags += ["--exposure-calibration-view", calibration_view]
    return flags


def lane_contract(
    knobs: dict[str, Any],
    *,
    exposure_time_s: float,
    renderer: str,
    fast_render_mode: str,
    launch_settings: dict[str, Any] | None = None,
    samples_per_pixel_per_frame: int | None = None,
    lane: lanes.Lane | None = None,
) -> dict[str, Any]:
    """Build the Kit contract a capture or a probe launches under, carrying the lane it renders and the fast lane its stage declares."""
    if lane is not None:
        if launch_settings:
            raise ValueError(f"lane {lane.id!r} carries its own launch settings; pass the lane or the settings, not both")
        spec = lane.contract_kwargs()
        if spec["renderer"] != renderer:
            raise ValueError(f"lane {lane.id!r} renders {spec['renderer']!r}, not the requested {renderer!r}")
        return kitcontract.build(
            exposure=exposure_from_knobs(knobs, exposure_time_s=exposure_time_s),
            denoiser=bool(knobs["RENDER_DENOISER"]),
            experience=str(knobs["KIT_EXPERIENCE"]),
            fast_render_mode=fast_render_mode,
            samples_per_pixel_per_frame=samples_per_pixel_per_frame,
            **spec,
        )
    return kitcontract.build(
        exposure=exposure_from_knobs(knobs, exposure_time_s=exposure_time_s),
        denoiser=bool(knobs["RENDER_DENOISER"]),
        experience=str(knobs["KIT_EXPERIENCE"]),
        renderer=renderer,
        fast_render_mode=fast_render_mode,
        launch_settings=launch_settings,
        samples_per_pixel_per_frame=samples_per_pixel_per_frame,
    )


def stage_inputs(stage_path: Path) -> list[Path]:
    """Return every on-disk layer a stage composes, which is the identity of what a render sees."""
    stage = Usd.Stage.Open(str(stage_path))
    if stage is None:
        raise RuntimeError(f"stage did not open: {stage_path}")
    paths = []
    for layer in stage.GetUsedLayers():
        if layer.anonymous:
            continue
        candidate = Path(layer.realPath or layer.identifier)
        if candidate.is_file():
            paths.append(candidate)
    return sorted(set(paths))


def stage_identity(stage_path: Path) -> str:
    """Return the content identity of everything a stage composes, the same wherever its layers sit on disk."""
    stage = Usd.Stage.Open(str(stage_path))
    if stage is None:
        raise RuntimeError(f"stage did not open: {stage_path}")
    used = {Path(layer.realPath).resolve(): layer for layer in stage.GetUsedLayers() if not layer.anonymous and layer.realPath}
    memo: dict[Path, str] = {}

    def identity(path: Path) -> str:
        if path in memo:
            if not memo[path]:
                raise RuntimeError(f"layer composition cycle through {path}")
            return memo[path]
        memo[path] = ""
        layer = used[path]
        # an internal reference names no asset; its target lies in this layer stack, which the layer bytes already carry
        dependencies = sorted({asset for asset in layer.GetCompositionAssetDependencies() if asset}, key=len, reverse=True)
        if not dependencies:
            memo[path] = run.sha256_file(path)
            return memo[path]
        # an authored layer path is replaced by the identity of what it resolves to, so moving a run folder leaves the key unchanged
        content = path.read_bytes()
        for asset in dependencies:
            target = Path(layer.ComputeAbsolutePath(asset)).resolve()
            if target in used:
                token = f"@layer:{identity(target)}@"
            elif target.is_file():
                token = f"@file:{run.sha256_file(target)}@"
            else:
                raise RuntimeError(f"{path} names {asset!r}, which resolves to {target} and is not on disk")
            content = content.replace(asset.encode("utf-8"), token.encode("utf-8"))
        memo[path] = hashlib.sha256(content).hexdigest()
        return memo[path]

    root = Path(stage.GetRootLayer().realPath).resolve()
    return identity(root)


def image_identity(image: Path = container.DEFAULT_IMAGE) -> str:
    """Identify the container image by path, size and modification time, which is what changes when it is re-imported."""
    stat = image.stat()
    return f"{image}:{stat.st_size}:{int(stat.st_mtime)}"


@dataclass
class CaptureResult:
    """What a capture stage produced, how, and where."""

    status: str
    out_dir: Path
    report_path: Path
    report: dict[str, Any] = field(default_factory=dict)
    cache_key: str = ""
    elapsed_s: float = 0.0
    reason: str = ""
    log_path: Path | None = None
    nsys_rep: Path | None = None

    @property
    def ok(self) -> bool:
        return self.status in ("MEASURED", "CACHED")


SESSION_POLL_S = float(os.environ.get("DT_CAPTURE_SESSION_POLL_S", "0.5"))


def _write_json_atomic(path: Path, payload: Any) -> None:
    """Write JSON through a temporary file, so a reader never sees half a request."""
    temporary = path.with_name(f".{path.name}.tmp")
    temporary.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    temporary.replace(path)


class CaptureSession:
    """One capture_suite process in this allocation serving capture requests in order, restarted when it dies with a request in flight."""

    def __init__(self, name: str, root: Path, *, cache_name: str, image: Path | None = None, timeout_s: float = 7200.0, restarts: int | None = None) -> None:
        self.name = name
        self.root = Path(root)
        self.queue = self.root / "queue"
        self.queue.mkdir(parents=True, exist_ok=True)
        self.cache_name = cache_name
        self.image = Path(image) if image is not None else container.DEFAULT_IMAGE
        self.timeout_s = timeout_s
        self.restarts = container.FATAL_RETRIES if restarts is None else restarts
        self.contract_bytes: bytes | None = None
        self.contract_path: Path | None = None
        self.env: dict[str, str] | None = None
        self.seq = max((int(path.stem.split("_")[1]) for path in self.queue.glob("request_*.json")), default=0)
        self.launches = 0
        self.log_path = self.root / "session_00.log"
        self.thread: threading.Thread | None = None
        self.step: container.StepResult | None = None
        self.step_error: BaseException | None = None
        self.lock = threading.Lock()

    def _alive(self) -> bool:
        return self.thread is not None and self.thread.is_alive()

    def _launch(self) -> None:
        self.launches += 1
        self.log_path = self.root / f"session_{self.launches:02d}.log"
        argv = [container.PYTHON, "-m", "programs.capture_suite", "--serve", str(self.queue), "--contract", str(self.contract_path), "--session-report", str(self.root / f"session_{self.launches:02d}.json")]
        self.step, self.step_error = None, None

        def target() -> None:
            try:
                # the session restarts itself per request, so the step relaunch would spend a request's retry on the whole session
                self.step = container.run_step(argv, log_path=self.log_path, image=self.image, timeout_s=self.timeout_s, env=self.env, check=False, cache_name=self.cache_name, fatal_retries=0)
            except BaseException as exc:  # recorded and raised on the waiting thread, where the request is
                self.step_error = exc

        self.thread = threads.spawn(target, name=f"kit-session-{self.name}")
        print(f"[SESSION launch] name={self.name} launch={self.launches} queue={self.queue} log={self.log_path} cache={self.cache_name}", flush=True)

    def run(self, program_args: list[str], contract_path: Path, env: dict[str, str] | None = None) -> container.StepResult:
        """Submit one capture's program arguments and wait for its response, restarting a session that dies with it in flight."""
        with self.lock:
            contract_bytes = Path(contract_path).read_bytes()
            fixed_env = {key: value for key, value in (env or {}).items() if key != "DT_KIT_CONTRACT"}
            if self.contract_bytes is None:
                self.contract_bytes, self.contract_path, self.env = contract_bytes, Path(contract_path), {**fixed_env, "DT_KIT_CONTRACT": str(contract_path)}
            elif contract_bytes != self.contract_bytes:
                raise ValueError(f"session {self.name} was started on {self.contract_path}; {contract_path} carries other launch settings and needs its own session")
            elif fixed_env != {key: value for key, value in (self.env or {}).items() if key != "DT_KIT_CONTRACT"}:
                raise ValueError(f"session {self.name} was started with environment {self.env}; a request asking for {env} needs its own session")
            self.seq += 1
            seq = self.seq
            response = self.queue / f"response_{seq:06d}.json"
            _write_json_atomic(self.queue / f"request_{seq:06d}.json", {"seq": seq, "argv": [str(token) for token in program_args]})
            started = time.perf_counter()
            restarts_used = 0
            launched_here = False
            while not response.exists():
                if not self._alive():
                    if response.exists():
                        break
                    if launched_here:
                        if restarts_used >= self.restarts:
                            detail = f" error={self.step_error!r}" if self.step_error else f" returncode={self.step.returncode if self.step else 'none'}"
                            raise container.ContainerError(f"session {self.name} ended {restarts_used + 1} times with request {seq} in flight;{detail} log={self.log_path}")
                        restarts_used += 1
                        print(f"[SESSION restart] name={self.name} request={seq} restart={restarts_used}/{self.restarts} previous_log={self.log_path}", flush=True)
                    self._launch()
                    launched_here = True
                time.sleep(SESSION_POLL_S)
            payload = json.loads(response.read_text(encoding="utf-8"))
            elapsed = time.perf_counter() - started
            print(f"[SESSION result] name={self.name} request={seq} status={payload.get('status')} elapsed_s={elapsed:,.1f} swaps={payload.get('swaps')} host_rss_mib={payload.get('host_rss_mib')} peak_device_used_mib={payload.get('peak_device_used_mib')} restarts={restarts_used}", flush=True)
            return container.StepResult(returncode=0 if payload.get("status") == "MEASURED" else 1, elapsed_s=elapsed, log_path=self.log_path, tail=(str(payload.get("error") or ""),), command=f"session {self.name} request {seq}", mode="session")

    def close(self) -> None:
        """Ask a live session to stop after its last request and wait for its step to end."""
        with self.lock:
            if not self._alive():
                return
            self.seq += 1
            _write_json_atomic(self.queue / f"request_{self.seq:06d}.json", {"seq": self.seq, "stop": True})
            print(f"[SESSION stop] name={self.name} request={self.seq} launches={self.launches}", flush=True)
        assert self.thread is not None
        self.thread.join()
        print(f"[SESSION closed] name={self.name} returncode={self.step.returncode if self.step else 'none'} log={self.log_path}", flush=True)


class SessionPool:
    """One capture session per worker lane, so concurrent lanes never share a Kit process or its shader cache."""

    def __init__(self, root: Path, *, family: str, image: Path | None = None, timeout_s: float = 7200.0) -> None:
        self.root = Path(root)
        self.family = family
        self.image = image
        self.timeout_s = timeout_s
        self.sessions: dict[int, CaptureSession] = {}
        self.lock = threading.Lock()
        atexit.register(self.close)

    def for_lane(self, lane: int) -> CaptureSession:
        with self.lock:
            if lane not in self.sessions:
                self.sessions[lane] = CaptureSession(f"{self.family}_lane{lane}", self.root / f"lane{lane}", cache_name=f"capture_suite_{self.family}_lane{lane}", image=self.image, timeout_s=self.timeout_s)
            return self.sessions[lane]

    def close(self) -> None:
        for session in list(self.sessions.values()):
            session.close()


def capture(
    *,
    name: str,
    stage_path: Path,
    views: list[dict[str, Any]],
    out_dir: Path,
    log_path: Path,
    width: int,
    height: int,
    total_spp: int,
    knobs: dict[str, Any],
    exposure_mode: str,
    exposure_time_s: float,
    render_category: RenderCategory = DEFAULT_RENDER_CATEGORY,
    gallery_fill_intensity: float | None = None,
    calibration_view: str | None = None,
    exposure_scope: str = "set",
    annotators: str = "rgb,distance_to_camera,normals,semantic_segmentation,instance_segmentation",
    renderer: str = kitcontract.REFERENCE_RENDERER,
    fast_render_mode: str = kitcontract.FAST_RENDER_MODE,
    require_semantic_classes: int = 2,
    max_unlabelled_fraction: float = 0.01,
    timeout_s: float = 7200.0,
    cache: cache_lib.Cache | None = None,
    extra_flags: list[str] | None = None,
    nsys: bool = False,
    image: Path | None = None,
    launch_settings: dict[str, Any] | None = None,
    cache_family: str | None = None,
    cache_lane: int | None = None,
    lane: lanes.Lane | None = None,
    nsys_trace: str | None = None,
    nsys_vulkan_workload: str | None = None,
    samples_per_pixel_per_frame: int | None = None,
    session: CaptureSession | None = None,
) -> CaptureResult:
    """Run capture_suite as an in-allocation step, reusing a validated cache entry when every input is unchanged."""
    render_category = validate_render_category(render_category)
    # a caller that owns its fill passes it; otherwise the knob, read here, sets it
    if gallery_fill_intensity is None:
        try:
            gallery_fill_intensity = float(os.environ.get("DT_GALLERY_FILL_INTENSITY", "0"))
        except ValueError as exc:
            raise ValueError("DT_GALLERY_FILL_INTENSITY must be a finite non-negative number") from exc
    if not math.isfinite(gallery_fill_intensity) or gallery_fill_intensity < 0:
        raise ValueError(f"gallery fill intensity (argument or DT_GALLERY_FILL_INTENSITY) must be a finite non-negative number, got {gallery_fill_intensity!r}")
    if gallery_fill_intensity > 0 and render_category != "presentation":
        raise ValueError(f"gallery fill is presentation-only; got render_category={render_category!r}")
    # a cache family shares one warm Kit shader cache per worker lane across differently named launches of one scene
    kit_cache = f"capture_suite_{cache_family}_lane{cache_lane}" if cache_family and cache_lane is not None else f"capture_suite_{name}"
    started = time.perf_counter()
    image = Path(image) if image is not None else container.DEFAULT_IMAGE
    out_dir.mkdir(parents=True, exist_ok=True)
    views_path = out_dir / "views.json"
    views_path.write_text(json.dumps(views, indent=2) + "\n", encoding="utf-8")
    report_path = out_dir / "capture_report.json"
    contract = lane_contract(knobs, exposure_time_s=exposure_time_s, renderer=renderer, fast_render_mode=fast_render_mode, launch_settings=launch_settings, lane=lane, samples_per_pixel_per_frame=samples_per_pixel_per_frame)
    contract_path = out_dir / "kit_contract.json"
    contract_path.write_text(json.dumps(contract, indent=2) + "\n", encoding="utf-8")

    argv = [
        container.PYTHON, "-m", "programs.capture_suite",
        "--stage", str(stage_path), "--out-dir", str(out_dir), "--views", str(views_path),
        "--render-category", render_category, "--gallery-fill-intensity", str(gallery_fill_intensity),
        "--width", str(width), "--height", str(height), "--total-spp", str(total_spp),
        "--annotators", annotators, "--require-semantic-classes", str(require_semantic_classes), "--max-unlabelled-fraction", str(max_unlabelled_fraction),
        "--report", str(report_path), "--contract", str(contract_path),
        *exposure_flags(knobs, mode=exposure_mode, exposure_time_s=exposure_time_s, calibration_view=calibration_view, scope=exposure_scope),
        *(extra_flags or []),
    ]
    # A profiled run gets its own cache key: the .nsys-rep is part of the artifact set and an unprofiled hit must not satisfy it.
    nsys_base = out_dir / f"{name}_profile" if nsys else None
    key = cache_lib.cache_key(
        inputs=[views_path, contract_path],
        knobs={
            "stage": stage_identity(stage_path),
            "argv": cache_lib.argv_identity(argv[3:]),
            "warmup": str(knobs.get("KIT_WARMUP_STEPS", "")),
            "nsys": f"1:{nsys_trace or container.NSYS_TRACE}:{nsys_vulkan_workload or ''}" if nsys else "0",
            "renderer": renderer,
            **({"launch_settings": json.dumps(contract["launch_settings"], sort_keys=True)} if contract["launch_settings"] else {}),
        },
        image=image_identity(image),
        code=[SOURCE_ROOT / "programs" / name_ for name_ in PROGRAM_FILES if (SOURCE_ROOT / "programs" / name_).exists()],
    )
    stage_report = report.start(f"CAPTURE {name}", stage=stage_path.name, views=len(views), px=f"{width}x{height}", total_spp=total_spp, renderer=renderer, exposure_mode=exposure_mode, render_category=render_category, gallery_fill_intensity=gallery_fill_intensity, nsys=nsys, image=image.name, cache_key=key[:16])
    if cache is not None:
        hit = cache.lookup(key)
        if hit is not None:
            cache_lib.Cache.materialise(hit, out_dir, link=cache.link)
            payload = json.loads((out_dir / "capture_report.json").read_text(encoding="utf-8"))
            stage_report.done("CACHED", views=payload.get("views", 0), age_h=hit.age_s / 3600, out_dir=str(out_dir))
            rep_path = nsys_base.with_suffix(".nsys-rep") if nsys_base is not None else None
            return CaptureResult("CACHED", out_dir, report_path, payload, key, time.perf_counter() - started, nsys_rep=rep_path if rep_path is not None and rep_path.exists() else None)
    env = {"DT_KIT_CONTRACT": str(contract_path), "DT_KIT_WARMUP_STEPS": str(int(knobs.get("KIT_WARMUP_STEPS", 2)))}
    if nsys:
        env["DT_KIT_PROFILER_BACKEND"] = "nvtx"
    if session is not None:
        if nsys:
            raise ValueError("an nsys-profiled capture needs its own launch; it cannot run in a session")
        step = session.run(argv[3:], contract_path, env=env)
    else:
        step = container.run_step(
            argv,
            log_path=log_path,
            timeout_s=timeout_s,
            env=env,
            check=False,
            cache_name=kit_cache,
            nsys_report=nsys_base,
            nsys_trace=nsys_trace,
            nsys_vulkan_workload=nsys_vulkan_workload,
            image=image,
        )
    # The report written before Kit closes is the verdict; the process exit code is not, because a close that
    # outlives its window is killed by the guard after every artifact is on disk.
    payload = json.loads(report_path.read_text(encoding="utf-8")) if report_path.exists() else {}
    if payload.get("status") != "MEASURED":
        stage_report.done("FAILED", returncode=step.returncode, report_status=payload.get("status", "absent"), failure=str(payload.get("failure", "")), log=str(step.log_path))
        return CaptureResult("FAILED", out_dir, report_path, payload, key, time.perf_counter() - started, reason=f"report_status={payload.get('status', 'absent')} returncode={step.returncode} failure={payload.get('failure', '')}", log_path=step.log_path)
    rep_path: Path | None = None
    if nsys_base is not None:
        rep_path = nsys_base.with_suffix(".nsys-rep")
        if not rep_path.exists():
            stage_report.done("FAILED", returncode=step.returncode, reason=f"nsys profile requested but {rep_path.name} is absent", log=str(step.log_path))
            return CaptureResult("FAILED", out_dir, report_path, payload, key, time.perf_counter() - started, reason=f"nsys profile requested but {rep_path} was not written", log_path=step.log_path)
        print(f"[CAPTURE nsys] rep={rep_path} bytes={rep_path.stat().st_size:,}", flush=True)
    if cache is not None and cache.enabled:
        artifacts = sorted(p for p in out_dir.iterdir() if p.is_file())
        cache.store(key, artifacts, meta={"stage": str(stage_path), "views": len(views), "producer": name, "nsys": nsys}, elapsed_s=step.elapsed_s)
    stage_report.done("RENDERED", views=payload.get("views", 0), elapsed_s=step.elapsed_s, out_dir=str(out_dir))
    return CaptureResult("MEASURED", out_dir, report_path, payload, key, time.perf_counter() - started, log_path=step.log_path, nsys_rep=rep_path)


def probe_rendermode(
    *,
    name: str,
    stage_path: Path,
    out_dir: Path,
    log_path: Path,
    mode: str,
    width: int,
    height: int,
    spp_ladder: tuple[int, ...],
    repeats: int,
    knobs: dict[str, Any],
    exposure_time_s: float,
    timeout_s: float,
    samples_per_pixel_per_frame: int | None = None,
    launch_settings: dict[str, Any] | None = None,
    require_honoured: bool = True,
    fast_render_mode: str = kitcontract.FAST_RENDER_MODE,
    cache: cache_lib.Cache | None = None,
    cache_name: str | None = None,
) -> CaptureResult:
    """Run the render-mode probe as an in-allocation step and return its sidecar, reusing a cache entry when every input is unchanged."""
    started = time.perf_counter()
    out_dir.mkdir(parents=True, exist_ok=True)
    report_path = out_dir / "rendermode_probe.json"
    # The probe requests the mode under test as its own lane, so the contract writes it on both carb branches at launch.
    contract = lane_contract(
        knobs, exposure_time_s=exposure_time_s, renderer=mode, fast_render_mode=fast_render_mode,
        launch_settings=launch_settings, samples_per_pixel_per_frame=samples_per_pixel_per_frame,
    )
    contract_path = out_dir / "kit_contract.json"
    contract_path.write_text(json.dumps(contract, indent=2) + "\n", encoding="utf-8")

    argv = [
        container.PYTHON, "-m", "programs.rendermode_probe",
        "--stage", str(stage_path), "--out", str(report_path), "--out-dir", str(out_dir),
        "--mode", mode, "--width", str(width), "--height", str(height),
        "--spp-ladder", ",".join(str(rung) for rung in spp_ladder), "--repeats", str(repeats),
        "--contract", str(contract_path),
        "--require-honoured" if require_honoured else "--no-require-honoured",
    ]
    key = cache_lib.cache_key(
        inputs=[contract_path],
        knobs={
            "stage": stage_identity(stage_path),
            "argv": cache_lib.argv_identity(argv[3:]), "mode": mode, "launch_spp": str(samples_per_pixel_per_frame),
            "warmup": str(knobs.get("KIT_WARMUP_STEPS", "")),
            **({"launch_settings": json.dumps(contract["launch_settings"], sort_keys=True)} if contract.get("launch_settings") else {}),
        },
        image=image_identity(),
        code=[SOURCE_ROOT / "programs" / name_ for name_ in PROGRAM_FILES if (SOURCE_ROOT / "programs" / name_).exists()],
    )
    stage_report = report.start(f"PROBE {name}", stage=stage_path.name, mode=mode, px=f"{width}x{height}", launch_spp=samples_per_pixel_per_frame, ladder=",".join(str(rung) for rung in spp_ladder), repeats=repeats, cache_key=key[:16])
    if cache is not None:
        hit = cache.lookup(key)
        if hit is not None:
            cache_lib.Cache.materialise(hit, out_dir)
            payload = json.loads(report_path.read_text(encoding="utf-8"))
            stage_report.done("CACHED", mode_honoured=payload.get("mode_honoured"), age_h=hit.age_s / 3600, out_dir=str(out_dir))
            return CaptureResult("CACHED", out_dir, report_path, payload, key, time.perf_counter() - started)
    step = container.run_step(
        argv,
        log_path=log_path,
        timeout_s=timeout_s,
        env={"DT_KIT_CONTRACT": str(contract_path), "DT_KIT_WARMUP_STEPS": str(int(knobs.get("KIT_WARMUP_STEPS", 2)))},
        check=False,
        cache_name=cache_name or f"rendermode_probe_{name}",
    )
    payload = json.loads(report_path.read_text(encoding="utf-8")) if report_path.exists() else {}
    if payload.get("schema") == "rendermode_probe_refusal_v1":
        reason = f"{payload.get('requested_mode')} not held, /rtx/rendermode reads {payload.get('rendermode_after_binding')!r}"
        stage_report.done("FAILED", requested=payload.get("requested_mode"), held=payload.get("rendermode_after_binding"), log=str(step.log_path))
        return CaptureResult("FAILED", out_dir, report_path, payload, key, time.perf_counter() - started, reason=reason, log_path=step.log_path)
    if payload.get("schema") != "rendermode_probe_v1":
        stage_report.done("FAILED", returncode=step.returncode, log=str(step.log_path))
        return CaptureResult("FAILED", out_dir, report_path, payload, key, time.perf_counter() - started, reason=f"probe wrote no sidecar, returncode={step.returncode}", log_path=step.log_path)
    if cache is not None and cache.enabled:
        cache.store(key, sorted(p for p in out_dir.iterdir() if p.is_file()), meta={"stage": str(stage_path), "mode": mode, "producer": name}, elapsed_s=step.elapsed_s)
    stage_report.done("MEASURED", mode_honoured=payload.get("mode_honoured"), honoured=payload.get("honoured_mode"), elapsed_s=step.elapsed_s, out_dir=str(out_dir))
    return CaptureResult("MEASURED", out_dir, report_path, payload, key, time.perf_counter() - started, log_path=step.log_path)


def capture_many(requests: dict[str, dict[str, Any]], *, workers: int, on_result: Callable[[str, CaptureResult], None] | None = None) -> dict[str, CaptureResult]:
    """Run independent capture requests concurrently, report each to on_result as it finishes, and return them in request order."""
    if workers < 1:
        raise ValueError(f"capture workers must be positive, got {workers}")
    if not requests:
        return {}
    out_dirs = [Path(request["out_dir"]) for request in requests.values()]
    log_paths = [Path(request["log_path"]) for request in requests.values()]
    if len(set(out_dirs)) != len(out_dirs) or len(set(log_paths)) != len(log_paths):
        raise ValueError("parallel captures require distinct output directories and log paths")
    active_workers = min(workers, len(requests))
    started = time.perf_counter()
    print(f"[CAPTURE MANY start] requests={len(requests)} workers={active_workers}", flush=True)
    completed: dict[str, CaptureResult] = {}
    # a lane is held for the whole launch, so two concurrent launches never write one Kit cache
    lanes: queue.Queue[int] = queue.Queue()
    for lane in range(active_workers):
        lanes.put(lane)

    def run_one(request: dict[str, Any]) -> CaptureResult:
        request = dict(request)
        pool = request.pop("session_pool", None)
        if not request.get("cache_family") and pool is None:
            return capture(**request)
        lane = lanes.get()
        try:
            session = pool.for_lane(lane) if pool is not None else None
            return capture(**request, cache_lane=lane, session=session)
        finally:
            lanes.put(lane)

    with ThreadPoolExecutor(max_workers=active_workers, thread_name_prefix="capture") as pool:
        futures = {pool.submit(run_one, request): name for name, request in requests.items()}
        for future in as_completed(futures):
            name = futures[future]
            result = future.result()
            completed[name] = result
            print(
                f"[CAPTURE MANY step] name={name} status={result.status} completed={len(completed)}/{len(requests)} "
                f"elapsed_s={time.perf_counter() - started:.1f}",
                flush=True,
            )
            if on_result is not None:
                on_result(name, result)
    ordered = {name: completed[name] for name in requests}
    print(
        f"[CAPTURE MANY done] requests={len(requests)} workers={active_workers} "
        f"passed={sum(result.ok for result in ordered.values())} elapsed_s={time.perf_counter() - started:.1f}",
        flush=True,
    )
    return ordered


def publish_layer(source: Path, destination: Path) -> Path:
    """Copy a layer to its live path and prove the deployed bytes match."""
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_suffix(destination.suffix + ".tmp")
    shutil.copy2(source, temporary)
    temporary.replace(destination)
    if run.sha256_file(source) != run.sha256_file(destination):
        raise OSError(f"deployed copy differs from the run copy: {destination}")
    return destination
