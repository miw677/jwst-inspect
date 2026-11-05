"""One render stage for the weeks: views, Kit contract, cache lookup, the in-allocation capture step, and the cache store."""

from __future__ import annotations

import json
import shutil
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from pxr import Usd

from dtlib import cache as cache_lib
from dtlib import container, kitcontract, report, run
from programs.exposure import ExposureSettings

PROGRAM_FILES = ("capture_suite.py", "kit_app.py", "exposure.py", "imagestats.py", "devicemem.py", "lod_sweep.py", "nvtxranges.py")
SOURCE_ROOT = Path(__file__).resolve().parents[1]


def rig_views(path: Path, *, names: tuple[str, ...] = ()) -> list[dict[str, Any]]:
    """Load the published canonical camera rig, optionally selecting named views in the given order, so every week captures through the same transforms."""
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
    """Build the exposure settings a week declares from its resolved knobs."""
    return ExposureSettings(
        tonemap_op=int(values["EXPOSURE_TONEMAP_OP"]),
        film_iso=float(values["EXPOSURE_FILM_ISO"]),
        f_number=float(values["EXPOSURE_F_NUMBER"]),
        responsivity=float(values["EXPOSURE_RESPONSIVITY"]),
        srgb_to_gamma=bool(values["EXPOSURE_SRGB_TO_GAMMA"]),
        exposure_time_s=float(exposure_time_s),
    )


def exposure_flags(values: dict[str, Any], *, mode: str, exposure_time_s: float, calibration_view: str | None = None, scope: str | None = "set") -> list[str]:
    """Translate the week's exposure knobs into capture_suite flags; scope None omits the scope and calibration flags that lod_sweep does not take."""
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
    calibration_view: str | None = None,
    exposure_scope: str = "set",
    annotators: str = "rgb,distance_to_camera,normals,semantic_segmentation,instance_segmentation",
    require_semantic_classes: int = 2,
    max_unlabelled_fraction: float = 0.01,
    timeout_s: float = 7200.0,
    cache: cache_lib.Cache | None = None,
    extra_flags: list[str] | None = None,
    nsys: bool = False,
) -> CaptureResult:
    """Run capture_suite as an in-allocation step, reusing a validated cache entry when every input is unchanged."""
    started = time.perf_counter()
    out_dir.mkdir(parents=True, exist_ok=True)
    views_path = out_dir / "views.json"
    views_path.write_text(json.dumps(views, indent=2) + "\n", encoding="utf-8")
    report_path = out_dir / "capture_report.json"
    exposure = exposure_from_knobs(knobs, exposure_time_s=exposure_time_s)
    contract = kitcontract.build(exposure=exposure, denoiser=bool(knobs["RENDER_DENOISER"]), experience=str(knobs["KIT_EXPERIENCE"]))
    contract_path = out_dir / "kit_contract.json"
    contract_path.write_text(json.dumps(contract, indent=2) + "\n", encoding="utf-8")

    argv = [
        container.PYTHON, "-m", "programs.capture_suite",
        "--stage", str(stage_path), "--out-dir", str(out_dir), "--views", str(views_path),
        "--width", str(width), "--height", str(height), "--total-spp", str(total_spp),
        "--annotators", annotators, "--require-semantic-classes", str(require_semantic_classes), "--max-unlabelled-fraction", str(max_unlabelled_fraction),
        "--report", str(report_path), "--contract", str(contract_path),
        *exposure_flags(knobs, mode=exposure_mode, exposure_time_s=exposure_time_s, calibration_view=calibration_view, scope=exposure_scope),
        *(extra_flags or []),
    ]
    # A profiled run gets its own cache key: the .nsys-rep is part of the artifact set and an unprofiled hit must not satisfy it.
    nsys_base = out_dir / f"{name}_profile" if nsys else None
    key = cache_lib.cache_key(
        inputs=[*stage_inputs(stage_path), views_path],
        knobs={"argv": " ".join(argv[3:]), "warmup": str(knobs.get("KIT_WARMUP_STEPS", "")), "nsys": "1" if nsys else "0"},
        image=image_identity(),
        code=[SOURCE_ROOT / "programs" / name_ for name_ in PROGRAM_FILES if (SOURCE_ROOT / "programs" / name_).exists()],
    )
    stage_report = report.start(f"CAPTURE {name}", stage=stage_path.name, views=len(views), px=f"{width}x{height}", total_spp=total_spp, exposure_mode=exposure_mode, nsys=nsys, cache_key=key[:16])
    if cache is not None:
        hit = cache.lookup(key)
        if hit is not None:
            cache_lib.Cache.materialise(hit, out_dir)
            payload = json.loads((out_dir / "capture_report.json").read_text(encoding="utf-8"))
            stage_report.done("CACHED", views=payload.get("views", 0), age_h=hit.age_s / 3600, out_dir=str(out_dir))
            rep_path = nsys_base.with_suffix(".nsys-rep") if nsys_base is not None else None
            return CaptureResult("CACHED", out_dir, report_path, payload, key, time.perf_counter() - started, nsys_rep=rep_path if rep_path is not None and rep_path.exists() else None)
    env = {"DT_KIT_CONTRACT": str(contract_path), "DT_KIT_WARMUP_STEPS": str(int(knobs.get("KIT_WARMUP_STEPS", 2)))}
    if nsys:
        env["DT_KIT_PROFILER_BACKEND"] = "nvtx"
    step = container.run_step(
        argv,
        log_path=log_path,
        timeout_s=timeout_s,
        env=env,
        check=False,
        cache_name="capture_suite",
        nsys_report=nsys_base,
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
    if cache is not None:
        artifacts = sorted(p for p in out_dir.iterdir() if p.is_file())
        cache.store(key, artifacts, meta={"stage": str(stage_path), "views": len(views), "producer": name, "nsys": nsys}, elapsed_s=step.elapsed_s)
    stage_report.done("RENDERED", views=payload.get("views", 0), elapsed_s=step.elapsed_s, out_dir=str(out_dir))
    return CaptureResult("MEASURED", out_dir, report_path, payload, key, time.perf_counter() - started, log_path=step.log_path, nsys_rep=rep_path)


def publish_layer(source: Path, destination: Path) -> Path:
    """Copy a layer to its live path and prove the deployed bytes match."""
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_suffix(destination.suffix + ".tmp")
    shutil.copy2(source, temporary)
    temporary.replace(destination)
    if run.sha256_file(source) != run.sha256_file(destination):
        raise OSError(f"deployed copy differs from the run copy: {destination}")
    return destination
