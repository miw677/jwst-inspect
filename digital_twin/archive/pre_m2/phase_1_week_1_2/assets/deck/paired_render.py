"""Render the material layer's contribution as a controlled pair: the same stage, camera, lighting, and sample count, differing only in whether the authored texture bindings are composed. Produces the before/after evidence for the foundation report and the SSIM/PSNR between them."""
import hashlib
import json
import os
import re
import subprocess
import sys
import threading
import time
from pathlib import Path

P1_ROOT = Path(os.environ.get("DT_P1_P1_ROOT", "/data/groups/digital_twin/phase_1_week_1_2"))
RUN_ID = os.environ.get("DT_P1_PAIRED_RUN_ID", "20260803T211030Z_full_scientific")
RUN_ROOT = P1_ROOT / "runs" / RUN_ID
# A re-render of a later run writes into its own work directory, so the stages, job files, logs and frames of an
# earlier pair stay exactly as the figure that cites them was built from.
WORK = Path(os.environ.get("DT_P1_PAIRED_WORK", str(P1_ROOT / "assets" / "deck" / "paired_render")))
OUT = Path(os.environ.get("DT_P1_PAIRED_OUT", str(WORK / "out")))
# the pinned image and cache mount the run itself used; a different image would not be a paired comparison
CONTAINER = Path(os.environ.get("DT_P1_CAPTURE_CONTAINER", "/data/shared/containers/isaac-sim-6.0.1.sqsh"))
GRES = os.environ.get("DT_P1_PAIRED_GRES", "gpu:user:1")
PARTITION = os.environ.get("DT_P1_PAIRED_PARTITION", "interactive")
TIME_LIMIT = os.environ.get("DT_P1_PAIRED_TIME_LIMIT", "01:00:00")
TIMEOUT_S = float(os.environ.get("DT_P1_PAIRED_TIMEOUT_S", "3600"))
HEARTBEAT_S = float(os.environ.get("DT_P1_PAIRED_HEARTBEAT_S", "30"))
SPP = int(os.environ.get("DT_P1_PAIRED_SPP", "128"))
# The pair inherits the template job's camera unless one is named here. The template frames on a constant phase
# angle to the Sun, which at this epoch looks at the sunlit shield; naming the run's own solved mirror camera puts
# the surfaces the authored materials actually change in front of the lens.
SKIP_HERO = os.environ.get("DT_P1_PAIRED_SKIP_HERO", "0") == "1"
# A camera-mounted fill light, the way the run's own class-targeted views are lit. The optics sit in the shield's
# shadow at every epoch, so a frame that shows the gold is lit for visibility and is not a radiometric measurement.
# Setting this also drops the phase-angle constraint, so the azimuth is the stage's rather than the Sun's.
FILL_SOLAR_FRAC = os.environ.get("DT_P1_PAIRED_FILL_SOLAR_FRAC")
# Any other job field, as JSON, merged into both pair jobs. Lighting is the reason it exists: a directional rig
# shows the roughness, specular and normal response that a camera-mounted fill light flattens away.
JOB_JSON = os.environ.get("DT_P1_PAIRED_JOB_JSON")
# The capture authors its lights from the jobs file's defaults rather than from each job, so a rig change belongs
# here. Re-aiming the Sun is what puts light on the optics, which sit in the shield's shadow at every real epoch.
DEFAULTS_JSON = os.environ.get("DT_P1_PAIRED_DEFAULTS_JSON")
PAIR_AZ = os.environ.get("DT_P1_PAIRED_AZ")
PAIR_ELEV = os.environ.get("DT_P1_PAIRED_ELEV")
WIDTH = int(os.environ.get("DT_P1_PAIRED_WIDTH", "1920"))
HEIGHT = int(os.environ.get("DT_P1_PAIRED_HEIGHT", "1080"))

RAW_USDC = Path("/data/shared/raw/jwst_geometry/model_a/nasa-jwst-model-a.usdc")
TEXTURED_USDC = RUN_ROOT / "usd_files" / "model_a_textured.usdc"
SEMANTICS = RUN_ROOT / "usd_files" / "semantics_model_a.usda"
CAPTURE_SCRIPT = RUN_ROOT / "src" / "capture_suite.py"
# The startup contract every contained step of this run verifies itself against. The capture script reads it
# through src/kit_app.py, so a launch without it stops before the renderer starts.
KIT_CONTRACT = RUN_ROOT / "interface" / "kit_contract.json"
# the hero job of the run, reused verbatim so the pair is framed exactly as the published renders are
TEMPLATE_JOBS = RUN_ROOT / "outputs" / "capture" / "capture_jobs_lane0.json"
TEMPLATE_JOB_NAME = "annotated_reference"
# the run's own class-targeted mirror view, re-rendered on the textured stage at hero resolution
HERO_TEMPLATE = "class_view_primary_mirror_segment"
HERO_SIDE = int(os.environ.get("DT_P1_HERO_SIDE", "2560"))
# 255, not 256: on this build a sample count that is an exact multiple of 256 returns an all-black buffer while
# /rtx/pathtracing/totalSpp still reads back the requested value. Measured 2026-08-06 by bisection: 129 through 255
# and 257 through 511 all render, 256 and 512 do not. Any multiple of 256 is rejected below rather than silently shipped.
HERO_SPP = int(os.environ.get("DT_P1_HERO_SPP", "255"))
SPP_WRAP_PERIOD = int(os.environ.get("DT_P1_SPP_WRAP_PERIOD", "256"))

STAGE_TEMPLATE = '''#usda 1.0
(
    defaultPrim = "World"
    metersPerUnit = 1
    subLayers = [
        @{semantics}@
    ]
    upAxis = "Z"
)

def Xform "World"
{{
    def "Target" (
        prepend references = @{target}@</root>
    )
    {{
        over "Camera" (
            active = false
        )
        {{
        }}

        over "Cube" (
            active = false
        )
        {{
        }}

        over "Light" (
            active = false
        )
        {{
        }}

        over "env_light" (
            active = false
        )
        {{
        }}
    }}
}}
'''


def sha256_file(path, chunk_bytes=1 << 20):
    """Return the sha256 hex digest of a file read in chunks."""
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(chunk_bytes), b""):
            h.update(chunk)
    return h.hexdigest()


def usable(npy):
    """A colour frame exists and carries light. The capture step can return an all-black buffer without failing, and a black hero would ship unnoticed."""
    import numpy as np

    return npy.is_file() and float(np.load(npy)[..., :3].max()) > 0.0


def author_stages():
    """Write the two paired stages, identical except for which composition the target references."""
    stages = {}
    for label, target in (("untextured", RAW_USDC), ("textured", TEXTURED_USDC)):
        assert target.exists(), f"{target} does not exist; the pair cannot be rendered"
        path = WORK / f"paired_{label}.usda"
        text = STAGE_TEMPLATE.format(semantics=SEMANTICS, target=target)
        path.write_text(text, encoding="utf-8")
        stages[label] = path
        print(f"paired_render: authored {path.name} referencing {target.name} ({target.stat().st_size} bytes, sha {sha256_file(target)[:12]})", flush=True)
    a, b = (stages["untextured"].read_text().splitlines(), stages["textured"].read_text().splitlines())
    differing = [i for i, (x, y) in enumerate(zip(a, b)) if x != y]
    assert len(a) == len(b) and len(differing) == 1, f"the paired stages differ on {len(differing)} line(s); a controlled pair must differ on exactly the reference line"
    print(f"paired_render: the two stages differ on exactly one line, {differing[0] + 1}, which is the reference target", flush=True)
    return stages


def build_jobs(stages):
    """Write two capture job files: the ablation pair, and the hero view. They render in separate processes because the capture step sizes its render product once per process and a mid-process resolution change returns an empty colour buffer."""
    template = json.loads(TEMPLATE_JOBS.read_text())
    base = next(j for j in template["jobs"] if j["name"] == TEMPLATE_JOB_NAME)
    defaults = dict(template["defaults"])
    defaults["timings_name"] = "paired_timings.json"
    defaults["resume"] = False
    jobs = []
    for label in ("untextured", "textured"):
        job = dict(base)
        job["name"] = f"material_pair_{label}"
        job["view"] = f"material_layer_ablation_{label}"
        job["stage"] = str(stages[label])
        job["width"], job["height"], job["spp"] = WIDTH, HEIGHT, SPP
        job["annotators"] = ["rgb", "instance_id_segmentation"]
        job.pop("code_sha256", None)
        jobs.append(job)
    if DEFAULTS_JSON is not None:
        rig = json.loads(DEFAULTS_JSON)
        defaults.update(rig)
        print(f"paired_render: the authored environment carries the overrides {sorted(rig)}", flush=True)
    if JOB_JSON is not None:
        overrides = json.loads(JOB_JSON)
        for job in jobs:
            job.update(overrides)
        print(f"paired_render: both jobs carry the overrides {sorted(overrides)}", flush=True)
    if FILL_SOLAR_FRAC is not None:
        for job in jobs:
            job["fill_solar_frac"] = float(FILL_SOLAR_FRAC)
            job["rim_intensity"] = 0.0
            job["phase_angle_deg"] = None
        print(f"paired_render: camera-mounted fill at {float(FILL_SOLAR_FRAC):.2f} of solar, phase-angle framing off; "
              f"these frames show the shaded optics and are not epoch radiometry", flush=True)
    if PAIR_AZ is not None or PAIR_ELEV is not None:
        az = float(PAIR_AZ) if PAIR_AZ is not None else base["camera"]["orbit_start_deg"]
        elev = float(PAIR_ELEV) if PAIR_ELEV is not None else base["camera"]["elev_deg"]
        for job in jobs:
            job["camera"] = {"orbit_start_deg": az, "orbit_span_deg": 0, "elev_deg": elev}
            job["autofit_target_frac"] = 0.0
            job.pop("angle_search", None)
        print(f"paired_render: pair camera overridden to azimuth {az} elevation {elev}", flush=True)
    varying = {k for k in jobs[0] if jobs[0][k] != jobs[1][k]}
    assert varying == {"name", "view", "stage"}, f"the two jobs differ on {sorted(varying)}; only the stage and its labels may differ"

    hero = dict(next(j for j in template["jobs"] if j["name"] == HERO_TEMPLATE))
    hero.update({"name": "hero_mirror_textured", "view": "primary_mirror_hero", "stage": str(stages["textured"]),
                 "width": HERO_SIDE, "height": HERO_SIDE, "spp": HERO_SPP,
                 "annotators": ["rgb", "instance_id_segmentation"]})
    # the run already solved this camera; pin its answer instead of paying for the direction search again
    solved = json.loads((RUN_ROOT / "outputs" / "capture" / HERO_TEMPLATE / "frames_sidecar.json").read_text())["camera"]
    hero["camera"] = {"orbit_start_deg": solved["az_deg"], "orbit_span_deg": 0, "elev_deg": solved["elev_deg"]}
    hero["autofit_target_frac"] = 0.0
    hero.pop("angle_search", None)
    hero.pop("code_sha256", None)
    print(f"paired_render: hero job at {HERO_SIDE}x{HERO_SIDE} spp {HERO_SPP}, camera pinned to the solved azimuth {solved['az_deg']} elevation {solved['elev_deg']}", flush=True)

    for job in jobs + [hero]:
        assert job["spp"] % SPP_WRAP_PERIOD, f"{job['name']} asks for {job['spp']} samples, a multiple of {SPP_WRAP_PERIOD}, which this renderer build returns as an empty frame"

    OUT.mkdir(parents=True, exist_ok=True)
    written = {}
    for tag, group in (("pair", jobs), ("hero", [hero])):
        path = WORK / f"{tag}_jobs.json"
        path.write_text(json.dumps({"out_dir": str(OUT), "defaults": defaults, "jobs": group}, indent=2), encoding="utf-8")
        written[tag] = (path, [j["name"] for j in group])
    # Lighting moved from the job to the defaults when the run started deriving it from measured spectra, so the
    # effective value is read from the job first and the defaults second, and reported by whichever keys exist.
    def effective(key):
        return base.get(key, defaults.get(key))

    lights = ", ".join(f"{key} {effective(key)}" for key in ("sun_intensity", "dome_intensity", "earthshine_intensity",
                                                            "fill_intensity", "exposure_scale")
                       if effective(key) is not None)
    print(f"paired_render: pair at {WIDTH}x{HEIGHT} spp {SPP} seed {defaults['seed']}, camera az "
          f"{base['camera']['orbit_start_deg']} elev {base['camera']['elev_deg']}, lighting {lights}", flush=True)
    return written


def run_capture(jobs_path, tag):
    """Launch the capture step and stream it, failing loudly rather than returning on a dead job."""
    cache = Path(f"/data/shared/ov-cache/kit-6.0/{os.environ.get('USER', 'apmc5')}/paired_render")
    cache.mkdir(parents=True, exist_ok=True)
    assert KIT_CONTRACT.is_file(), f"the run has no startup contract at {KIT_CONTRACT}; the capture script needs it"
    cmd = ["srun", "-p", PARTITION, "--exact", "--ntasks=1", f"--gres={GRES}", "--cpus-per-task=8", "--mem=64G", "--time", TIME_LIMIT,
           f"--container-image={CONTAINER}", "--no-container-entrypoint", "--container-writable",
           f"--container-mounts=/data:/data,{cache}:/isaac-sim/kit/cache,/usr/share/nvidia/nvoptix.bin:/usr/share/nvidia/nvoptix.bin",
           "--container-env=CAPTURE_JOBS,ACCEPT_EULA=Y,PRIVACY_CONSENT=Y",
           "bash", "-c", f'unset CONDA_PREFIX CONDA_DEFAULT_ENV PYTHONPATH LD_LIBRARY_PATH VIRTUAL_ENV; export DT_P1_KIT_CONTRACT="{KIT_CONTRACT}"; /isaac-sim/python.sh "{CAPTURE_SCRIPT}"']
    env = dict(os.environ)
    env["CAPTURE_JOBS"] = str(jobs_path)
    log_path = WORK / f"{tag}_render.log"
    print(f"paired_render: launching {tag} on {GRES} in partition {PARTITION}, log {log_path}", flush=True)
    t0 = time.time()
    proc = subprocess.Popen(cmd, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1, start_new_session=True)
    lines, last_beat = [], time.time()
    def reader():
        for line in proc.stdout:
            lines.append(line.rstrip())
            if re.search(r"capture (job )?\S+ (frame|done|direction|autofit)", line) or "ERROR" in line or "WARN" in line:
                print(f"  capture| {line.rstrip()[:200]}", flush=True)
    thread = threading.Thread(target=reader, daemon=True)
    thread.start()
    while proc.poll() is None:
        if time.time() - t0 > TIMEOUT_S:
            os.killpg(proc.pid, 9)
            raise SystemExit(f"paired_render: exceeded {TIMEOUT_S}s, killed; last lines: {lines[-20:]}")
        if time.time() - last_beat > HEARTBEAT_S:
            last_beat = time.time()
            print(f"paired_render: still running, elapsed {time.time() - t0:.0f}s, {len(lines)} output line(s), last: {(lines[-1][:120] if lines else 'none')}", flush=True)
        time.sleep(1.0)
    thread.join(timeout=5.0)
    log_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"paired_render: capture exited {proc.returncode} after {time.time() - t0:.0f}s, {len(lines)} log line(s) at {log_path}", flush=True)
    if proc.returncode != 0:
        for line in lines[-40:]:
            print(f"  tail| {line[:200]}")
        raise SystemExit(f"paired_render: capture failed with exit {proc.returncode}")
    return time.time() - t0


SSIM_WINDOW = int(os.environ.get("DT_P1_SSIM_WINDOW", "7"))


def ssim_map(a, b, window):
    """Compute a windowed SSIM map on the GPU for two grayscale images in the 0 to 1 range."""
    # 0.01 and 0.03 are the standard SSIM stability constants from Wang et al. 2004: formula definitions, not experiment knobs.
    import cupyx.scipy.ndimage as cndi

    c1, c2 = (0.01) ** 2, (0.03) ** 2
    mu_a = cndi.uniform_filter(a, window)
    mu_b = cndi.uniform_filter(b, window)
    var_a = cndi.uniform_filter(a * a, window) - mu_a**2
    var_b = cndi.uniform_filter(b * b, window) - mu_b**2
    cov = cndi.uniform_filter(a * b, window) - mu_a * mu_b
    return ((2 * mu_a * mu_b + c1) * (2 * cov + c2)) / ((mu_a**2 + mu_b**2 + c1) * (var_a + var_b + c2))


def compare():
    """Score the pair with the run's own SSIM implementation and window, so the number sits on the same scale as the run's render-regression figures."""
    import cupy as cp
    import numpy as np

    frames = {}
    for label in ("untextured", "textured"):
        job_dir = OUT / f"material_pair_{label}"
        rgb = np.load(job_dir / "rgb_f000.npy")
        if rgb.shape[-1] == 4:
            alpha = rgb[..., 3:4].astype(np.float32) / 255.0
            rgb = (rgb[..., :3].astype(np.float32) * alpha).astype(np.uint8)
        frames[label] = rgb[..., :3]
        print(f"paired_render: {label} frame {rgb.shape} mean {rgb.mean():.2f} from {job_dir}", flush=True)
    a, b = frames["untextured"], frames["textured"]
    assert a.shape == b.shape, f"frame shapes differ, {a.shape} vs {b.shape}; the pair is not comparable"
    # instance id 0 is the empty sky; a whole-frame score is 97 percent identical black and says nothing about the material layer
    seg = np.load(OUT / "material_pair_textured" / "instance_id_segmentation_f000.npy")
    subject = seg != 0
    assert subject.any(), "the textured frame resolved no subject pixels; the pair cannot be scored"
    ga, gb = cp.asarray(a, cp.float32).mean(axis=2) / 255.0, cp.asarray(b, cp.float32).mean(axis=2) / 255.0
    ssim = ssim_map(ga, gb, SSIM_WINDOW)
    mask = cp.asarray(subject)
    mse = float(((ga - gb) ** 2).mean())
    diff = np.abs(a.astype(np.int16) - b.astype(np.int16))
    metrics = {
        "frame_ssim": float(ssim.mean()),
        "subject_ssim": float(ssim[mask].mean()),
        "frame_psnr_db": float(10.0 * np.log10(1.0 / mse)) if mse > 0 else float("inf"),
        "frame_mean_abs_diff": float(diff.mean()),
        "subject_psnr_db": float(10.0 * np.log10(1.0 / float(((ga - gb) ** 2)[mask].mean()))),
        "subject_frac_of_frame": float(subject.mean()),
        "subject_mean_abs_diff": float(diff[subject].mean()),
        "untextured_subject_mean": float(a[subject].mean()),
        "textured_subject_mean": float(b[subject].mean()),
        "untextured_mean": float(a.mean()),
        "textured_mean": float(b.mean()),
        "ssim_window": SSIM_WINDOW,
    }
    for key, value in metrics.items():
        print(f"paired_render: {key} = {value:.4f}", flush=True)
    return metrics


def main():
    WORK.mkdir(parents=True, exist_ok=True)
    print(f"paired_render: start, run {RUN_ID}, work {WORK}", flush=True)
    stages = author_stages()
    written = build_jobs(stages)
    wall_s = {}
    for tag, (jobs_path, names) in written.items():
        if tag == "hero" and SKIP_HERO:
            wall_s[tag] = 0.0
            print("paired_render: the hero job is skipped by DT_P1_PAIRED_SKIP_HERO; the ablation pair does not need it",
                  flush=True)
            continue
        if all(usable(OUT / n / "rgb_f000.npy") for n in names) and os.environ.get("DT_P1_PAIRED_RESUME", "1") == "1":
            wall_s[tag] = 0.0
            print(f"paired_render: {tag} frames already present and non-empty under {OUT}, reusing them", flush=True)
            continue
        wall_s[tag] = run_capture(jobs_path, tag)
        for n in names:
            assert usable(OUT / n / "rgb_f000.npy"), f"{n} wrote an empty colour buffer; the render did not converge"
    metrics = compare()
    sidecar = {
        "purpose": "material layer ablation: the same stage, camera, lighting, sample count and seed rendered with and without the authored texture bindings composed",
        "run_id": RUN_ID,
        "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "stages": {label: {"path": str(p), "sha256": sha256_file(p)} for label, p in stages.items()},
        "references": {"untextured": str(RAW_USDC), "textured": str(TEXTURED_USDC)},
        "render": {"width": WIDTH, "height": HEIGHT, "spp": SPP, "mode": "PathTracing", "container": str(CONTAINER), "gres": GRES, "wall_s": round(wall_s["pair"], 1)},
        "metrics": metrics,
        "hero": ({"skipped": "DT_P1_PAIRED_SKIP_HERO was set; this pass rendered the ablation pair only"} if SKIP_HERO
                 else {"stage": str(stages["textured"]), "width": HERO_SIDE, "height": HERO_SIDE, "spp": HERO_SPP,
                       "wall_s": round(wall_s["hero"], 1), "output": str(OUT / "hero_mirror_textured" / "rgb_f000.png")}),
        "outputs": {label: str(OUT / f"material_pair_{label}" / "rgb_f000.png") for label in ("untextured", "textured")},
    }
    sidecar_path = WORK / "paired_render.sidecar.json"
    sidecar_path.write_text(json.dumps(sidecar, indent=2), encoding="utf-8")
    print(f"paired_render: done in {sum(wall_s.values()):.0f}s ({', '.join(f'{k} {v:.0f}s' for k, v in wall_s.items())}), sidecar {sidecar_path}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
