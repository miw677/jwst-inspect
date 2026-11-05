"""Read what a render lane asked the GPU to do from its Nsight Systems profile: pass labels, GPU time per pass, draw calls and raster kernels."""

from __future__ import annotations

import re
import sqlite3
import subprocess
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from dtlib import container

RENDER_RANGE = "rtx_render"
# Pass-label classes, tried in order; the first match wins. The renderer names its own passes, so a class is read
# from the label the renderer gave it and never inferred from an absence.
PASS_CLASSES: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("gbuffer_ray_traced", re.compile(r"\bGBuffer\b.*\bRT\b|rayGen.*GBuffer", re.I)),
    # a rasterized G-buffer has to say so: a pass that only mentions the G-buffer (GBuffer Repack) rearranges one
    ("gbuffer_rasterized", re.compile(r"(G-?Buffer|Visibility ?Buffer|Depth ?Pre-?pass).*(Raster|Draw)|Raster(ize|ization)? (G-?Buffer|Pass|Geometry|Scene)", re.I)),
    ("gbuffer_other", re.compile(r"\bG-?Buffer\b", re.I)),
    # the annotator pass, written by the SyntheticImageDataRgs ray-generation program; in Minimal it also shades the frame
    ("synthetic_ray_generated", re.compile(r"^Synthetic Image Data RT$", re.I)),
    ("reconstruction", re.compile(r"DLSS|NGX|dlssd|Ray Reconstruction", re.I)),
    ("denoising", re.compile(r"Denois|Optix", re.I)),
    ("path_tracing", re.compile(r"Path Tracing", re.I)),
    ("ray_traced_effect", re.compile(r"\bRT\b", re.I)),
    # the rtx.rasterizing plugin draws debug primitives, lines, points and selection outlines over a copied depth
    ("overlay_raster", re.compile(r"ImGui|Draw Primitive|CopyLinearDepth|Selection|Outline", re.I)),
    ("post_processing", re.compile(r"PostProcessing|Tonemap|OmniGraph Post|Bloom|Exposure", re.I)),
)
GL_DRAW = re.compile(r"^gl(Multi)?Draw(Arrays|Elements|RangeElements|MeshTasks)", re.I)
CUDA_RASTER_KERNEL = re.compile(r"raster|triangleSetup|binRaster|coarseRaster|fineRaster", re.I)


def classify(label: str) -> str:
    """The class of a renderer pass label under PASS_CLASSES, or other."""
    for name, pattern in PASS_CLASSES:
        if pattern.search(label):
            return name
    return "other"


def export_sqlite(rep: Path, *, force: bool = False) -> Path:
    """Export an .nsys-rep to SQLite beside it with the host's Nsight Systems."""
    out = rep.with_suffix(".sqlite")
    # an export is reused only when it is newer than the profile, so a probe run again over the same path is re-read
    if out.exists() and not force and out.stat().st_mtime >= rep.stat().st_mtime:
        return out
    binary = container.NSYS_HOST_ROOT / "target-linux-x64" / "nsys"
    if not binary.exists():
        binary = container.NSYS_HOST_ROOT / container.NSYS_TARGET_BIN
    done = subprocess.run([str(binary), "export", "--type", "sqlite", "--force-overwrite", "true", "--output", str(out), str(rep)], capture_output=True, text=True, check=False)
    if done.returncode != 0 or not out.exists():
        raise RuntimeError(f"nsys export failed on {rep}: {done.stderr.strip()[-400:]}")
    return out


def _tables(connection: sqlite3.Connection) -> set[str]:
    return {row[0] for row in connection.execute("select name from sqlite_master where type='table'")}


@dataclass
class Census:
    """What one profile shows: render ranges, pass labels by class, GPU time, draws and raster kernels."""

    render_ranges: int
    window_s: float
    labels: dict[str, int]
    label_gpu_ms: dict[str, float]
    classes: dict[str, int]
    class_gpu_ms: dict[str, float]
    vulkan_commands: dict[str, int]
    gl_draw_calls: int
    gl_calls: dict[str, int]
    cuda_raster_kernels: dict[str, int]
    gpu: dict[str, Any]

    def per_frame(self, name: str, frames: int) -> float:
        return self.classes.get(name, 0) / frames if frames else 0.0

    def gpu_share(self) -> dict[str, float]:
        total = sum(self.class_gpu_ms.values())
        return {name: round(ms / total, 4) for name, ms in sorted(self.class_gpu_ms.items(), key=lambda item: -item[1])} if total else {}


def census(sqlite_path: Path, *, render_range: str = RENDER_RANGE) -> Census:
    """Count labels, GPU time, draws and raster kernels inside the render ranges of one exported profile."""
    connection = sqlite3.connect(str(sqlite_path))
    tables = _tables(connection)
    strings = dict(connection.execute("select id, value from StringIds")) if "StringIds" in tables else {}
    ranges: list[tuple[int, int]] = []
    if "NVTX_EVENTS" in tables:
        for text, text_id, start, end in connection.execute("select text, textId, start, end from NVTX_EVENTS where end is not null"):
            if (text or strings.get(text_id)) == render_range:
                ranges.append((int(start), int(end)))
    ranges.sort()
    window = (ranges[0][0], ranges[-1][1]) if ranges else None

    def inside(start: int) -> bool:
        return window is None or window[0] <= start <= window[1]

    labels: Counter[str] = Counter()
    if "VULKAN_DEBUG_API" in tables:
        for text_id, start in connection.execute("select textId, start from VULKAN_DEBUG_API where textId is not null"):
            if inside(int(start)):
                labels[strings.get(text_id, f"#{text_id}")] += 1
    label_gpu: defaultdict[str, float] = defaultdict(float)
    self_gpu: defaultdict[str, float] = defaultdict(float)
    if "VULKAN_WORKLOAD" in tables:
        regions = sorted(
            ((int(start), int(end), strings.get(text_id, f"#{text_id}")) for text_id, start, end in connection.execute("select textId, start, end from VULKAN_WORKLOAD where textId is not null") if inside(int(start))),
            key=lambda region: (region[0], -region[1]),
        )
        # self time: a region's duration less its directly nested children, so every GPU millisecond is credited once
        stack: list[list[Any]] = []

        def close(entry: list[Any]) -> None:
            self_gpu[entry[2]] += max(0.0, (entry[1] - entry[0]) / 1e6 - entry[3])

        for start, end, label in regions:
            label_gpu[label] += (end - start) / 1e6
            while stack and start >= stack[-1][1]:
                close(stack.pop())
            if stack and end <= stack[-1][1]:
                stack[-1][3] += (end - start) / 1e6
            stack.append([start, end, label, 0.0])
        while stack:
            close(stack.pop())
    vulkan: Counter[str] = Counter()
    if "VULKAN_API" in tables:
        for name_id, start in connection.execute("select nameId, start from VULKAN_API"):
            name = strings.get(name_id, "")
            if name.startswith("vkCmd") and inside(int(start)):
                vulkan[name] += 1
    gl_calls: Counter[str] = Counter()
    gl_table = next((t for t in ("OPENGL_API", "OPENGL_API_TRACE") if t in tables), None)
    if gl_table:
        for name_id, start in connection.execute(f'select nameId, start from "{gl_table}"'):
            if inside(int(start)):
                gl_calls[strings.get(name_id, "")] += 1
    kernels: Counter[str] = Counter()
    if "CUPTI_ACTIVITY_KIND_KERNEL" in tables:
        for (name_id,) in connection.execute("select shortName from CUPTI_ACTIVITY_KIND_KERNEL"):
            name = strings.get(name_id, "")
            if CUDA_RASTER_KERNEL.search(name):
                kernels[name] += 1
    gpu = {}
    if "TARGET_INFO_GPU" in tables:
        row = connection.execute("select name, uuid from TARGET_INFO_GPU").fetchone()
        gpu = {"name": row[0], "uuid": row[1]} if row else {}
    classes: Counter[str] = Counter()
    class_gpu: defaultdict[str, float] = defaultdict(float)
    for label, count in labels.items():
        classes[classify(label)] += count
    for label, ms in self_gpu.items():
        class_gpu[classify(label)] += ms
    connection.close()
    return Census(
        render_ranges=len(ranges),
        window_s=(window[1] - window[0]) / 1e9 if window else 0.0,
        labels=dict(labels.most_common()),
        label_gpu_ms={k: round(v, 3) for k, v in sorted(label_gpu.items(), key=lambda item: -item[1])},
        classes=dict(classes),
        class_gpu_ms={k: round(v, 3) for k, v in class_gpu.items()},
        vulkan_commands=dict(vulkan),
        gl_draw_calls=sum(count for name, count in gl_calls.items() if GL_DRAW.search(name)),
        gl_calls=dict(gl_calls.most_common(40)),
        cuda_raster_kernels=dict(kernels),
        gpu=gpu,
    )


def signature(result: Census, *, frames: int | None = None) -> dict[str, Any]:
    """The primary-visibility signature one census shows per delivered frame (one render range each), with the evidence it rests on."""
    frames = frames or result.render_ranges
    ray_gbuffer = result.classes.get("gbuffer_ray_traced", 0)
    raster_gbuffer = result.classes.get("gbuffer_rasterized", 0)
    raster = bool(result.gl_draw_calls or result.cuda_raster_kernels or raster_gbuffer)
    # with no G-buffer pass of either kind, the frame's visibility is what the annotator ray generation resolved
    synthetic_only = not ray_gbuffer and not raster_gbuffer and result.classes.get("synthetic_ray_generated", 0) > 0
    ray = bool(ray_gbuffer or result.classes.get("path_tracing", 0) or (synthetic_only and not raster))
    if raster and not ray:
        verdict = "rasterizes"
    elif ray and not raster:
        verdict = "traces"
    elif raster and ray:
        verdict = "hybrid"
    else:
        verdict = "undetermined"
    return {
        "verdict": verdict,
        "delivered_frames": frames,
        "gbuffer_ray_traced_per_frame": round(result.per_frame("gbuffer_ray_traced", frames), 3),
        "gbuffer_rasterized_per_frame": round(result.per_frame("gbuffer_rasterized", frames), 3),
        "synthetic_ray_generated_per_frame": round(result.per_frame("synthetic_ray_generated", frames), 3),
        "reconstruction_per_frame": round(result.per_frame("reconstruction", frames), 3),
        "denoising_per_frame": round(result.per_frame("denoising", frames), 3),
        "gl_draw_calls": result.gl_draw_calls,
        "gl_draw_calls_per_frame": round(result.gl_draw_calls / frames, 3) if frames else 0.0,
        "cuda_raster_kernels": sum(result.cuda_raster_kernels.values()),
        "cuda_raster_kernels_per_frame": round(sum(result.cuda_raster_kernels.values()) / frames, 3) if frames else 0.0,
        "visibility_from_synthetic_ray_generation": synthetic_only,
        "render_ranges": result.render_ranges,
        "gpu_ms_labelled": round(sum(result.class_gpu_ms.values()), 3),
        "gpu_share": result.gpu_share(),
    }


RENDERER_LIBRARIES = (
    "deps/libnrend.so",
    "deps/librtx.rasterizing.plugin.so",
    "deps/librtx.raytracing.plugin.so",
    "deps/librtx.hydra.so",
    "deps/librtx.postprocessing.plugin.so",
    "libomni.hydra.rtx.plugin.so",
)
SHADER_NAME = re.compile(r"rtx/[A-Za-z0-9_/.]+?\.(?:hlsl|slang)|\b[A-Z][A-Za-z0-9]+Rgs\b")
SETTING_PATH = re.compile(r"^/(?:persistent/)?rtx[-a-zA-Z]*/[A-Za-z0-9_/]+")


def _strings(path: Path, minimum: int = 5) -> list[str]:
    """Printable runs of at least minimum characters in a binary, read with the host's strings(1)."""
    done = subprocess.run(["strings", "-n", str(minimum), str(path)], capture_output=True, text=True, check=True)
    return done.stdout.splitlines()


def renderer_strings(image: Path, out_dir: Path) -> dict[str, Any]:
    """Extract the RTX renderer libraries from the pinned image and read which shaders and settings they carry."""
    out_dir.mkdir(parents=True, exist_ok=True)
    listing = subprocess.run(["unsquashfs", "-l", str(image)], capture_output=True, text=True, check=True).stdout.splitlines()
    roots = sorted({line.split("/bin/")[0].removeprefix("squashfs-root/") for line in listing if "/omni.hydra.rtx-" in line and "/bin/" in line and ".shadercache." not in line})
    if len(roots) != 1:
        raise RuntimeError(f"expected one omni.hydra.rtx extension in {image}, found {roots}")
    members = [f"{roots[0]}/bin/{name}" for name in RENDERER_LIBRARIES]
    subprocess.run(["unsquashfs", "-q", "-f", "-d", str(out_dir / "x"), str(image), *members], capture_output=True, check=True)
    libraries: dict[str, Any] = {}
    shaders: dict[str, list[str]] = {}
    settings: set[str] = set()
    for member in members:
        path = out_dir / "x" / member
        if not path.is_file():
            raise FileNotFoundError(f"{member} not in {image}")
        text = _strings(path)
        name = Path(member).name
        libraries[name] = {"bytes": path.stat().st_size, "sha256": _sha256(path), "strings": len(text)}
        shaders[name] = sorted({match for line in text for match in SHADER_NAME.findall(line)})
        settings.update(match.group(0) for line in text if (match := SETTING_PATH.match(line)))
    raster_settings = sorted(path for path in settings if re.search(r"raster|gbuffer|visib|primary", path, re.I))
    raytracing = shaders["librtx.raytracing.plugin.so"]
    return {
        "extension": roots[0],
        "libraries": libraries,
        "rasterizing_plugin_shaders": shaders["librtx.rasterizing.plugin.so"],
        "gbuffer_shaders": [s for s in raytracing if re.search(r"gbuffer", s, re.I)],
        "synthetic_shaders": [s for s in raytracing if re.search(r"synthetic", s, re.I)],
        "minimal_settings": sorted(path for path in settings if "/minimal/" in path),
        "setting_paths": len(settings),
        "raster_named_setting_paths": raster_settings,
    }


def _sha256(path: Path) -> str:
    import hashlib

    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def controlled_verdicts(signatures: dict[str, dict[str, Any]], controls: dict[str, str]) -> dict[str, Any]:
    """Every lane's verdict, valid only when each control lane shows the signature it is known to have under the same instrument."""
    missing = sorted(set(controls) - set(signatures))
    if missing:
        raise KeyError(f"control lanes {missing} have no signature; a verdict without its controls is not read")
    control_rows = {lane: {"expected": expected, "observed": signatures[lane]["verdict"], "ok": signatures[lane]["verdict"] == expected} for lane, expected in controls.items()}
    controls_ok = all(row["ok"] for row in control_rows.values())
    lanes = {lane: {"verdict": signature["verdict"] if controls_ok else "unread", "observed": signature["verdict"], "control": lane in controls} for lane, signature in signatures.items()}
    return {"controls_ok": controls_ok, "controls": control_rows, "lanes": lanes}


def minimal_widget_modes(image: Path, out_dir: Path) -> dict[str, Any]:
    """The Minimal shading modes as the build's own settings widget names them, parsed from its source without running it."""
    import ast

    listing = subprocess.run(["unsquashfs", "-l", str(image)], capture_output=True, text=True, check=True).stdout.splitlines()
    members = sorted({line.removeprefix("squashfs-root/") for line in listing if line.endswith("/widgets/minimal_widgets.py") and "omni.rtx.settings.core" in line})
    if len(members) != 1:
        raise RuntimeError(f"expected one omni.rtx.settings.core minimal_widgets.py in {image}, found {members}")
    subprocess.run(["unsquashfs", "-q", "-f", "-d", str(out_dir / "x"), str(image), members[0]], capture_output=True, check=True)
    path = out_dir / "x" / members[0]
    tree = ast.parse(path.read_text(encoding="utf-8"))
    modes: dict[str, int] = {}
    setting_paths: list[str] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Assign) and any(isinstance(target, ast.Name) and target.id == "minimal_shading_modes" for target in node.targets):
            modes = ast.literal_eval(node.value)
        if isinstance(node, ast.Constant) and isinstance(node.value, str) and node.value.startswith("/rtx/"):
            setting_paths.append(node.value)
    if not modes:
        raise RuntimeError(f"no minimal_shading_modes table in {members[0]}")
    return {"source": members[0], "sha256": _sha256(path), "modes": {str(name): int(value) for name, value in modes.items()}, "settings": sorted(set(setting_paths))}
