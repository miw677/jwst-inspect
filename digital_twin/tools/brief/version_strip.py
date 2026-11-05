"""Compose one strip from a version comparison run: each published version from the same camera, or one version from several views, side by side and labelled, with a sidecar of every panel's digest and exposure."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont


def knob(name: str, default):
    """An environment knob with its documented default, cast to the default's type."""
    return type(default)(os.environ.get(name, default))


def sha256(path: Path) -> str:
    """The sha256 of a file."""
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--spec", type=Path, required=True, help="the comparison spec the run rendered, for its scene order and labels")
    parser.add_argument("--run-dir", type=Path, required=True, help="render_version_comparison.py output directory holding comparison_manifest.json")
    parser.add_argument("--view", required=True, help="one view, or a comma list whose panels a single-scene spec labels from its view_labels")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    spec = json.loads(args.spec.read_text())
    manifest = json.loads((args.run_dir / "comparison_manifest.json").read_text())
    panel_w, gap = knob("BRIEF_STRIP_PANEL_W", 1280), knob("BRIEF_GRID_GAP_PX", 16)
    font = ImageFont.truetype(knob("BRIEF_FONT", "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"), int(knob("BRIEF_GRID_LABEL_FRAC", 0.045) * panel_w * 0.75))
    print(f"[STRIP] start target={spec['target']} scenes={list(spec['scenes'])} view={args.view} run={args.run_dir} panel_w={panel_w}", flush=True)
    panels, records = [], []
    tag = manifest["lightings"][0]["name"]
    views = args.view.split(",")
    for scene in spec["scenes"]:
        capture = manifest["captures"].get(f"{tag}__{scene}" if tag else scene)
        if capture is None or capture["status"] not in ("MEASURED", "CACHED"):
            raise SystemExit(f"{scene}: no passed capture in {args.run_dir / 'comparison_manifest.json'} ({capture and capture['status']})")
        for view in views:
            image = Path(capture["out_dir"]) / f"{view}__rgb.png"
            if not image.is_file():
                raise SystemExit(f"{scene}: {image} is absent")
            panel = Image.open(image).convert("RGB")
            panel = panel.resize((panel_w, int(round(panel_w * panel.height / panel.width))), Image.LANCZOS)
            label = spec.get("view_labels", {}).get(view, view) if len(views) > 1 else spec["labels"].get(scene, scene)
            panels.append((label, panel))
            records.append({"scene": scene, "view": view, "label": label, "stage": spec["scenes"][scene]["path"] if isinstance(spec["scenes"][scene], dict) else spec["scenes"][scene],
                            "image": str(image), "image_sha256": sha256(image), "exposure_time_s": capture["exposure_time_s"].get(view), "capture_status": capture["status"]})
            print(f"[STRIP panel] {scene} {view} image={image} exposure_s={records[-1]['exposure_time_s']}", flush=True)
    # one crop for every panel, the union of each panel's subject box against its own corner background, so the versions stay comparable at a larger scale
    threshold, margin = knob("BRIEF_STRIP_SUBJECT_THRESHOLD", 12), knob("BRIEF_STRIP_CROP_MARGIN", 0.06)
    # an opening removes the specks a star field leaves in the mask, so the box is the spacecraft's and not the sky's
    speck = knob("BRIEF_STRIP_SPECK_PX", 9)
    boxes = []
    for _, panel in panels:
        pixels = np.asarray(panel, dtype=np.int16)
        mask = Image.fromarray((np.abs(pixels - pixels[0, 0]).max(axis=2) > threshold).astype(np.uint8) * 255)
        if speck > 1:
            mask = mask.filter(ImageFilter.MinFilter(speck)).filter(ImageFilter.MaxFilter(speck))
        rows, cols = np.nonzero(np.asarray(mask) > 0)
        if rows.size:
            boxes.append((cols.min(), rows.min(), cols.max(), rows.max()))
    if boxes:
        x0, y0, x1, y1 = min(b[0] for b in boxes), min(b[1] for b in boxes), max(b[2] for b in boxes), max(b[3] for b in boxes)
        pad = int(margin * max(x1 - x0, y1 - y0))
        crop = (max(0, x0 - pad), max(0, y0 - pad), min(panel_w, x1 + pad), min(panels[0][1].height, y1 + pad))
        panels = [(label, panel.crop(crop).resize((panel_w, int(round(panel_w * (crop[3] - crop[1]) / (crop[2] - crop[0])))), Image.LANCZOS)) for label, panel in panels]
        print(f"[STRIP crop] box={crop} threshold={threshold} margin={margin}", flush=True)
    label_h = int(font.size * 1.8)
    height = max(p.height for _, p in panels) + label_h + 2 * gap
    width = len(panels) * panel_w + (len(panels) + 1) * gap
    canvas = Image.new("RGB", (width, height), (0x12, 0x12, 0x12))
    draw = ImageDraw.Draw(canvas)
    for i, (label, panel) in enumerate(panels):
        x = gap + i * (panel_w + gap)
        canvas.paste(panel, (x, gap))
        draw.text((x, gap + panel.height + font.size // 3), label, fill=(0x76, 0xB9, 0x00), font=font)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    tmp = args.out.with_suffix(".tmp.png")
    canvas.save(tmp)
    tmp.replace(args.out)
    sidecar = {"schema": "jwst-brief-version-strip-v1", "crop": [int(v) for v in crop] if boxes else None, "spec": str(args.spec), "spec_sha256": sha256(args.spec), "manifest": str(args.run_dir / "comparison_manifest.json"),
               "manifest_sha256": sha256(args.run_dir / "comparison_manifest.json"), "slurm_job": manifest.get("slurm_job"), "views": views, "width": manifest.get("width"), "height": manifest.get("height"),
               "total_spp": manifest.get("total_spp"), "lightings": manifest.get("lightings"), "panels": records, "figure": args.out.name, "figure_sha256": sha256(args.out), "size_px": [width, height]}
    args.out.with_suffix(".sidecar.json").write_text(json.dumps(sidecar, indent=1) + "\n")
    print(f"[STRIP] wrote {args.out} size={width}x{height} panels={len(records)} sha={sidecar['figure_sha256'][:12]}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
