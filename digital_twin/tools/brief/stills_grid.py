"""Tile the inspector-perspective stills into a labelled grid, optionally one target's alone, wrapped at a column count large enough to read, with a sidecar naming every tile's source, digest and tracked pose."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont


def knob(name: str, default):
    """An environment knob with its documented default, cast to the default's type."""
    return type(default)(os.environ.get(name, default))


def sha256(path: Path) -> str:
    """The sha256 of a file."""
    return hashlib.sha256(path.read_bytes()).hexdigest()


def caption(item: dict) -> str:
    """The tile's second line in plain words: the camera, its range and the light it was taken in."""
    sensor = item["sensor"]
    for side in ("Port", "Starboard"):
        sensor = sensor.removeprefix(side)
    lamps = " ".join(item.get("lamps_on") or [])
    light = "lit by its strobes" if "Strobe" in lamps else "lit by its floodlights" if lamps else "in sunlight"
    hidden = ", the area hidden from every tracked pose" if item.get("area_visible") is False else ""
    return f"{sensor.lower()}, {item['range_m']:.0f} m, {light}{hidden}"


def wrapped(text: str, font: ImageFont.FreeTypeFont, width: int) -> list[str]:
    """The text broken at spaces into lines no wider than the tile."""
    lines = [""]
    for word in text.split(" "):
        trial = f"{lines[-1]} {word}".strip()
        if font.getlength(trial) <= width or not lines[-1]:
            lines[-1] = trial
        else:
            lines.append(word)
    return lines


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stills-dir", type=Path, required=True, help="inspector_stills.py output directory holding selection.json")
    parser.add_argument("--target", help="tile only this target's stills")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--visible-only", action="store_true", help="tile only stills whose visibility probe found the area in the window, so every tile shows what its caption names")
    args = parser.parse_args()
    tile_w, columns, gap = knob("BRIEF_GRID_TILE_W", 1600), knob("BRIEF_GRID_COLUMNS", 2), knob("BRIEF_GRID_GAP_PX", 24)
    font = ImageFont.truetype(knob("BRIEF_FONT", "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"), int(knob("BRIEF_GRID_LABEL_FRAC", 0.045) * tile_w))
    chosen = json.loads((args.stills_dir / "selection.json").read_text())["chosen"]
    failures_path = args.stills_dir / "failures.json"
    failures = json.loads(failures_path.read_text()) if failures_path.is_file() else {}
    for key, reason in failures.items():
        print(f"[GRID skip] {key}: the capture failed and has no still ({reason[:200]})", flush=True)
    hidden = {k: v for k, v in chosen.items() if args.visible_only and v.get("area_visible") is False}
    for key, item in hidden.items():
        print(f"[GRID skip] {key}: no probed pose showed the area in the window (probe_visible={item.get('probe_visible')}/{item.get('probe_candidates')})", flush=True)
    rows: dict[str, list[tuple[str, dict]]] = {}
    for key in sorted(k for k in chosen if k not in failures and k not in hidden and (args.target is None or k.split("/", 1)[0] == args.target)):
        rows.setdefault(key.split("/", 1)[0], []).append((key, chosen[key]))
    if not rows:
        raise SystemExit(f"no stills for target {args.target} in {args.stills_dir / 'selection.json'}")
    print(f"[GRID] start stills={len(chosen)} targets={list(rows)} tile_w={tile_w} columns={columns} out={args.out}", flush=True)
    tiles, records = {}, []
    for target, items in rows.items():
        for key, item in items:
            name = key.split("/", 1)[1]
            image = args.stills_dir / target.lower() / "renders" / name / f"{name}__rgb.png"
            sidecar = args.stills_dir / target.lower() / f"{name}.still.sidecar.json"
            if not image.is_file() or not sidecar.is_file():
                raise SystemExit(f"{key}: still {image} or sidecar {sidecar} is absent")
            tile = Image.open(image).convert("RGB")
            tile = tile.resize((tile_w, int(round(tile_w * tile.height / tile.width))), Image.LANCZOS)
            tiles[key] = tile
            records.append({"key": key, "target": target, "area": item["area"], "sensor": item["sensor"], "range_m": item["range_m"], "error_px": item["error_px"], "et": item["et"], "lamps_on": item.get("lamps_on"), "caption": caption(item),
                            "image": str(image), "image_sha256": sha256(image), "sidecar": str(sidecar), "sidecar_sha256": sha256(sidecar)})
    tile_h = max(t.height for t in tiles.values())
    captions = {key: wrapped(caption(item), font, tile_w) for items in rows.values() for key, item in items}
    label_h = int(font.size * (1.4 + 1.2 * max(len(lines) for lines in captions.values())))
    per_row = max(min(columns, len(items)) for items in rows.values())
    # each target starts a new row and wraps at the column count, so no tile shrinks to fit a long row
    placed, row = [], 0
    for target, items in rows.items():
        for index, (key, item) in enumerate(items):
            placed.append((row + index // per_row, index % per_row, target, key, item))
        row += -(-len(items) // per_row)
    width = per_row * tile_w + (per_row + 1) * gap
    height = row * (tile_h + label_h) + (row + 1) * gap
    canvas = Image.new("RGB", (width, height), (0x12, 0x12, 0x12))
    draw = ImageDraw.Draw(canvas)
    for r, c, target, key, item in placed:
        x, y = gap + c * (tile_w + gap), gap + r * (tile_h + label_h + gap)
        canvas.paste(tiles[key], (x, y))
        draw.text((x, y + tile_h + font.size // 3), f"{target} {item['area'].replace('_', ' ')}", fill=(0x76, 0xB9, 0x00), font=font)
        for line, text in enumerate(captions[key]):
            draw.text((x, y + tile_h + font.size // 3 + int(font.size * 1.2 * (line + 1))), text, fill=(0xE8, 0xE8, 0xE8), font=font)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    tmp = args.out.with_suffix(".tmp.png")
    canvas.save(tmp)
    tmp.replace(args.out)
    sidecar = {"schema": "jwst-brief-stills-grid-v1", "selection": str(args.stills_dir / "selection.json"), "selection_sha256": sha256(args.stills_dir / "selection.json"),
               "tile_w": tile_w, "columns": per_row, "tiles": records, "failed": failures, "hidden_excluded": sorted(hidden), "figure": args.out.name, "figure_sha256": sha256(args.out), "size_px": [width, height]}
    args.out.with_suffix(".sidecar.json").write_text(json.dumps(sidecar, indent=1) + "\n")
    print(f"[GRID] wrote {args.out} size={width}x{height} tiles={len(records)} sha={sidecar['figure_sha256'][:12]}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
