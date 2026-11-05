#!/usr/bin/env python3
"""Copy the curated run images into docs/assets and assemble the progression composites."""

import csv
import hashlib
import json
import os
import shutil
import sys
from datetime import UTC, datetime
from pathlib import Path

import yaml  # the curation spec and the chain pin are data, not source literals
from PIL import Image, ImageDraw, ImageFont  # composite assembly and caption drawing

DOCS = Path(__file__).resolve().parent
TEAM = DOCS.parent


def knob(name: str, default: str) -> str:
    return os.environ.get(name, default)


SPEC = Path(knob("DT_DOCS_SPEC", str(DOCS / "doc_assets.yaml")))
ASSETS = Path(knob("DT_DOCS_ASSETS", str(DOCS / "assets")))
RUNS = Path(knob("DT_DOCS_RUNS", str(TEAM / "runs")))
MANIFEST = Path(knob("DT_DOCS_MANIFEST", str(ASSETS / "assets_manifest.csv")))
CELL_WIDTH = int(knob("DT_DOCS_CELL_WIDTH", "1280"))
PAD = int(knob("DT_DOCS_CELL_PAD", "14"))
LABEL_H = int(knob("DT_DOCS_LABEL_HEIGHT", "34"))
FONT_SIZE = int(knob("DT_DOCS_FONT_SIZE", "22"))
FONT_PATH = Path(knob("DT_DOCS_FONT", "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"))
BG = knob("DT_DOCS_BACKGROUND", "#121212")
FG = knob("DT_DOCS_LABEL_COLOUR", "#e8e8e8")
ACCENT = knob("DT_DOCS_ACCENT", "#76b900")


def sha256_of(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def load_spec(path: Path) -> dict:
    if not path.is_file():
        raise FileNotFoundError(f"curation spec missing: {path}")
    spec = yaml.safe_load(path.read_text(encoding="utf-8"))
    for key in ("chain", "copy", "composites"):
        if key not in spec:
            raise KeyError(f"curation spec {path} lacks the {key!r} section")
    return spec


def resolve_chain(spec: dict) -> dict[str, Path]:
    """Resolve every pinned week to its run directory and assert the acceptance verdict is readable."""
    resolved: dict[str, Path] = {}
    for week, run_id in spec["chain"]["weeks"].items():
        run_dir = RUNS / run_id
        report = run_dir / "reports" / "acceptance.json"
        if not report.is_file():
            raise FileNotFoundError(f"{week} run {run_id} carries no acceptance report at {report}")
        verdict = json.loads(report.read_text(encoding="utf-8"))
        counts = verdict["counts"]
        print(
            f"chain {week} run={run_id} green={verdict['green']} "
            f"PASS={counts['PASS']} FAIL={counts['FAIL']} BLOCKED={counts['BLOCKED']} report={report}",
            flush=True,
        )
        if not verdict["green"]:
            raise SystemExit(f"{week} run {run_id} is not green; the documents may only cite a green chain")
        resolved[week] = run_dir
    return resolved


def atomic_replace(tmp: Path, dest: Path) -> None:
    tmp.replace(dest)


def copy_asset(src: Path, dest: Path) -> dict[str, str]:
    if not src.is_file():
        raise FileNotFoundError(f"curated image missing: {src}")
    tmp = dest.with_suffix(dest.suffix + ".tmp")
    shutil.copyfile(src, tmp)
    atomic_replace(tmp, dest)
    digest = sha256_of(dest)
    with Image.open(dest) as image:
        size = image.size
    print(f"copy {src} -> {dest} {size[0]}x{size[1]} sha256={digest[:12]} bytes={dest.stat().st_size}", flush=True)
    return {"width": str(size[0]), "height": str(size[1]), "sha256": digest}


def load_font(size: int) -> ImageFont.FreeTypeFont:
    if not FONT_PATH.is_file():
        raise FileNotFoundError(f"caption font missing: {FONT_PATH}")
    return ImageFont.truetype(str(FONT_PATH), size)


def build_composite(spec: dict, chain: dict[str, Path], dest: Path) -> dict[str, object]:
    """Assemble one labelled grid on the project background from the run renders it names."""
    cells = spec["cells"]
    columns = int(spec.get("columns", len(cells)))
    rows = -(-len(cells) // columns)
    font = load_font(FONT_SIZE)
    sources: list[dict[str, str]] = []
    tiles: list[Image.Image] = []
    cell_h = 0
    for cell in cells:
        src = chain[cell["week"]] / cell["src"]
        if not src.is_file():
            raise FileNotFoundError(f"composite {spec['name']} cell missing: {src}")
        tile = Image.open(src).convert("RGB")
        scale = CELL_WIDTH / tile.width
        tile = tile.resize((CELL_WIDTH, max(1, round(tile.height * scale))), Image.LANCZOS)
        cell_h = max(cell_h, tile.height)
        tiles.append(tile)
        sources.append({"week": cell["week"], "path": str(src), "label": cell["label"], "sha256": sha256_of(src)})
    width = columns * CELL_WIDTH + (columns + 1) * PAD
    height = rows * (cell_h + LABEL_H) + (rows + 1) * PAD
    canvas = Image.new("RGB", (width, height), BG)
    draw = ImageDraw.Draw(canvas)
    for index, (tile, cell) in enumerate(zip(tiles, cells, strict=True)):
        column, row = index % columns, index // columns
        x = PAD + column * (CELL_WIDTH + PAD)
        y = PAD + row * (cell_h + LABEL_H + PAD)
        draw.text((x, y), cell["label"], font=font, fill=FG)
        canvas.paste(tile, (x, y + LABEL_H))
        draw.rectangle(
            [x, y + LABEL_H, x + CELL_WIDTH - 1, y + LABEL_H + tile.height - 1],
            outline=ACCENT,
            width=1,
        )
    tmp = dest.with_suffix(dest.suffix + ".tmp")
    canvas.save(tmp, format="PNG")
    atomic_replace(tmp, dest)
    digest = sha256_of(dest)
    print(
        f"composite {dest} {width}x{height} cells={len(cells)} columns={columns} "
        f"sha256={digest[:12]} bytes={dest.stat().st_size}",
        flush=True,
    )
    return {"width": width, "height": height, "sha256": digest, "sources": sources}


def write_sidecar(dest: Path, payload: dict) -> None:
    sidecar = dest.with_suffix(dest.suffix + ".sidecar.json")
    tmp = sidecar.with_suffix(sidecar.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    atomic_replace(tmp, sidecar)
    print(f"sidecar {sidecar} keys={sorted(payload)}", flush=True)


def write_manifest(rows: list[dict[str, str]]) -> None:
    columns = ["dest", "kind", "week", "run_id", "source", "width", "height", "sha256", "bytes"]
    tmp = MANIFEST.with_suffix(MANIFEST.suffix + ".tmp")
    with tmp.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)
    atomic_replace(tmp, MANIFEST)
    print(f"manifest {MANIFEST} rows={len(rows)}", flush=True)


def main() -> int:
    started = datetime.now(UTC)
    print(f"docs assets build start utc={started.isoformat()} spec={SPEC} assets={ASSETS} runs={RUNS}", flush=True)
    spec = load_spec(SPEC)
    chain = resolve_chain(spec)
    ASSETS.mkdir(parents=True, exist_ok=True)
    rows: list[dict[str, str]] = []
    print(f"copy stage start entries={len(spec['copy'])}", flush=True)
    for entry in spec["copy"]:
        src = chain[entry["week"]] / entry["src"]
        dest = ASSETS / entry["dest"]
        measured = copy_asset(src, dest)
        rows.append(
            {
                "dest": entry["dest"],
                "kind": "copy",
                "week": entry["week"],
                "run_id": chain[entry["week"]].name,
                "source": str(src),
                "width": measured["width"],
                "height": measured["height"],
                "sha256": measured["sha256"],
                "bytes": str(dest.stat().st_size),
            }
        )
    print(f"copy stage done entries={len(spec['copy'])}", flush=True)
    print(f"composite stage start entries={len(spec['composites'])}", flush=True)
    for entry in spec["composites"]:
        dest = ASSETS / entry["name"]
        measured = build_composite(entry, chain, dest)
        write_sidecar(
            dest,
            {
                "subject": " ".join(str(entry["subject"]).split()),
                "figure": entry["name"],
                "chain_job": spec["chain"]["job"],
                "columns": int(entry.get("columns", len(entry["cells"]))),
                "cell_width_px": CELL_WIDTH,
                "px": [measured["width"], measured["height"]],
                "sources": measured["sources"],
                "built_utc": started.isoformat().replace("+00:00", "Z"),
            },
        )
        rows.append(
            {
                "dest": entry["name"],
                "kind": "composite",
                "week": ",".join(sorted({c["week"] for c in entry["cells"]})),
                "run_id": ",".join(sorted({chain[c["week"]].name for c in entry["cells"]})),
                "source": ";".join(s["path"] for s in measured["sources"]),
                "width": str(measured["width"]),
                "height": str(measured["height"]),
                "sha256": str(measured["sha256"]),
                "bytes": str(dest.stat().st_size),
            }
        )
    print(f"composite stage done entries={len(spec['composites'])}", flush=True)
    write_manifest(rows)
    elapsed = (datetime.now(UTC) - started).total_seconds()
    print(
        f"docs assets build done assets={len(rows)} copies={len(spec['copy'])} "
        f"composites={len(spec['composites'])} elapsed_s={elapsed:.1f} manifest={MANIFEST}",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
