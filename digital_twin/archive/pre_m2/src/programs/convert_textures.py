#!/usr/bin/env python
"""Convert model A texture maps at native resolution and write a per-file sha256 manifest.

Native resolution is the acceptance bar: a map that comes out smaller than it went in is a failure, not a
tradeoff, so the destination spec is read back off disk and compared rather than assumed from the write call.
"""

from __future__ import annotations

import argparse
import csv
import datetime as dt
import hashlib
import sys
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import OpenImageIO as oiio

# Attributes OpenImageIO stamps from the machine and the clock, which would make a re-run produce different
# bytes for identical pixels and break the regeneration check.
VOLATILE_ATTRIBUTES = ("Software", "HostComputer", "DocumentName", "ImageHistory")


def sha256_file(path: Path, chunk_bytes: int = 1 << 20) -> str:
    """Return the sha256 of a file read in bounded chunks."""
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(chunk_bytes):
            digest.update(chunk)
    return digest.hexdigest()


@dataclass
class ConversionRow:
    """One converted map with the evidence its conversion was lossless in resolution and channel count."""

    src: str
    dst: str
    width: int
    height: int
    channels: int
    src_format: str
    dst_format: str
    native_resolution_preserved: bool
    channels_preserved: bool
    src_bytes: int
    dst_bytes: int
    src_sha256: str
    dst_sha256: str


def convert_one(src_path: Path, dst_dir: Path, *, ldr_format: str, hdr_format: str) -> ConversionRow:
    """Convert one texture at its native resolution and verify the result by reopening it."""
    is_hdr = src_path.suffix.lower() in (".hdr", ".exr")
    dst_format = hdr_format if is_hdr else ldr_format
    dst_path = dst_dir / f"{src_path.stem}.{dst_format}"

    buf = oiio.ImageBuf(str(src_path))
    if buf.has_error:
        raise RuntimeError(f"decode failed for {src_path.name}: {buf.geterror()}")
    src_spec = buf.spec()

    for attribute in VOLATILE_ATTRIBUTES:
        buf.specmod().erase_attribute(attribute)
    # Stamping the source mtime makes the output a function of the input alone, so regeneration is byte-stable.
    source_stamp = dt.datetime.fromtimestamp(src_path.stat().st_mtime, dt.UTC).strftime("%Y:%m:%d %H:%M:%S")
    buf.specmod().attribute("DateTime", source_stamp)

    if not buf.write(str(dst_path)):
        raise RuntimeError(f"encode failed for {dst_path.name}: {buf.geterror()}")

    reopened = oiio.ImageInput.open(str(dst_path))
    if reopened is None:
        raise RuntimeError(f"reopen failed for {dst_path.name}: {oiio.geterror()}")
    dst_spec = reopened.spec()
    reopened.close()

    return ConversionRow(
        src=src_path.name,
        dst=dst_path.name,
        width=src_spec.width,
        height=src_spec.height,
        channels=src_spec.nchannels,
        src_format=src_path.suffix.lstrip("."),
        dst_format=dst_format,
        native_resolution_preserved=(src_spec.width, src_spec.height) == (dst_spec.width, dst_spec.height),
        channels_preserved=src_spec.nchannels == dst_spec.nchannels,
        src_bytes=src_path.stat().st_size,
        dst_bytes=dst_path.stat().st_size,
        src_sha256=sha256_file(src_path),
        dst_sha256=sha256_file(dst_path),
    )


def discover(src_dir: Path, patterns: list[str], limit: int) -> list[Path]:
    """Select source maps by parameterized glob, in stable order."""
    found = sorted({path for pattern in patterns for path in src_dir.glob(pattern.strip())})
    if limit > 0:
        found = found[:limit]
    return found


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--src-dir", type=Path, required=True, help="directory holding the source maps")
    parser.add_argument("--dst-dir", type=Path, required=True, help="directory the converted maps are written to")
    parser.add_argument("--glob", default="*.iff,*.hdr", help="comma-separated source patterns")
    parser.add_argument("--ldr-format", default="png", help="container for non-HDR sources")
    parser.add_argument("--hdr-format", default="exr", help="container for HDR sources")
    parser.add_argument("--limit", type=int, default=0, help="convert at most this many maps, 0 for all")
    parser.add_argument("--manifest", type=Path, default=None, help="manifest path, defaults to conversion_manifest.csv in the destination")
    args = parser.parse_args(argv)

    started = time.perf_counter()
    patterns = args.glob.split(",")
    args.dst_dir.mkdir(parents=True, exist_ok=True)
    sources = discover(args.src_dir, patterns, args.limit)
    print(f"[CONVERT start] src_dir={args.src_dir} maps={len(sources)} patterns={args.glob} ldr={args.ldr_format} hdr={args.hdr_format}", flush=True)
    if not sources:
        raise RuntimeError(f"no textures matched {patterns} under {args.src_dir}")

    rows: list[ConversionRow] = []
    for index, path in enumerate(sources, start=1):
        row = convert_one(path, args.dst_dir, ldr_format=args.ldr_format, hdr_format=args.hdr_format)
        rows.append(row)
        print(
            f"[CONVERT step] map={index}/{len(sources)} src={row.src} dst={row.dst} "
            f"px={row.width}x{row.height} ch={row.channels} native={row.native_resolution_preserved} "
            f"elapsed_s={time.perf_counter() - started:,.1f}",
            flush=True,
        )

    manifest = args.manifest if args.manifest is not None else args.dst_dir / "conversion_manifest.csv"
    fieldnames = list(asdict(rows[0]).keys())
    temporary = manifest.with_suffix(".tmp")
    with temporary.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(asdict(row) for row in rows)
    temporary.replace(manifest)

    native = sum(1 for row in rows if row.native_resolution_preserved)
    channels = sum(1 for row in rows if row.channels_preserved)
    total_mib = sum(row.dst_bytes for row in rows) / 2**20
    status = "MEASURED" if native == len(rows) and channels == len(rows) else "FAILED"
    print(
        f"[CONVERT done] status={status} converted={len(rows)} native_ok={native}/{len(rows)} channels_ok={channels}/{len(rows)} "
        f"written_mib={total_mib:,.1f} manifest={manifest} elapsed_s={time.perf_counter() - started:,.1f}",
        flush=True,
    )
    if status == "FAILED":
        raise RuntimeError(f"conversion did not preserve native resolution or channels on every map, see {manifest}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
