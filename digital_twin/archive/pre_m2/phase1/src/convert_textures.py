#!/usr/bin/env python3
"""Convert model A texture maps at native resolution with a sha256 manifest; part of the Digital Twin dtkit pipeline."""
import csv
import datetime
import hashlib
import os
import sys
from pathlib import Path
import OpenImageIO as oiio

def sha256_file(path, chunk_bytes=1 << 20):
    """Return the sha256 hex digest of a file read in chunks."""
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(chunk_bytes), b""):
            h.update(chunk)
    return h.hexdigest()

def convert_texture(src_path, dst_dir, ldr_format, hdr_format):
    """Convert one texture at native resolution and return its verified manifest row."""
    is_hdr = src_path.suffix.lower() == ".hdr"
    dst_path = dst_dir / (src_path.stem + "." + (hdr_format if is_hdr else ldr_format))
    buf = oiio.ImageBuf(str(src_path))
    if buf.has_error:
        raise RuntimeError(f"decode failed for {src_path}: {buf.geterror()}")
    src_spec = buf.spec()
    for volatile in ("Software", "HostComputer", "DocumentName"):
        buf.specmod().erase_attribute(volatile)
    source_stamp = datetime.datetime.fromtimestamp(src_path.stat().st_mtime, datetime.timezone.utc).strftime("%Y:%m:%d %H:%M:%S")
    buf.specmod().attribute("DateTime", source_stamp)
    if not buf.write(str(dst_path)):
        raise RuntimeError(f"encode failed for {dst_path}: {buf.geterror()}")
    check = oiio.ImageInput.open(str(dst_path))
    if check is None:
        raise RuntimeError(f"reopen failed for {dst_path}: {oiio.geterror()}")
    dst_spec = check.spec()
    check.close()
    preserved = (src_spec.width, src_spec.height, src_spec.nchannels) == (dst_spec.width, dst_spec.height, dst_spec.nchannels)
    return {"src": src_path.name, "dst": dst_path.name, "width": src_spec.width, "height": src_spec.height,
            "channels": src_spec.nchannels, "native_resolution_preserved": preserved,
            "src_sha256": sha256_file(src_path), "dst_sha256": sha256_file(dst_path)}

def main():
    """Convert every matching texture from argv source dir into argv destination dir."""
    src_dir, dst_dir = Path(sys.argv[1]), Path(sys.argv[2])
    dst_dir.mkdir(parents=True, exist_ok=True)
    ldr_format = os.environ.get("DT_P1_TEX_LDR_FORMAT", "png")
    hdr_format = os.environ.get("DT_P1_TEX_HDR_FORMAT", "exr")
    patterns = os.environ.get("DT_P1_TEX_GLOB", "*.iff,*.hdr").split(",")
    limit = int(os.environ.get("DT_P1_TEX_LIMIT", "0"))
    priority = [s.strip() for s in os.environ.get("DT_P1_TEX_PRIORITY", "").split(",") if s.strip()]
    paths = sorted(p for pattern in patterns for p in src_dir.glob(pattern.strip()))
    paths = [p for p in paths if p.stem in priority] + [p for p in paths if p.stem not in priority]
    if limit > 0:
        paths = paths[:limit]
    if not paths:
        raise RuntimeError(f"no textures matched {patterns} under {src_dir}")
    rows = [convert_texture(p, dst_dir, ldr_format, hdr_format) for p in paths]
    manifest = dst_dir / "conversion_manifest.csv"
    with open(manifest, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    ok = sum(1 for r in rows if r["native_resolution_preserved"])
    print(f"converted {ok}/{len(rows)} maps at native resolution into {dst_dir}")
    if ok != len(rows):
        raise RuntimeError("conversion produced non-native output, see manifest")

if __name__ == "__main__":
    main()
