"""Retrieve original NASA planet assets and preserve their source attribution."""

import argparse
import json
import re
from pathlib import Path

from observatory.layout import package_root

study = package_root()
from observatory.common import atomic_json
from observatory.inputs import fetch

p = argparse.ArgumentParser()
p.add_argument("--attempt", required=True, type=Path)
a = p.parse_args()
root = a.attempt / "inputs/planet_models"
root.mkdir(parents=True, exist_ok=True)
config = json.loads((study / "config/observatory/observatory.json").read_text())
manifest = []
for b in config["bodies"]:
    name = b["name"]
    if name in ("Earth", "Moon", "Sun") or "spice_id" not in b:
        continue
    page = b.get("visual_source_page", f"https://science.nasa.gov/resource/{name.lower()}-3d-model/")
    fetch(page, root / f"{name}.html")
    html = (root / f"{name}.html").read_text()
    links = list(dict.fromkeys(u.split("?")[0] for u in re.findall(r'(?:href|src)=["\']([^"\']+)', html) if ".glb" in u.lower()))
    if len(links) != 1:
        raise ValueError(f"expected unique NASA glb for {name}: {links}")
    record = fetch(links[0], root / f"{name}.glb")
    manifest.append(
        {
            "body": name,
            "source_page": page,
            "asset": record,
            "credit": "NASA Visualization Technology Applications and Development",
            "purpose": "visual asset; physical dimensions and orientation from SPICE; spectral interpretation must be validated",
        }
    )
    atomic_json(root / "manifest.json", manifest)
