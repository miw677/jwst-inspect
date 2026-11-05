import json
import sys
from pathlib import Path

from observatory.common import atomic_json, kernel_directory
from observatory.inputs import fetch, shared_record
from observatory.layout import package_root

root = Path(sys.argv[1])
config = json.loads((package_root() / "config/observatory/observatory.json").read_text())
directory = kernel_directory(root, config)
# a shared raw dataset is verified against its own manifest and never written to; the attempt keeps the records
retain = fetch if directory == root / "inputs/kernels" else shared_record
records = []
for url in config["kernel_urls"]:
    records.append(retain(url, directory / url.rsplit("/", 1)[-1], {"license": "NASA NAIF SPICE public ancillary data", "role": "astrodynamics reference"}))
atomic_json(root / "inputs/kernels/manifest.json", records)
print(f"Kernels retained count={len(records)} directory={directory} manifest={root / 'inputs/kernels/manifest.json'}", flush=True)
