"""Copy the pinned surface thermal states and the inspector LWIR sheet into the attempt, check every state against its record, and write the pointer the LWIR Sensor window reads."""

import argparse
import json
import os
import shutil
import time
from pathlib import Path

from observatory.layout import package_root

study = package_root()
from dtlib import surface_thermal as st
from observatory.common import atomic_json, sha256, utc

p = argparse.ArgumentParser()
p.add_argument("--attempt", type=Path, required=True)
a = p.parse_args()
started = time.perf_counter()
config = json.loads((study / "config/observatory/observatory.json").read_text())["lwir_thermal"]
source = Path(config["states"])
manifest = source / "PUBLICATION_MANIFEST.csv"
print(f"[lwir thermal before] states={source} sheet={config['sheet']} attempt={a.attempt} retrieved_at_utc={utc()}", flush=True)
if sha256(manifest) != config["manifest_sha256"]:
    raise ValueError(f"{manifest} sha256 {sha256(manifest)} is not the pinned {config['manifest_sha256']}")
sheet = Path(config["sheet"])
if sha256(sheet) != config["sheet_sha256"]:
    raise ValueError(f"{sheet} sha256 {sha256(sheet)} is not the pinned {config['sheet_sha256']}")
pins = {t["name"]: t["source"] for t in json.loads((study / "config/observatory/reconstructed_targets.json").read_text())["targets"]}
out = a.attempt / "outputs/lwir_thermal" / source.name
if out.exists():
    shutil.rmtree(out)
out.mkdir(parents=True)
targets = {}
for name, folder in config["targets"].items():
    # contents only: the published version's read-only file and folder modes would make the attempt's copy impossible to replace on the next prepare
    (out / folder).mkdir()
    for item in sorted((source / folder).iterdir()):
        shutil.copyfile(item, out / folder / item.name)
    loaded = st.load_state(out / folder)
    built = (loaded["record"]["release"], loaded["record"]["release_sha256"])
    if name not in pins or built != (pins[name]["path"], pins[name]["sha256"]):
        raise ValueError(f"{name} thermal state was built on {built[0]} sha256 {built[1]}, the observatory pins {pins.get(name)}")
    # the state files are named so the launch closure carries them with the publication and hydration relocates them
    targets[name] = {"directory": str(out / folder), "state_json": str(out / folder / "state.json"), "state_npz_path": str(out / folder / "state.npz"),
                     "record": {k: loaded["record"][k] for k in ("schema", "target", "release", "release_sha256", "summary", "state_npz")} | {"case": loaded["record"].get("case")}}
    print(f"[lwir thermal] {name}: {loaded['record']['summary']} from {source / folder}", flush=True)
shutil.copyfile(sheet, out / sheet.name)
record = {"schema": "observatory-lwir-thermal-v1", "source": str(source), "source_manifest_sha256": config["manifest_sha256"], "sheet": str(out / sheet.name), "sheet_source": str(sheet),
          "sheet_sha256": config["sheet_sha256"], "targets": targets, "created_at": utc(), "job_id": os.environ.get("SLURM_JOB_ID"), "implementation_sha256": sha256(__file__),
          "elapsed_s": time.perf_counter() - started}
atomic_json(out / "manifest.json", record)
atomic_json(a.attempt / "outputs/lwir_thermal/latest.json", {"manifest": str(out / "manifest.json"), "manifest_sha256": sha256(out / "manifest.json"), "created_at": record["created_at"]})
print(f"[lwir thermal after] manifest={out / 'manifest.json'} targets={list(targets)} elapsed_s={record['elapsed_s']:.1f}", flush=True)
