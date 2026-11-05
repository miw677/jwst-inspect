"""Replace a hydrated attempt's links into its source publication with its own verified files, then verify every raw input against that publication's manifest, so the attempt keeps its inputs when the publication is replaced."""

import argparse
import json
import os
import shutil
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

from observatory.common import atomic_json, knob, sha256, shared_input_subjects, utc


def own(link, target, entry):
    """Hard-link on the same device, otherwise copy beside the link; the copy replaces the link only once its digest matches the manifest."""
    temporary = link.with_name(f".{link.name}.materializing")
    try:
        os.link(target, temporary)
        mode = "hard_link"
    except OSError:
        shutil.copyfile(target, temporary)
        mode = "copy"
    if temporary.stat().st_size != entry["bytes"] or sha256(temporary) != entry["sha256"]:
        temporary.unlink()
        raise ValueError(f"materialized {target} does not match the publication manifest")
    os.replace(temporary, link)
    return mode


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--attempt", required=True, type=Path)
    parser.add_argument("--publication", required=True, type=Path, help="the published package the attempt was hydrated from")
    args = parser.parse_args(argv)
    attempt, publication = args.attempt.resolve(), args.publication.resolve()
    if not (attempt / "attempt.json").is_file():
        raise SystemExit(f"refused: {attempt} is not an allocated attempt root")
    workers = int(knob("OBS_MATERIALIZE_WORKERS", 8))
    manifest = json.loads((publication / "handoff/manifest.json").read_text())["files"]
    payload = publication / "attempt"
    started = time.perf_counter()
    # a subject the package reads from a shared raw dataset is never owned by the attempt; hydration leaves it out
    shared = shared_input_subjects(attempt)
    links = [path for path in sorted(attempt.rglob("*")) if path.is_symlink() and Path(os.readlink(path)).is_relative_to(payload)]
    stray = [str(path) for path in links if path.relative_to(attempt).parts[:1] == ("inputs",) and path.relative_to(attempt).parts[1:2] and path.relative_to(attempt).parts[1] in shared]
    if stray:
        raise SystemExit(f"refused: {len(stray)} links into the publication sit under subjects read from shared raw datasets {sorted(shared)}, first {stray[:3]}; hydrate a fresh attempt")
    print(f"Materialize start attempt={attempt} publication={publication} links={len(links)} workers={workers}", flush=True)
    modes = {}
    with ThreadPoolExecutor(workers) as pool:
        futures = {
            pool.submit(own, link, Path(os.readlink(link)), manifest["attempt/" + str(Path(os.readlink(link)).relative_to(payload))]): link for link in links
        }
        for index, future in enumerate(as_completed(futures), 1):
            mode = future.result()
            modes[mode] = modes.get(mode, 0) + 1
            if index % int(knob("OBS_MATERIALIZE_PROGRESS_FILES", 200)) == 0 or index == len(links):
                print(f"Materialize {index}/{len(links)} files modes={modes} elapsed_s={time.perf_counter() - started:.0f}", flush=True)
    # every raw input the publication carries must now be the attempt's own file with the published digest
    raw = {rel[len("attempt/") :]: entry for rel, entry in manifest.items() if rel.startswith("attempt/inputs/") and not rel.endswith(".json") and Path(rel).parts[2] not in shared}
    remaining = [str(path.relative_to(attempt)) for path in sorted((attempt / "inputs").rglob("*")) if path.is_symlink()]

    def verify(relative):
        path = attempt / relative
        return relative, path.is_file() and not path.is_symlink() and path.stat().st_size == raw[relative]["bytes"] and sha256(path) == raw[relative]["sha256"]

    with ThreadPoolExecutor(workers) as pool:
        checked = dict(pool.map(verify, sorted(raw)))
    mismatched = sorted(relative for relative, good in checked.items() if not good)
    receipt = {
        "schema": "observatory-materialized-inputs-v1",
        "utc": utc(),
        "attempt": str(attempt),
        "publication": str(publication),
        "links_replaced": len(links),
        "modes": modes,
        "raw_inputs_verified": len(checked) - len(mismatched),
        "raw_inputs_mismatched": mismatched[:50],
        "links_remaining": remaining[:50],
        "shared_subjects": {subject: str(path) for subject, path in shared.items()},
        "job_id": os.environ.get("SLURM_JOB_ID"),
        "elapsed_s": time.perf_counter() - started,
        "rule": "each raw input the publication carries is the attempt's own file, byte-identical to the published manifest entry, except the subjects read from shared raw datasets, which hydration verified against the shared manifest",
    }
    atomic_json(attempt / "logs/materialize_raw_links.json", receipt)
    print(
        f"Materialize done replaced={len(links)} verified={receipt['raw_inputs_verified']}/{len(raw)} mismatched={len(mismatched)} links_remaining={len(remaining)} receipt={attempt / 'logs/materialize_raw_links.json'}",
        flush=True,
    )
    return 1 if mismatched or remaining else 0


if __name__ == "__main__":
    raise SystemExit(main())
