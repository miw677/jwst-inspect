"""Assemble the Group 2 trajectory dataset from the U2 handoff packages of gate flights (``--u2-export``).

A gate flight flown with ``--u2-handoff`` leaves a native package (schema ``group3-u2-native-package-v2``) beside its
run. The package's ``episode_0001/`` files carry the per-step truth state, the policy observations, the commands and
the events, and name no private directory; its manifests and the copied run records do name the scratch and home
directories they came from, which the workstation's publisher refuses. The dataset therefore keeps the episode files
of every green flight, one copy of the contract, the inspector's camera mount computed from the pinned Group 1
profile, an index, a data card and the publisher's reproduction record. Nothing here flies or renders anything; it
copies what the recorder wrote and says where it came from.
"""

from __future__ import annotations

import csv
import hashlib
import json
import re
import shutil
from pathlib import Path
from typing import Any

from qualify import recipe

REPOSITORY = "https://gitlab.com/gwen-sarapata/jwst_inspect-autonomous"   # the team's primary repository
REPRODUCE_SCHEMA = "jwst-asset-reproduce-v1"
DATASET_SCHEMA = "group3-u2-trajectory-dataset-v1"
CAMERA_SCHEMA = "group3-inspector-camera-v1"
SHARED_ASSETS = Path("/data/shared/assets")
# The publisher's rule: no delivered file may name a scratch or home directory. The token runs to the end of the
# path so that a path under an allowed root (the shared assets tree the record is permitted to cite) can be exempted.
PRIVATE_PATH = re.compile(r"/(?:data/scratch|home)/[A-Za-z0-9_.][A-Za-z0-9_./-]*")
EPISODE_FILES = ("truth_state.csv", "observations.csv", "commands.csv", "events.csv", "controller_inputs.jsonl", "episode.json")
REQUIRED_EPISODE_FILES = ("truth_state.csv", "events.csv", "episode.json")
TEXT_SUFFIXES = {".csv", ".json", ".jsonl", ".md", ".txt"}
INDEX_FIELDS = ("name", "scene", "seed", "abort_injected", "abort_success", "steps", "coverage", "time_to_target_s",
                "min_range_m", "events", "byte_identical", "u2_validation", "telemetry_sha256", "job_id")
# The runtime asset entries (interface/runtime_assets.json) each scene's flights read; the simple scene reads none.
SCENE_INPUTS = {"jwst": ("jwst", "inspector", "inspector_spec", "jwst_regions"),
                "roman": ("roman", "inspector", "inspector_spec", "roman_regions"),
                "simple": ()}
SNAPSHOT_PREFIX = "group1/files/"
# Group 1's source frame maps to the body frame through Rz(90 deg): source +Y is body -X (group1_inspector.py).
SOURCE_TO_BODY = ((0.0, -1.0, 0.0), (1.0, 0.0, 0.0), (0.0, 0.0, 1.0))
CAMERA_MOUNT = "PortNavigation"
EXPECTED_BORESIGHT_BODY = (-1.0, 0.0, 0.0)   # flight_math.compute_camera_pointing: the boresight follows body -X


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _matmul(a, b):
    return tuple(tuple(sum(a[i][k] * b[k][j] for k in range(3)) for j in range(3)) for i in range(3))


def _matvec(a, v):
    return tuple(sum(a[i][k] * v[k] for k in range(3)) for i in range(3))


def camera_record(tree: Path) -> dict[str, Any]:
    """The inspector camera's mount and optics in Group 3's body frame, from the pinned Group 1 profile in ``tree``.

    ``camera_to_body_rotation`` and ``position_body_m`` are column-vector transforms: they rotate a camera-frame vector
    into the body frame and place the optical centre in the body frame. The camera frame is the USD camera's (+X right,
    +Y up, optical axis -Z). At a truth row with position p and body-to-target quaternion q, the camera pose in the
    target frame is R_cam = R(q) @ camera_to_body_rotation and p_cam = p + R(q) @ position_body_m.
    """
    profile_path = tree / "autonomous/src/jwst_code/interface/group1/group1_scene/inspector_profile.json"
    profile = json.loads(profile_path.read_text(encoding="utf-8"))
    camera = profile["camera"]
    mount = next(m for m in camera["mounts"] if m["name"] == CAMERA_MOUNT)
    rotation = _matmul(SOURCE_TO_BODY, tuple(tuple(float(x) for x in row) for row in mount["camera_to_body_rotation"]))
    position = _matvec(SOURCE_TO_BODY, tuple(float(x) for x in mount["position_body_m"]))
    return {
        "schema": CAMERA_SCHEMA, "profile": profile.get("profile"), "profile_source_sha256": profile.get("source_sha256"),
        "mount": CAMERA_MOUNT, "source_prim": mount.get("source_prim"),
        "frames": {
            "body": "Group 3 body frame, the frame truth_state.csv's quaternion (xyzw, body-to-target) rotates from",
            "camera": "USD camera frame: +X right, +Y up, optical axis -Z",
            "composition": "R_cam_target = R(q) @ camera_to_body_rotation; p_cam_target = p + R(q) @ position_body_m",
        },
        "camera_to_body_rotation": [list(row) for row in rotation], "position_body_m": list(position),
        "boresight_body": list(_matvec(rotation, (0.0, 0.0, -1.0))), "up_body": list(_matvec(rotation, (0.0, 1.0, 0.0))),
        "resolution_pixels": camera["resolution_pixels"], "pixel_pitch_m": camera["pixel_pitch_m"],
        "focal_length_m": camera["focal_length_m"], "intrinsics_pixels": camera["intrinsics_pixels"],
        "horizontal_fov_rad": camera["horizontal_fov_rad"], "vertical_fov_rad": camera["vertical_fov_rad"],
        "maximum_rate_hz": camera.get("maximum_rate_hz"), "resolved": camera.get("resolved"),
        "reference_hardware": camera.get("reference_hardware"), "unmodeled": camera.get("unmodeled"),
    }


def shared_inputs(tree: Path, scene: str, *, shared_root: Path | None = None) -> tuple[list[dict[str, Any]], list[str]]:
    """The pinned shared files the scene's flights read, hashed where readable; a problem for each one that is not.

    The flights read the team's runtime snapshot (``interface/runtime_assets.json``), relocated copies of these
    pinned versions whose USD layers differ only in rewritten reference paths; the originals under the shared
    assets tree are what the publisher can verify.
    """
    shared_root = SHARED_ASSETS if shared_root is None else shared_root
    manifest = json.loads((tree / "autonomous/src/jwst_code/interface/runtime_assets.json").read_text(encoding="utf-8"))
    inputs: list[dict[str, Any]] = []
    problems: list[str] = []
    for name in SCENE_INPUTS.get(scene, ()):
        relative = str(manifest.get("entries", {}).get(name, ""))
        if not relative.startswith(SNAPSHOT_PREFIX):
            problems.append(f"runtime asset {name} is not a shared asset path: {relative!r}")
            continue
        path = shared_root / relative[len(SNAPSHOT_PREFIX):]
        digest = _sha256(path) if path.is_file() else None
        if digest is None:
            problems.append(f"input not readable here: {path}")
        inputs.append({"path": str(path), "sha256": digest, "runtime_asset": name})
    return inputs, problems


def private_path_hits(root: Path, *, allowed: tuple[str, ...] = ()) -> dict[str, int]:
    """Text files under ``root`` that name a scratch or home directory, with the number of mentions.

    Paths under an ``allowed`` root are not counted: the reproduction record cites its pinned inputs under the shared
    assets tree, and when that tree is itself placed under a scratch path (as the tool's tests do) those citations are
    permitted, not leaks.
    """
    hits: dict[str, int] = {}
    for path in sorted(p for p in root.rglob("*") if p.is_file() and p.suffix in TEXT_SUFFIXES):
        try:
            found = PRIVATE_PATH.findall(path.read_text(encoding="utf-8", errors="replace"))
        except OSError:
            continue
        count = sum(1 for token in found if not any(token.startswith(prefix.rstrip("/") + "/") or token == prefix.rstrip("/")
                                                   for prefix in allowed))
        if count:
            hits[path.relative_to(root).as_posix()] = count
    return hits


def package_path(run_dir: Path) -> Path | None:
    """Where the flight's manifest says its U2 package went (the wrapper asks for ``<run>/u2_handoff``)."""
    try:
        manifest = json.loads((run_dir / "manifest.json").read_text(encoding="utf-8"))
        recorded = ((manifest.get("runtime") or {}).get("u2_handoff") or {}).get("path")
    except (OSError, ValueError):
        recorded = None
    candidate = Path(recorded) if recorded else run_dir / "u2_handoff"
    return candidate if candidate.is_dir() else None


def reproduce_record(*, identity: dict[str, Any], scene: str, activate: str, run_record: str,
                     inputs: list[dict[str, Any]], baseline: dict[str, Any], included: int) -> dict[str, Any]:
    """The publisher's record: canonical commit, the clean-clone command, the environment, pinned inputs, the job."""
    environment = str(Path(activate).parent.parent) if activate.endswith("/bin/activate") else activate
    tag = (baseline.get("baseline") or {}).get("tag", "")
    return {
        "schema": REPRODUCE_SCHEMA, "repository": REPOSITORY, "commit": identity.get("head_full") or identity.get("head", ""),
        "entry_point": f"cd autonomous/src/jwst_code && python -m launchers.run_qualify --u2-export {scene}",
        "environment": environment,
        "inputs": [{"path": item["path"], "sha256": item["sha256"]} for item in inputs],
        "run_record": run_record,
        "note": (f"{included} gate flights on the {scene} scene with the Group 2 handoff export on; every included flight's "
                 f"telemetry.csv and episodes.csv are byte-identical to baseline {tag} where the baseline covers the scene, "
                 "and every package passed the validator it ships. The flights read the team's runtime snapshot of the "
                 "pinned inputs above (interface/runtime_assets.json), relocated copies whose only differences are "
                 "rewritten USD reference paths."),
    }


def data_card(*, scene: str, identity: dict[str, Any], baseline: dict[str, Any], rows: list[dict[str, Any]],
              excluded: list[dict[str, Any]], camera: dict[str, Any] | None, run_record: str) -> str:
    """The README a Group 2 reader opens first: what the files are, how they were made, how to read them."""
    nominal = [r for r in rows if r["abort_injected"] != "True"]
    aborts = [r for r in rows if r["abort_injected"] == "True"]
    tag = (baseline.get("baseline") or {}).get("tag", "")
    bore = camera.get("boresight_body") if camera else None
    lines = [
        f"# Group 3 flight trajectories for Group 2: `{scene}` scene, commit `{identity.get('head', '')}`", "",
        (f"Scripted inspection flights of the qualification gate's seeds, recorded step by step at {recipe.FLIGHT_ENVIRONMENT.get('MAX_STEPS')} "
         "steps of 0.1 s each, as the Group 2 handoff export writes them (schema `group3-u2-native-package-v2`, see `contract.json`). "
         f"{len(rows)} flights: {len(nominal)} nominal and {len(aborts)} with one abort injected at step {recipe.ABORT_TRIGGER_STEP} "
         "(every fifth seed), after which the vehicle retreats to its abort clearance and holds there. No images: these flights "
         "flew headless; the trajectories are what a renderer needs to place the inspector's camera where a real flight put it."), "",
        "## Provenance", "",
        (f"- Repository `{REPOSITORY}`, commit `{identity.get('head_full') or identity.get('head', '')}`; command in `REPRODUCE.json`; "
         f"Slurm record `{run_record}`."),
        (f"- Baseline `{tag}`: where the baseline covers the scene, every included flight's `telemetry.csv` and `episodes.csv` are "
         "byte-identical to it (the export records the flight without changing it), so these are the gate's own flights."),
        "- Every package passed the validator it ships (`tools/u2_native_validation.py`); the counts are in `index.csv`.",
        ("- The complete native packages (manifests, run records, validator) stay with the run records of the qualification; "
         "they name private directories, which the shared tree does not accept, so only the episode files are here."), "",
        "## Layout", "", "```text",
        "README.md            this card",
        "REPRODUCE.json       the publisher's reproduction record",
        "contract.json        the package contract: fields, units, timing, permitted use",
        "camera.json          the inspector camera's mount and optics in the body frame",
        "index.csv            one row per flight: seed, abort flag, outcome, byte identity, validator counts",
        f"flights/{scene}-<seed>/  truth_state.csv observations.csv commands.csv events.csv controller_inputs.jsonl episode.json",
        "```", "",
        "## Conventions", "",
        "- Frame: the target's mission frame, metres, radians, seconds (`episode.json`: `coordinate_frame`, `units`).",
        ("- `truth_state.csv`: one row per state s0..sN (`step`, `t_sim_s`), position `position_*_m`, attitude `quaternion_*` "
         "in xyzw order rotating body-frame vectors into the target frame, linear and angular velocity, `phase`."),
        ("- `events.csv`: phase changes, navigation goals, abort trigger and completion, episode start and end, with the step "
         "and simulation time of each."),
        ("- `observations.csv` and `commands.csv`: the policy's pre-step input and the commanded and applied wrench; "
         "truth-derived, no perception model (`contract.json`: `state_source`)."),
    ]
    if camera:
        lines += [
            (f"- Camera (`camera.json`, mount `{camera.get('mount')}` of profile `{camera.get('profile')}`): optical axis along body "
             f"{bore}, optical centre at {[round(x, 4) for x in camera.get('position_body_m', [])]} m in the body frame; "
             f"{camera.get('resolution_pixels')} pixels, focal length {camera.get('focal_length_m')} m, pixel pitch "
             f"{camera.get('pixel_pitch_m')} m, intrinsics in pixels. Camera frame +X right, +Y up, looking down -Z; "
             "R_cam_target = R(q) @ camera_to_body_rotation and p_cam_target = p + R(q) @ position_body_m."),
        ]
    lines += [
        "", "## Reading the files", "",
        "From the repository at the commit above, without Torch or Isaac:", "", "```bash",
        f"python -m interface.group2.u2_handoff consume flights/{scene}-050 --window 10", "```", "",
        ("`index.csv` lists every flight with its seed, whether the abort was injected and completed, final coverage, "
         "closest approach, the byte-identity result and the validator counts."), "",
    ]
    if excluded:
        lines += ["## Not included", ""] + [f"- `{item['name']}`: " + "; ".join(item.get("reasons", [])) for item in excluded] + [""]
    lines += ["Questions and requests: Group 3's issue board in the repository above.", ""]
    return "\n".join(lines)


def assemble(root: Path, dataset: Path, flights, block: dict[str, Any], *, tree: Path, identity: dict[str, Any],
             baseline: dict[str, Any], scene: str, activate: str, run_record: str,
             shared_root: Path | None = None) -> dict[str, Any]:
    """Copy the episode files of every green flight under ``root`` into ``dataset`` with contract, camera, index, card and record."""
    (dataset / "flights").mkdir(parents=True, exist_ok=True)
    problems: list[str] = []
    excluded: list[dict[str, Any]] = []
    rows: list[dict[str, Any]] = []
    contract_hash: str | None = None
    for flight in flights:
        record = (block.get("runs") or {}).get(flight.name, {})
        judgement, summary = record.get("judgement") or {}, record.get("summary") or {}
        if not judgement.get("green"):
            excluded.append({"name": flight.name, "reasons": judgement.get("reasons") or ["not judged"]})
            continue
        package = package_path(root / flight.directory)
        episode = package / "episode_0001" if package else None
        if episode is None or not episode.is_dir():
            excluded.append({"name": flight.name, "reasons": ["no U2 package with episode_0001 beside the run"]})
            problems.append(f"{flight.name}: judged green but its package has no episode_0001")
            continue
        target = dataset / "flights" / flight.name
        target.mkdir(exist_ok=True)
        copied = []
        for name in EPISODE_FILES:
            if (episode / name).is_file():
                shutil.copy2(episode / name, target / name)
                copied.append(name)
        missing = [name for name in REQUIRED_EPISODE_FILES if name not in copied]
        if missing:
            problems.append(f"{flight.name}: episode files missing: {', '.join(missing)}")
        contract = package / "contract.json"
        if not contract.is_file():
            problems.append(f"{flight.name}: package has no contract.json")
        else:
            digest = _sha256(contract)
            if contract_hash is None:
                shutil.copy2(contract, dataset / "contract.json")
                contract_hash = digest
            elif digest != contract_hash:
                problems.append(f"{flight.name}: contract.json differs from the first package's")
        rows.append({
            "name": flight.name, "scene": flight.scene, "seed": flight.seed, "abort_injected": str(flight.abort),
            "abort_success": summary.get("abort_success"), "steps": summary.get("steps"), "coverage": summary.get("coverage"),
            "time_to_target_s": summary.get("time_to_target_s"), "min_range_m": summary.get("min_range_m"),
            "events": summary.get("events"), "byte_identical": judgement.get("byte_identical"),
            "u2_validation": summary.get("u2_validation", ""), "telemetry_sha256": summary.get("telemetry_sha256"),
            "job_id": record.get("job_id"),
        })
    camera: dict[str, Any] | None = None
    try:
        camera = camera_record(tree)
        if [round(x, 9) for x in camera["boresight_body"]] != list(EXPECTED_BORESIGHT_BODY):
            problems.append(f"camera boresight {camera['boresight_body']} is not body {list(EXPECTED_BORESIGHT_BODY)}")
    except (OSError, ValueError, KeyError, StopIteration) as error:
        problems.append(f"inspector camera profile unreadable: {type(error).__name__}: {error}")
    try:
        inputs, input_problems = shared_inputs(tree, scene, shared_root=shared_root)
    except (OSError, ValueError) as error:
        inputs, input_problems = [], [f"runtime asset manifest unreadable: {type(error).__name__}: {error}"]
    problems += input_problems
    with (dataset / "index.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=INDEX_FIELDS)
        writer.writeheader()
        writer.writerows(rows)
    if camera:
        (dataset / "camera.json").write_text(json.dumps(camera, indent=1), encoding="utf-8")
    record = reproduce_record(identity=identity, scene=scene, activate=activate, run_record=run_record, inputs=inputs,
                              baseline=baseline, included=len(rows))
    (dataset / "REPRODUCE.json").write_text(json.dumps(record, indent=1), encoding="utf-8")
    (dataset / "README.md").write_text(data_card(scene=scene, identity=identity, baseline=baseline, rows=rows, excluded=excluded,
                                                 camera=camera, run_record=run_record), encoding="utf-8")
    hits = private_path_hits(dataset, allowed=(str(SHARED_ASSETS if shared_root is None else shared_root),))
    if hits:
        problems.append(f"private paths in {len(hits)} file(s): " + ", ".join(sorted(hits)[:5]))
    if not rows:
        problems.append("no flight qualified for the dataset")
    return {
        "schema": DATASET_SCHEMA, "dataset": str(dataset), "flights_included": len(rows),
        "nominal": sum(1 for r in rows if r["abort_injected"] != "True"), "abort": sum(1 for r in rows if r["abort_injected"] == "True"),
        "excluded": excluded, "bytes": sum(p.stat().st_size for p in dataset.rglob("*") if p.is_file()),
        "private_path_hits": hits, "inputs_hashed": sum(1 for item in inputs if item["sha256"]), "inputs": len(inputs),
        "camera_boresight_body": camera.get("boresight_body") if camera else None, "problems": problems,
    }
