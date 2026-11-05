"""Assemble the Solar System Observatory publication from one attempt and hydrate a private attempt root from a publication."""

from __future__ import annotations

import csv
import getpass
import hashlib
import json
import os
import re
import shutil
import stat as file_stat
import subprocess
import tempfile
from graphlib import CycleError, TopologicalSorter
from pathlib import Path

from .common import atomic_json, knob, sha256, shared_input_subjects, utc
from .inputs import shared_published_inputs
from .layout import package_root
from .presentation import VERITAS_TRANSFER_DISCLOSURE
from .readiness import source_identity
from .sequence_grid import frame_indices, window_closure

PACKAGE_SCHEMA = "observatory-publication-v1"
HYDRATION_SCHEMA = "observatory-hydration-v1"
# attempt subtrees whose latest.json pointers the launcher hashes; the same list as launching.prepare_inputs
POINTER_SUBTREES = ("assets", "terrain", "sky", "mission_design", "ocean", "earth_layers", "atmosphere", "lwir_thermal")
# raw source subtrees are linked into a hydrated attempt rather than copied; they are read-only downloads with manifests
RAW_INPUT_DIR = "inputs"
# content-addressed copies of dependencies outside the published trees, one folder per digest under the raw input directory
RETAINED_DEPENDENCIES = "publication_dependencies"
DOC_SETS = (
    "docs/handoffs/solar_system_observatory",
    "docs/guides/solar_system_observatory.md",
    "docs/guides/demo_glossary.md",
    "docs/methods/observatory",
    # the observatory's own interface; the other interface/v2 contracts are frozen in their Group 1 handoff bundles
    "interface/v2/observatory_state_provider_v0.md",
    "research/studies/reuse_reproduction/protocols/native_observatory_v1.md",
    "config/observatory",
)
SESSION_FILES = ("launch.json", "workload_inputs.json", "maneuver_preflight.json", "status.json", "first_frame.png", "render_settings.json", "isaac.log", "inventory.json", "gpu.csv", "source_identity.json", "compatibility", "console_checks")
SUITE_LANES = ("container", "venv", "mcp")
REPRODUCTION_ENTRY_POINT = (
    "From a clean clone at the commit, follow docs/guides/solar_system_observatory.md#14-publication-evidence: allocate an attempt, hydrate it from the pinned input,"
    " rebuild the scene with the recipes listed there, launch and validate the publishing session, record the surveys, then run tools/observatory/publish_package.py"
)
CUSTODY_FILES = {"PUBLICATION.json", "PUBLICATION_MANIFEST.csv"}


def contained_file(root, relative):
    """Resolve one canonical package-relative file without accepting traversal or symlinks."""
    root = Path(root).resolve()
    relative = Path(relative)
    path = root / relative
    if relative.is_absolute() or ".." in relative.parts or str(relative) in ("", ".") or path.resolve() != path:
        raise ValueError(f"noncanonical publication path: {relative}")
    if not path.is_file():
        raise FileNotFoundError(path)
    return path


def checked_artifact(path, checksum, size=None):
    """Recompute an artifact's complete digest and optional size."""
    path = Path(path)
    if not path.is_file() or (size is not None and path.stat().st_size != size) or sha256(path) != checksum:
        raise ValueError(f"artifact missing or changed: {path}")
    return path


def closed_log_receipts(paths, index):
    """Verify completed indexed logs before binding their immutable bytes to a candidate."""
    with Path(index).open() as stream:
        rows = list(csv.DictReader(stream))
    records = []
    for path in paths:
        path = Path(path).resolve()
        checksum = sha256(path)
        matches = [row for row in rows if row.get("log_path") == str(path) and row.get("sha256") == checksum and row.get("ended_pacific")]
        if len(matches) != 1:
            raise ValueError(f"log is not closed, indexed and unchanged: {path}")
        records.append({"path": str(path), "sha256": checksum, "package_path": f"handoff/agent_logs/{path.name}", "index_row": matches[0]})
    if not records or len({item["package_path"] for item in records}) != len(records):
        raise ValueError("publication requires distinct closed agent logs; the current open verification log is attached to the later forge request")
    return records


def suite_test_identity(root):
    """Use the component runner's package-relative test identity."""
    root = Path(root)
    rows = {path.relative_to(root).as_posix(): sha256(path) for path in sorted((root / "tests/observatory").rglob("*.py")) if "__pycache__" not in path.parts}
    return {"sha256": hashlib.sha256(json.dumps(rows, sort_keys=True).encode()).hexdigest(), "files": rows}


def checked_suites(directories, source, tests):
    """Require every complete lane on the identical unchanged source and test tree."""
    rows = []
    for directory in directories:
        directory = Path(directory)
        command = json.loads((directory / "command.json").read_text())
        result = json.loads((directory / "result.json").read_text())
        lane = command.get("lane")
        valid = (
            lane in SUITE_LANES and result.get("lane") == lane
            and command.get("selection", {}).get("complete_lane") is True
            and command.get("source_identity", {}).get("sha256") == source["sha256"]
            and result.get("source_identity", {}).get("sha256") == source["sha256"]
            and command.get("test_identity", {}).get("sha256") == tests["sha256"]
            and result.get("test_identity", {}).get("sha256") == tests["sha256"]
            and result.get("source_unchanged") is True and result.get("tests_unchanged") is True
            and result.get("passed") is True and result.get("returncode") == 0
            and result.get("failures") == 0 and result.get("errors") == 0
            and result.get("tests", 0) > result.get("skips", 0)
        )
        if not valid:
            raise ValueError(f"suite lane is incomplete, failed, skipped entirely or from another source: {directory}")
        rows.append({"lane": lane, "directory": str(directory), "tests": result["tests"], "failures": result["failures"], "errors": result["errors"], "skips": result["skips"], "passed": True, "source_sha256": source["sha256"], "test_sha256": tests["sha256"]})
    if sorted(row["lane"] for row in rows) != sorted(SUITE_LANES):
        raise ValueError(f"publication requires one complete receipt for each lane: {SUITE_LANES}")
    return rows


def checked_omissions(omitted_surveys, surveyed, targets):
    """One completed survey or one recorded omission per configured target; an omission names the decision that made it."""
    omitted = {}
    for target, reason in omitted_surveys:
        reason = str(reason).strip()
        if not reason:
            raise ValueError(f"an omitted survey names the decision that omitted it: {target}")
        if target in omitted:
            raise ValueError(f"survey omission repeated: {target}")
        omitted[target] = reason
    unknown = sorted((set(surveyed) | set(omitted)) - set(targets))
    if unknown:
        raise ValueError(f"surveys or omissions name targets the configuration does not: {unknown}")
    if len(surveyed) != len(set(surveyed)) or set(surveyed) & set(omitted) or sorted(set(surveyed) | set(omitted)) != sorted(targets):
        raise ValueError(f"publication requires one completed survey or one recorded omission per configured target: {targets}")
    return [{"target": target, "reason": omitted[target]} for target in targets if target in omitted]


def reproduction_record(root, session, reproduction):
    """The asset gate's reproduction record: canonical commit, clean-clone recipe, environment, pinned inputs and the publishing session's scheduler job."""
    if not reproduction or not re.fullmatch(r"[0-9a-f]{40}", str(reproduction.get("commit", ""))) or not str(reproduction.get("repository", "")).strip():
        raise ValueError("publication requires the canonical repository and the full commit of the clean source tree it is assembled from")
    job = str(json.loads((root / "logs" / session / "status.json").read_text()).get("scheduler_job_id", ""))
    if not job.isdigit():
        raise ValueError(f"publishing session {session} records no scheduler job; a publication cites the job its session ran in")
    image = json.loads((root / "logs" / session / "launch.json").read_text()).get("image")
    if not image:
        raise ValueError(f"publishing session {session} records no container image")
    hydration_path = root / "hydration.json"
    if not hydration_path.is_file():
        raise ValueError("reproduction inputs are pinned through the publication the attempt was hydrated from; an attempt built from downloads names its shared raw inputs first")
    hydration = json.loads(hydration_path.read_text())
    # a legacy alias resolves to the version it names; the asset gate refuses the alias itself
    pinned = Path(hydration["publication_root"]).resolve() / "handoff/manifest.json"
    if sha256(pinned) != hydration["publication_manifest_sha256"]:
        raise ValueError(f"the publication this attempt was hydrated from changed since: {pinned}")
    return {
        "schema": "jwst-asset-reproduce-v1",
        "repository": str(reproduction["repository"]),
        "commit": str(reproduction["commit"]),
        "entry_point": REPRODUCTION_ENTRY_POINT,
        "environment": f"{image}; environment/observatory-kit-runtime.requirements.lock",
        "inputs": [{"path": str(pinned), "sha256": hydration["publication_manifest_sha256"]}],
        "run_record": f"slurm:{job}",
    }


def checked_sweep(directory, attempt, minimum_components, source_attempt=None):
    """Verify a completed survey, its coverage tables and every captured buffer by digest."""
    directory, attempt = Path(directory).resolve(), Path(attempt).resolve()
    original = Path(source_attempt or attempt)

    def retained(value):
        path = Path(value)
        if not path.is_relative_to(original):
            raise ValueError(f"sweep evidence escapes its attempt: {path}")
        return contained_file(attempt, path.relative_to(original))

    manifest_path = directory / "manifest.json"
    record = json.loads(manifest_path.read_text())
    frames = record.get("frames", [])
    completion = record.get("completion", {})
    terminal = completion.get("packet", {})
    identity = record.get("encounter_identity", {})
    composed_files = set()
    if record.get("composition") is not None:
        from .recording_replay import validate_composed_sequence

        composed = validate_composed_sequence(record, resolve=retained)
        identity = composed["terminal_identity"]
        composed_files = composed["files"]
    physical_completion = (
        record.get("sampling") == "encounter" and completion.get("reason") == "encounter_complete"
        and completion.get("frames") == len(frames) and terminal.get("status") == "complete"
        and terminal.get("phase") != "abort" and identity
        and all(terminal.get(key) == value for key, value in identity.items())
        and frames and terminal.get("et", float("-inf")) >= frames[-1].get("et", float("inf"))
    )
    try:
        frame_indices(record)
    except ValueError as exc:
        raise ValueError(f"survey frame ids are missing or duplicated: {directory}: {exc}") from exc
    closure = None
    if record.get("sampling") == "encounter" and completion.get("reason") == "capture_window_closed" and frames:
        # the last photograph's packet, read through its hashed capture manifest, anchors the window closure to the recorded encounter
        last = retained(frames[-1]["manifest"])
        checked_artifact(last, frames[-1]["manifest_sha256"])
        states = [entry for entry in json.loads(last.read_text())["files"] if Path(entry["path"]).name == "state.json"]
        if len(states) != 1:
            raise ValueError(f"last survey capture requires one retained state.json: {last}")
        state_path = retained(states[0]["path"])
        checked_artifact(state_path, states[0]["sha256"], states[0]["bytes"])
        closure = window_closure(record, json.loads(state_path.read_text())["state"]["encounter"]["packet"])
    if record.get("status") != "completed" or not frames or len(frames) > record.get("count", 0) or len(frames) < record["count"] and not (physical_completion or closure):
        raise ValueError(f"survey lacks its requested frames or verified encounter completion: {directory}")
    coverage_path = directory / "coverage_manifest.json"
    coverage = json.loads(coverage_path.read_text())
    if coverage.get("sequence") != record.get("id") or coverage.get("frames") != len(frames) or coverage.get("target") != record.get("coverage", {}).get("target"):
        raise ValueError(f"coverage belongs to another survey: {directory}")
    files = {manifest_path, coverage_path, *composed_files}
    for relative, identity in coverage["files"].items():
        path = contained_file(directory, relative)
        checked_artifact(path, identity["sha256"], identity["bytes"])
        files.add(path)
    with (directory / "coverage_summary.csv").open() as stream:
        summary = list(csv.DictReader(stream))
    with (directory / "coverage_frames.csv").open() as stream:
        observations = list(csv.DictReader(stream))
    components = coverage["components"]
    if len(set(components)) != len(components) or {row["component"] for row in summary} != set(components) or len(summary) != len(components):
        raise ValueError(f"coverage component inventory disagrees: {directory}")
    pairs = {(int(row["frame"]), row["component"]) for row in observations}
    expected = {(frame["index"], component) for frame in frames for component in components}
    if pairs != expected or len(pairs) != len(observations) or any(row["target"] != coverage["target"] for row in observations + summary):
        raise ValueError(f"coverage omitted or duplicated a frame/component: {directory}")
    resolved = dict.fromkeys(components, 0)
    for row in observations:
        actual = int(row["pixels"]) >= coverage["minimum_pixels"]
        if (row["resolved"].lower() == "true") != actual:
            raise ValueError(f"coverage resolution flag disagrees with its pixel count: {directory}")
        resolved[row["component"]] += int(actual)
    for row in summary:
        if int(row["frames"]) != len(frames) or int(row["frames_resolved"]) != resolved[row["component"]]:
            raise ValueError(f"coverage summary disagrees with per-frame data: {directory}")
    resolved_count = sum(value > 0 for value in resolved.values())
    if resolved_count != coverage.get("resolved_components") or resolved_count < minimum_components:
        raise ValueError(f"survey resolves {resolved_count} components against required {minimum_components}: {directory}")
    cadence = int(knob("OBS_PUBLICATION_PROGRESS_FRAMES", 25))
    for index, frame in enumerate(frames, 1):
        path = retained(frame["manifest"])
        checked_artifact(path, frame["manifest_sha256"])
        files.add(path)
        capture = json.loads(path.read_text())
        if not capture.get("files"):
            raise ValueError(f"capture has no retained buffers: {path}")
        for entry in capture["files"]:
            artifact = retained(entry["path"])
            checked_artifact(artifact, entry["sha256"], entry["bytes"])
            files.add(artifact)
        if index % cadence == 0 or index == len(frames):
            print(f"Survey hashes verified target={coverage['target']} frames={index}/{len(frames)} files={len(files)}", flush=True)
    return {"target": coverage["target"], "id": record["id"], "directory": str(directory), "frames": len(frames), "completion": closure or {"reason": completion.get("reason", "requested_frames")}, "resolved_components": resolved_count, "minimum_components": minimum_components, "source_sha256": record.get("source_sha256"), "manifest_sha256": sha256(manifest_path), "coverage_sha256": sha256(coverage_path), "files": sorted(str(path) for path in files)}


def protected_roots():
    """Roots a staging directory or a hydrated attempt must never land in; the same knob the attempt allocator reads."""
    return tuple(Path(item) for item in knob("DT_PROTECTED_ROOTS", "/data/groups/digital_twin,/data/shared/assets,/data/scratch/_preservation").split(","))


def refuse_protected(path, label):
    resolved = Path(path).resolve()
    for root in protected_roots():
        if resolved == root or root in resolved.parents:
            raise ValueError(f"refusing {label}={resolved}: inside protected root {root}")
    return resolved


def private_scratch():
    return Path(knob("DT_PRIVATE_SCRATCH", f"/data/scratch/{getpass.getuser()}")).resolve()


def private_scratch2():
    return Path(knob("DT_PRIVATE_SCRATCH2", f"/data/scratch2/{getpass.getuser()}")).resolve()


def private_scratches():
    """The account's private folders in both scratch areas, the one new attempts are allocated in first."""
    return (private_scratch2(), private_scratch())


PRIVATE_PARENTS = (b"/home/", b"/data/scratch/", b"/data/scratch2/")
USD_SUFFIXES = (".usd", ".usda", ".usdc")
NAME_END = re.compile(rb"[^A-Za-z0-9_.\-]")


def local_accounts():
    """Accounts on this workstation; a path under /home/<account>/, /data/scratch/<account>/ or /data/scratch2/<account>/ is that person's private folder, while foreign build paths inside upstream files (JPL kernels) are not."""
    import pwd

    floor = int(knob("OBS_PRIVATE_ACCOUNT_MIN_UID", 1000))
    return sorted({entry.pw_name for entry in pwd.getpwall() if floor <= entry.pw_uid < 65534} | {getpass.getuser()})


def private_matches(data, accounts, limit):
    """Private folder paths inside a byte string, found by the literal parents and then the account name that follows."""
    found = []
    for parent in PRIVATE_PARENTS:
        start = data.find(parent)
        while start >= 0 and len(found) < limit:
            tail = data[start + len(parent) : start + len(parent) + 64]
            end = NAME_END.search(tail)
            name = (tail[: end.start()] if end else tail).split(b"/")[0].decode("ascii", "replace")
            if name in accounts:
                found.append(data[start : start + len(parent) + 160].split(b"\n")[0].decode("utf-8", "replace"))
            start = data.find(parent, start + 1)
    return found


def scan_bytes(path, accounts, limit, chunk):
    """Raw bytes of one file in overlapping chunks: text, JSON, logs, shebangs and TIFF tags all carry their paths in the clear."""
    found, overlap, tail = [], 256, b""
    with open(path, "rb") as stream:
        while len(found) < limit:
            block = stream.read(chunk)
            if not block:
                break
            data = tail + block
            found.extend(match for match in private_matches(data, accounts, limit) if match not in found)
            tail = data[-overlap:]
    return found[:limit]


# Token shapes of the credentials held on this workstation; a match is reported by where it sits, never by its value.
CREDENTIAL_PATTERN = re.compile(str(knob("OBS_AUDIT_CREDENTIAL_PATTERN", r"hf_[A-Za-z0-9]{30,}|gh[pousr]_[A-Za-z0-9]{36,}|glpat-[A-Za-z0-9_\-]{20,}|AKIA[0-9A-Z]{16}|-----BEGIN [A-Z ]*PRIVATE KEY-----")).encode())
# dtype kinds whose array bytes are sample values: an 8-bit frame's grey ramp spells letters and digits, so the token shapes match pixels there and never text
NUMERIC_ARRAY_KINDS = frozenset(str(knob("OBS_AUDIT_NUMERIC_ARRAY_KINDS", "biufc")))


def numeric_payload_offset(stream):
    """Where an .npy stream's array bytes start when its dtype is a plain number; None for strings, objects, records or an unreadable header, which are scanned to the end."""
    import numpy as np

    try:
        version = np.lib.format.read_magic(stream)
        reader = {(1, 0): np.lib.format.read_array_header_1_0, (2, 0): np.lib.format.read_array_header_2_0}.get(version)
        if reader is None:
            return None
        dtype = reader(stream)[2]
    except ValueError:
        return None
    return stream.tell() if dtype.fields is None and dtype.kind in NUMERIC_ARRAY_KINDS else None


def credential_offsets(data, numeric_npy=False):
    """Credential-shaped token offsets in a byte string; a numeric .npy is read through its header only."""
    if numeric_npy:
        import io

        stop = numeric_payload_offset(io.BytesIO(data))
        data = data if stop is None else data[:stop]
    return [match.start() for match in CREDENTIAL_PATTERN.finditer(data)]


def scan_credentials(path, chunk):
    """Byte offsets of credential-shaped tokens in one file, read in overlapping chunks to the end; a numeric .npy is read through its header, never its array bytes."""
    found, overlap, tail, offset = [], 256, b"", 0
    stop = None
    if Path(path).suffix == ".npy":
        with open(path, "rb") as stream:
            stop = numeric_payload_offset(stream)
    with open(path, "rb") as stream:
        while block := stream.read(chunk if stop is None else min(chunk, stop - offset)):
            data, base = tail + block, offset - len(tail)
            found.extend(base + match.start() for match in CREDENTIAL_PATTERN.finditer(data) if base + match.start() not in found)
            tail, offset = data[-overlap:], offset + len(block)
    return found


def scan_file(path, accounts, limit, chunk, pdftotext):
    """Findings of one non-USD file; zip containers are opened by member and PDFs by their extracted text, because compression hides paths from a raw scan."""
    import zipfile

    credentials = [("credential", f"credential-shaped token at byte {offset}") for offset in scan_credentials(path, chunk)]
    rows = [("bytes", match) for match in scan_bytes(path, accounts, limit, chunk)]
    if path.suffix in (".npz", ".zip") and zipfile.is_zipfile(path):
        with zipfile.ZipFile(path) as archive:
            for member in archive.namelist():
                data = archive.read(member)
                credentials += [("credential", f"credential-shaped token in zip member {member}") for _ in credential_offsets(data, numeric_npy=member.endswith(".npy"))][:1]
                rows += [(f"zip:{member}", match) for match in private_matches(data, accounts, limit)]
    if path.suffix == ".pdf":
        process = subprocess.run([pdftotext, "-q", str(path), "-"], capture_output=True)
        if process.returncode:
            raise RuntimeError(f"pdftotext could not read {path}: {process.stderr.decode()[-500:]}")
        credentials += [("credential", "credential-shaped token in PDF text") for _ in CREDENTIAL_PATTERN.finditer(process.stdout)][:1]
        rows += [("pdf_text", match) for match in private_matches(process.stdout, accounts, limit)]
    return str(path), (credentials + rows)[:limit]


def symlink_findings(root, accounts=None, allowed_roots=None):
    """Every symlink under root whose target names a local account's home or scratch folder, or leaves root for anywhere but a published shared tree."""
    root = Path(root).resolve()
    accounts = set(accounts or local_accounts())
    allowed = tuple(Path(item) for item in (allowed_roots or knob("OBS_PUBLICATION_EXTERNAL_ROOTS", "/data/shared/assets,/data/shared/raw,/data/shared/containers").split(",")))
    pattern = re.compile(r"/(?:home|data/scratch2?)/(?:" + "|".join(re.escape(name) for name in sorted(accounts, key=len, reverse=True)) + r")(?=/|$|[^A-Za-z0-9_.\-])") if accounts else None
    findings = []
    for link in sorted(path for path in root.rglob("*") if path.is_symlink()):
        raw = os.readlink(link)
        # normpath keeps the link's own spelling, so a target a member cannot enter is judged without being followed
        target = Path(os.path.normpath(link.parent / raw))
        private = bool(pattern and pattern.search(str(target)))
        outside = not target.is_relative_to(root) and not any(target.is_relative_to(parent) for parent in allowed)
        if private or outside:
            findings.append({"path": str(link.relative_to(root)), "kind": "symlink", "sample": raw})
    return findings


def private_path_findings(root, interpreter=None, accounts=None):
    """Every place under root that names a local account's home or scratch folder: file bytes, zip members, PDF text, USD asset paths, strings, time samples and customData, and symlink targets."""
    from concurrent.futures import ProcessPoolExecutor
    from functools import partial

    root = Path(root).resolve()
    accounts = set(accounts or local_accounts())
    limit = int(knob("OBS_AUDIT_SAMPLES_PER_FILE", 5))
    chunk = int(knob("OBS_AUDIT_CHUNK_BYTES", 16 * 1024 * 1024))
    workers = int(knob("OBS_AUDIT_WORKERS", 8))
    pdftotext = str(knob("OBS_AUDIT_PDFTOTEXT", "pdftotext"))
    files = sorted(path for path in root.rglob("*") if path.is_file() and not path.is_symlink())
    if any(path.suffix == ".pdf" for path in files):
        resolved = shutil.which(pdftotext)
        if resolved is None:
            raise RuntimeError(f"the audit reads PDF text with pdftotext; OBS_AUDIT_PDFTOTEXT={pdftotext} is not an executable on this interpreter's PATH, so {root} cannot be audited here")
        pdftotext = resolved
    layers = [path for path in files if path.suffix in USD_SUFFIXES]
    others = [path for path in files if path.suffix not in USD_SUFFIXES]
    print(f"Private path audit start root={root} files={len(files)} usd_layers={len(layers)} accounts={len(accounts)} workers={workers}", flush=True)
    findings, cadence = [], int(knob("OBS_PUBLICATION_PROGRESS_FILES", 500))
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for index, (path, rows) in enumerate(pool.map(partial(scan_file, accounts=accounts, limit=limit, chunk=chunk, pdftotext=pdftotext), others, chunksize=16), 1):
            findings += [{"path": str(Path(path).relative_to(root)), "kind": kind, "sample": sample} for kind, sample in rows]
            if index % cadence == 0:
                print(f"Private path audit {index}/{len(others)} files findings={len(findings)}", flush=True)
    if layers:
        pattern = re.compile(r"/(?:home|data/scratch2?)/(?:" + "|".join(re.escape(name) for name in sorted(accounts, key=len, reverse=True)) + r")(?=/|$|[^A-Za-z0-9_.\-])")
        for path, record in usd_tool("scan", {"layers": [str(path) for path in layers]}, interpreter or usd_interpreter()).items():
            rows = [("usd_asset", value) for value in record["asset_paths"] if pattern.search(value)] + [(f"usd_string:{location}", value) for location, value in record["strings"] if pattern.search(value)]
            findings += [{"path": str(Path(path).relative_to(root)), "kind": kind, "sample": sample} for kind, sample in rows]
    findings += symlink_findings(root, accounts)
    print(f"Private path audit done root={root} files={len(files)} findings={len(findings)} files_with_findings={len({row['path'] for row in findings})}", flush=True)
    return {"root": str(root), "files": len(files), "usd_layers": len(layers), "accounts": len(accounts), "findings": findings}


def usd_closure_findings(root, publication_root, interpreter=None, allowed_roots=None):
    """Asset paths in the package's layers that resolve neither inside the package (read through its publication root) nor in a published shared tree; bare MDL module names resolve through the renderer's search path."""
    root, publication_root = Path(root).resolve(), Path(publication_root)
    allowed = tuple(Path(item) for item in (allowed_roots or knob("OBS_PUBLICATION_EXTERNAL_ROOTS", "/data/shared/assets,/data/shared/raw,/data/shared/containers").split(",")))
    layers = [path for path in root.rglob("*") if path.is_file() and not path.is_symlink() and path.suffix in USD_SUFFIXES]
    findings = []
    for path, record in (usd_tool("scan", {"layers": [str(path) for path in layers]}, interpreter or usd_interpreter()).items() if layers else ()):
        for value in record["asset_paths"]:
            if "/" not in value:
                continue
            # an unanchored MDL module path that does not sit beside the layer (gltf/pbr.mdl) resolves through the renderer's search path, as the asset gate reads it
            if value.endswith(".mdl") and not value.startswith(("/", "./", "../")) and not (Path(path).parent / value).is_file():
                continue
            target = Path(value) if value.startswith("/") else (Path(path).parent / value)
            if target.is_relative_to(publication_root):
                resolved = root / target.relative_to(publication_root)
            elif target.resolve().is_relative_to(root):
                resolved = target.resolve()
            elif any(target.is_relative_to(parent) for parent in allowed):
                resolved = target
            else:
                findings.append({"layer": str(Path(path).relative_to(root)), "asset": value, "reason": "outside the package and the published shared trees"})
                continue
            if not resolved.is_file():
                findings.append({"layer": str(Path(path).relative_to(root)), "asset": value, "reason": "missing"})
    return findings


TEXT_SUFFIXES = {".json", ".jsonl", ".ndjson", ".md", ".csv", ".tsv", ".yaml", ".yml", ".txt", ".log", ".py", ".sh", ".sbatch", ".cfg", ".ini", ".toml", ".html", ".xml", ".mdl"}
# marshalled Python code objects a recorder retains to prove what it loaded; each names its source file
MARSHAL_SUFFIXES = {".code"}
# columnar tables whose string cells can name the run's own files; compression hides them from a text rewrite
PARQUET_SUFFIXES = {".parquet"}
# retained run records outside the payload: their private folder names become account-neutral tokens, recorded in publication.json
SURVEY_EVIDENCE_ROOT = "evidence/attempt"
REDACTED_RECORDS = ("session_", "component_suite/", "evidence/", "film/", "handoff/agent_logs/", "handoff/controls.json", "handoff/control_catalog.md", "handoff/mcp_live.json")
# each scratch area keeps its own token, so a token read back from a record names the area the folder was in
REDACTION_TOKENS = {"/home/{account}": "${HOME}", "/data/scratch/{account}": "${DT_PRIVATE_SCRATCH}", "/data/scratch2/{account}": "${DT_PRIVATE_SCRATCH2}"}
# a retained record may also name another scratch folder (a former shared pool); it is named by token as well, never by its path
OTHER_SCRATCH = re.compile(r"(?<![\w$<{.])/data/scratch/(?=[A-Za-z0-9_.])")
OTHER_SCRATCH_TOKEN = "${DT_SCRATCH}/"
OTHER_SCRATCH2 = re.compile(r"(?<![\w$<{.])/data/scratch2/(?=[A-Za-z0-9_.])")
OTHER_SCRATCH2_TOKEN = "${DT_SCRATCH2}/"


def is_text(path, limit):
    """A file the relocation rewrites as text: a known text suffix, or a NUL-free UTF-8 file within the size limit (shebang scripts, extensionless logs)."""
    if path.suffix in USD_SUFFIXES:
        return False
    if path.suffix in TEXT_SUFFIXES:
        return True
    if path.stat().st_size > limit:
        return False
    data = path.read_bytes()
    if b"\0" in data[:65536]:
        return False
    try:
        data.decode("utf-8")
    except UnicodeDecodeError:
        return False
    return True


def replace_file(path, data):
    """Write new bytes through a sibling and a rename, so a hard-linked source file keeps its own bytes."""
    temporary = path.with_name(path.name + ".relocating")
    temporary.write_bytes(data)
    temporary.chmod(path.stat().st_mode | file_stat.S_IWUSR)
    temporary.replace(path)


def rewrite_text(path, replace):
    """Rewrite a text file line by line through a sibling, so a multi-gigabyte record never sits in memory whole; a path never spans a line."""
    changed = False
    temporary = path.with_name(path.name + ".relocating")
    with path.open("rb") as source, temporary.open("wb") as target:
        for line in source:
            text = line.decode("utf-8", "surrogateescape")
            moved = replace(text)
            changed |= moved != text
            target.write(moved.encode("utf-8", "surrogateescape"))
    if not changed:
        temporary.unlink()
        return False
    temporary.chmod(path.stat().st_mode | file_stat.S_IWUSR)
    temporary.replace(path)
    return True


MARSHAL_CODE = """
import json, marshal, re, sys, types
pairs = sorted((p for p in json.loads(sys.argv[1]) if p[0]), key=lambda p: -len(p[0]))
targets = dict(pairs)
pattern = re.compile("|".join(re.escape(s) for s, _ in pairs) + r"(?=/|$|[^A-Za-z0-9_.\\-])")
replace = lambda text: pattern.sub(lambda m: targets[m.group(0)], text)
def fix(value):
    if isinstance(value, types.CodeType):
        return value.replace(co_filename=replace(value.co_filename), co_consts=tuple(fix(item) for item in value.co_consts))
    if isinstance(value, str):
        return replace(value)
    if isinstance(value, tuple):
        return tuple(fix(item) for item in value)
    if isinstance(value, frozenset):
        return frozenset(fix(item) for item in value)
    return value
changed = {}
for path in json.loads(sys.stdin.read()):
    data = open(path, "rb").read()
    new = marshal.dumps(fix(marshal.loads(data)))
    if new != data:
        temporary = path + ".relocating"
        open(temporary, "wb").write(new)
        import os
        os.chmod(temporary, os.stat(path).st_mode | 0o200)
        os.replace(temporary, path)
    changed[path] = new != data
print(json.dumps(changed))
"""


def rewrite_marshalled(paths, substitutions, interpreter=None):
    """Rewrite the source filenames and string constants of marshalled code objects with an interpreter of the version that wrote them (Kit's CPython 3.12)."""
    if not paths:
        return {}
    interpreter = interpreter or knob("OBS_MARSHAL_PYTHON", "/usr/bin/python3")
    process = subprocess.run([str(interpreter), "-c", MARSHAL_CODE, json.dumps([list(pair) for pair in substitutions])], input=json.dumps([str(path) for path in paths]), capture_output=True, text=True)
    if process.returncode:
        raise RuntimeError(f"marshalled code rewrite failed under {interpreter}: {process.stderr.strip()[-2000:]}")
    return json.loads(process.stdout.strip().splitlines()[-1])


def rewrite_parquet(paths, replace):
    """Rewrite the string cells of each parquet table through the relocation, keeping its schema, metadata and per-column compression; returns which files changed."""
    import pyarrow as pa
    import pyarrow.parquet as pq

    def is_text(kind):
        return pa.types.is_string(kind) or pa.types.is_large_string(kind)

    def strings(array):
        return pa.array([None if value is None else replace(value) for value in array.to_pylist()], type=array.type)

    def fix(column):
        kind = column.type
        if pa.types.is_dictionary(kind) and is_text(kind.value_type):
            return pa.chunked_array([pa.DictionaryArray.from_arrays(chunk.indices, strings(chunk.dictionary)) for chunk in column.chunks], type=kind)
        if is_text(kind):
            return pa.chunked_array([strings(chunk) for chunk in column.chunks], type=kind)
        return column

    changed = {}
    for path in paths:
        path = Path(path)
        table = pq.read_table(path)
        fixed = pa.table([fix(table.column(name)) for name in table.column_names], schema=table.schema)
        if fixed.equals(table):
            changed[str(path)] = False
            continue
        metadata = pq.read_metadata(path)
        group = metadata.row_group(0) if metadata.num_row_groups else None
        compression = {group.column(i).path_in_schema: group.column(i).compression.lower() for i in range(group.num_columns)} if group else "snappy"
        temporary = path.with_name(path.name + ".relocating")
        pq.write_table(fixed, temporary, compression=compression, row_group_size=group.num_rows if group else None)
        if pq.read_metadata(temporary).num_rows != table.num_rows:
            raise RuntimeError(f"parquet rewrite of {path} changed its row count")
        os.chmod(temporary, path.stat().st_mode | 0o200)
        os.replace(temporary, path)
        changed[str(path)] = True
    return changed


def redaction_pairs(accounts=None):
    return [(template.format(account=account), token) for account in (accounts or local_accounts()) for template, token in REDACTION_TOKENS.items()]


def relocate_staging(out, substitutions, original, interpreter, redactions, published_attempt):
    """Rewrite the staged package from the publisher's private paths to the publication's own: text and USD in the payload by substitution, retained run records by substitution then account-neutral tokens; payload digests are rebound and reference caches re-keyed as hydration does."""
    out = Path(out)
    attempt = out / "attempt"
    evidence = out / SURVEY_EVIDENCE_ROOT
    replace, accounts = path_replacer(substitutions), path_replacer(redactions)

    def redact(text):
        return OTHER_SCRATCH2.sub(OTHER_SCRATCH2_TOKEN, OTHER_SCRATCH.sub(OTHER_SCRATCH_TOKEN, accounts(text)))

    limit = int(knob("OBS_PUBLICATION_TEXT_MAX_BYTES", 1 << 30))
    cadence = int(knob("OBS_PUBLICATION_PROGRESS_FILES", 500))
    rewritten, redacted, evidence_rewritten = {}, [], {}
    files = sorted(path for path in out.rglob("*") if path.is_file() and not path.is_symlink())
    print(f"Publication relocation start files={len(files)} substitutions={len(substitutions)} redaction_pairs={len(redactions)}", flush=True)
    for index, path in enumerate(files, 1):
        relative = str(path.relative_to(out))
        if is_text(path, limit):
            if path.is_relative_to(attempt):
                if rewrite_text(path, replace):
                    key = str(path.relative_to(attempt))
                    rewritten[key] = {"before": original.get(key), "after": sha256(path), "kind": "text"}
            elif relative.startswith(REDACTED_RECORDS):
                before = sha256(path) if path.is_relative_to(evidence) else None
                if rewrite_text(path, lambda text: redact(replace(text))):
                    redacted.append(relative)
                    if before:
                        evidence_rewritten[str(path.relative_to(evidence))] = {"before": before, "after": sha256(path), "kind": "text"}
            else:
                rewrite_text(path, replace)
        if index % cadence == 0:
            print(f"Publication relocation {index}/{len(files)} files payload_rewritten={len(rewritten)} records_redacted={len(redacted)}", flush=True)
    marshalled = [path for path in files if path.suffix in MARSHAL_SUFFIXES]
    for path in marshalled:
        replace_file(path, path.read_bytes())
    for path, moved in rewrite_marshalled([path for path in marshalled if path.is_relative_to(attempt)], substitutions).items():
        if moved:
            key = str(Path(path).relative_to(attempt))
            rewritten[key] = {"before": original.get(key), "after": sha256(path), "kind": "marshalled code"}
    rewrite_marshalled([path for path in marshalled if not path.is_relative_to(attempt)], [*substitutions, *redactions])
    layers = [path for path in files if path.suffix in USD_SUFFIXES and path.is_relative_to(attempt)]
    sources = [source for source, _ in substitutions]
    named = [path for path, record in (usd_tool("scan", {"layers": [str(path) for path in layers]}, interpreter).items() if layers else ()) if any(value.startswith(tuple(sources)) for value in [*record["asset_paths"], *(text for _, text in record["strings"])])]
    for path in named:
        replace_file(Path(path), Path(path).read_bytes())
    # the asset gate resolves a version's composition inside the version itself, so layers name package files by relative path
    for path, counts in rewrite_usd_layers(named, substitutions, interpreter, within={"published": str(published_attempt), "staged": str(attempt)}).items():
        if counts["asset_paths"] or counts["strings"]:
            key = str(Path(path).relative_to(attempt))
            rewritten[key] = {"before": original.get(key), "after": sha256(path), "kind": "usd", **counts}
    json_files = sorted(path for path in attempt.rglob("*.json") if path.is_file() and not path.is_symlink())
    repointed = rebind_hydrated_hashes(attempt, {"files": {"attempt/" + key: {"sha256": checksum} for key, checksum in original.items()}}, json_files, rewritten)
    rekeyed = rekey_reference_paths(attempt, rewritten, alias=published_attempt)
    # survey evidence records the digests of its own capture manifests, which the relocation just rewrote
    evidence_json = sorted(path for path in evidence.rglob("*.json") if path.is_file() and not path.is_symlink()) if evidence_rewritten else []
    evidence_repointed = rebind_hydrated_hashes(evidence, {"files": {"attempt/" + key: {"sha256": item["before"]} for key, item in evidence_rewritten.items()}}, evidence_json, evidence_rewritten) if evidence_rewritten else {}
    print(f"Publication relocation done payload_rewritten={len(rewritten)} usd_layers={len(named)} repointed={len(repointed)} rekeyed={len(rekeyed)} records_redacted={len(redacted)} evidence_rewritten={len(evidence_rewritten)} evidence_repointed={len(evidence_repointed)}", flush=True)
    return {"rewritten": rewritten, "repointed": repointed, "rekeyed": rekeyed, "redacted": redacted, "evidence_repointed": evidence_repointed}


def present(path):
    """True when the path exists; a folder the caller cannot enter reads as absent."""
    try:
        return Path(path).exists()
    except OSError:
        return False


def record_substitutions(root, records):
    """Private folders the group has sealed under its records, each mapped to its record, so provenance in a package names a copy every member can read; the assembled attempt maps to the publication instead."""
    root = Path(root).resolve()
    pairs = {}
    for seal_path in sorted([*Path(records).glob("*/*/seal.json"), *Path(records).glob("*/snapshots_*/*/seal.json")]):
        seal = json.loads(seal_path.read_text())
        owner, targets = seal.get("sealed_by"), (seal.get("relocation") or {}).get("targets") or []
        # a seal that copied nothing has no record folder to name
        if not owner or not targets or "source" not in seal or not Path(targets[0]).is_dir():
            continue
        source = Path(seal["source"].replace("${DT_PRIVATE_SCRATCH2}", f"/data/scratch2/{owner}").replace("${DT_PRIVATE_SCRATCH}", f"/data/scratch/{owner}").replace("${HOME}", f"/home/{owner}"))
        # a seal that names its source by attempt id alone came from the owner's private executions root in one of the scratch areas; the last root is the one an absent attempt is named under
        if not source.is_absolute():
            candidates = [Path(template.format(account=owner)) / source for template in str(knob("OBS_PRIVATE_EXECUTIONS", "/data/scratch2/{account}/digital_twin/executions,/data/scratch/{account}/digital_twin/executions")).split(",") if template]
            source = next((candidate for candidate in candidates if present(candidate)), candidates[-1])
        if source == root or source.is_relative_to(root) or root.is_relative_to(source):
            continue
        # one record per private folder: a whole-attempt seal outranks a directory snapshot of some of its subtrees
        if str(source) not in pairs or (seal.get("copy") == "attempt" and pairs[str(source)][1] != "attempt"):
            pairs[str(source)] = (targets[0], seal.get("copy"))
    return [(source, target) for source, (target, _) in pairs.items()]


FOREIGN_INPUT = re.compile(rb"/data/scratch2?/[a-z0-9_][a-z0-9_.\-]*/digital_twin/executions/[A-Za-z0-9_\-]+__[0-9]{8}T[0-9]{6}Z__[a-z0-9_]+__[0-9a-f]{6}/inputs/[^\s\"'<>|,;)\]}\x00]+")


def stream_matches(path, pattern):
    """Distinct matches of a bytes pattern in one file, read in overlapping chunks so a large catalogue is never held whole."""
    chunk, overlap = int(knob("OBS_AUDIT_CHUNK_BYTES", 16 * 1024 * 1024)), 4096
    found, tail = set(), b""
    with open(path, "rb") as stream:
        while block := stream.read(chunk):
            data = tail + block
            found.update(pattern.findall(data))
            tail = data[-overlap:]
    return found


def lineage_substitutions(root, relatives, published_attempt):
    """Raw inputs a payload names inside another attempt, mapped to the publication's copy when this attempt retains every one of them at the same relative path; chained hydration carried such names forward."""
    root = Path(root).resolve()
    limit = int(knob("OBS_PUBLICATION_TEXT_MAX_BYTES", 1 << 30))
    named = {}
    for relative in relatives:
        path = root / relative
        if not is_text(path, limit):
            continue
        for match in stream_matches(path, FOREIGN_INPUT):
            foreign, rel = match.decode("utf-8", "replace").split("/inputs/", 1)
            if Path(foreign) != root:
                named.setdefault(foreign, set()).add(rel)
    pairs, unretained = [], {}
    for foreign, rels in sorted(named.items()):
        missing = sorted(rel for rel in rels if not (root / "inputs" / rel).exists())
        if missing:
            unretained[foreign] = missing[:5]
        else:
            pairs.append((f"{foreign}/inputs", str(Path(published_attempt) / "inputs")))
    return pairs, unretained


def brace_alternatives(text):
    """The paths a shell brace list in prose stands for (reports/{acceptance,black_floor}.csv); text without a complete list is itself."""
    match = re.search(r"\{([^{}]*,[^{}]*)\}", text)
    if not match:
        return [text]
    head, tail = text[: match.start()], text[match.end() :]
    return [expanded for choice in match.group(1).split(",") for expanded in brace_alternatives(head + choice + tail)]


def digest_citation(value):
    """Split a provenance citation into its path and the sha256 prefix that may follow an @."""
    suffix = re.search(r"@([0-9a-f]{12,64})$", value)
    return (value[: suffix.start()], suffix.group(1)) if suffix else (value, None)


def cited_file_present(path, digest=None):
    """True when a cited path exists and, if a digest prefix was cited, is a file holding those bytes."""
    target = Path(path)
    return target.exists() and (digest is None or target.is_file() and sha256(target).startswith(digest))


def record_reference_findings(root):
    """Every path into the group's records a package names must exist, because a sealed record may hold only the subtrees its documents cite."""
    records = str(knob("OBS_PUBLICATION_RECORDS", "/data/groups/digital_twin/records/runs")).rstrip("/")
    # a brace list travels whole so each of its paths is checked
    pattern = re.compile(re.escape(records.encode()) + rb"/(?:[^\s\"'`<>|,;)\]{}\x00]|\{[^\s{}\"'`]*\})+")
    limit = int(knob("OBS_PUBLICATION_TEXT_MAX_BYTES", 1 << 30))
    missing = {}
    for path in sorted(p for p in Path(root).rglob("*") if p.is_file() and not p.is_symlink() and is_text(p, limit)):
        for match in stream_matches(path, pattern):
            # a Markdown link may carry a section anchor after the path
            named = match.decode("utf-8", "replace").split("#", 1)[0].rstrip(".")
            named, digest = digest_citation(named)
            for expanded in brace_alternatives(named):
                if not cited_file_present(expanded, digest):
                    missing.setdefault(f"{expanded}@{digest}" if digest else expanded, str(path.relative_to(root)))
    return [{"record_path": named, "named_in": where} for named, where in sorted(missing.items())]


def publication_audit(root, publication_root, interpreter=None):
    """The refusals a candidate must clear before finalization: no private folder named anywhere, every USD asset path resolving inside the package or a published shared tree, and every record path it names existing."""
    interpreter = interpreter or usd_interpreter()
    return {"private": private_path_findings(root, interpreter), "usd_closure": usd_closure_findings(root, publication_root, interpreter), "records": record_reference_findings(root)}


def link_or_copy(source, destination):
    """Hard-link when the staging directory shares a device with the source, otherwise copy bytes; metadata never matters to the hash."""
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.exists():
        raise FileExistsError(f"staging path already exists: {destination}")
    try:
        os.link(source, destination)
    except OSError:
        shutil.copy2(source, destination)


def walk_strings(value):
    if isinstance(value, dict):
        for nested in value.values():
            yield from walk_strings(nested)
    elif isinstance(value, list):
        for nested in value:
            yield from walk_strings(nested)
    elif isinstance(value, str):
        yield value


def substitute(value, substitutions):
    """Rewrite every absolute path string that starts with a source prefix; longer prefixes win so a nested root is not clipped by its parent."""
    if isinstance(value, dict):
        return {substitute(key, substitutions): substitute(nested, substitutions) for key, nested in value.items()}
    if isinstance(value, list):
        return [substitute(nested, substitutions) for nested in value]
    if isinstance(value, str):
        for source, target in substitutions:
            if value == source or value.startswith(source + "/"):
                return target + value[len(source) :]
    return value


def path_replacer(substitutions):
    """One pass over every occurrence of a source prefix that ends at a path boundary; longer prefixes win and a replacement is never rewritten again."""
    ordered = sorted((pair for pair in substitutions if pair[0]), key=lambda pair: -len(pair[0]))
    if not ordered:
        return lambda text: text
    targets = dict(ordered)
    pattern = re.compile("|".join(re.escape(source) for source, _ in ordered) + r"(?=/|$|[^A-Za-z0-9_.\-])")
    return lambda text: pattern.sub(lambda match: targets[match.group(0)], text)


def usd_tool(mode, request, interpreter):
    """Run usd_paths.py under an interpreter that carries pxr; the request travels on stdin because a layer list can exceed the argument limit."""
    process = subprocess.run([str(interpreter), str(Path(__file__).with_name("usd_paths.py")), mode], input=json.dumps(request), capture_output=True, text=True)
    if process.returncode:
        raise RuntimeError(f"USD {mode} failed under {interpreter}: {process.stderr.strip()[-2000:]}")
    return json.loads(process.stdout.strip().splitlines()[-1])


def usd_interpreter(root=None):
    """The attempt's validation interpreter, which pins the usd-core the launcher resolves scenes with; the invoking interpreter when no attempt is given."""
    configured = knob("OBS_PUBLICATION_USD_PYTHON", "")
    if configured:
        return Path(configured)
    candidate = Path(root) / "venv/bin/python" if root else None
    if candidate is not None and candidate.is_file():
        return candidate
    import importlib.util
    import sys

    if importlib.util.find_spec("pxr") is None:
        raise RuntimeError("no interpreter with pxr: set OBS_PUBLICATION_USD_PYTHON or run from an attempt carrying venv/bin/python")
    return Path(sys.executable)


def stage_path_targets(root, stage, interpreter):
    """Files inside the attempt that the composed stage names in string attributes, customData or asset paths: the runtime opens these by path, so they travel with the payload."""
    root = Path(root).resolve()
    layers = [path for path in usd_tool("dependencies", {"stage": str(stage)}, interpreter)["layers"] if Path(path).resolve().is_relative_to(root)]
    scanned = usd_tool("scan", {"layers": layers}, interpreter)
    seeds = set()
    for record in scanned.values():
        for value in [*record["asset_paths"], *(text for _location, text in record["strings"])]:
            if not value.startswith(str(root) + "/"):
                continue
            path = Path(value)
            if path.is_file():
                seeds.add(path.resolve())
                # a manifest's directory is one product (a terrain tile's descriptor, geometry and ocean coverage beside its manifest)
                if path.name == "manifest.json":
                    seeds.update(child.resolve() for child in path.parent.iterdir() if child.is_file() and not child.is_symlink())
            elif path.is_dir() and path != root:
                seeds.update(child.resolve() for child in path.iterdir() if child.is_file() and not child.is_symlink())
    return {"layers": layers, "seeds": sorted(seeds)}


def launch_closure(root, session):
    """The launcher's own dependency receipt for a session: every file the session verified, with its sha256."""
    receipt = Path(root) / "logs" / session / "workload_inputs.json"
    if not receipt.is_file():
        raise FileNotFoundError(f"session has no launch dependency receipt: {receipt}")
    return json.loads(receipt.read_text())


def legacy_mapping():
    return Path(knob("OBS_LEGACY_PATHS", "/data/shared/assets/LEGACY_PATHS.csv"))


def legacy_substitutions():
    """Each legacy asset alias mapped to the pinned version path it names, from the published mapping; an alias whose version is absent is left for the gate to report."""
    mapping = legacy_mapping()
    if not mapping.is_file():
        return []
    assets = str(knob("OBS_ASSETS_ROOT", "/data/shared/assets")).rstrip("/")
    with mapping.open(newline="", encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream))
    pairs = {f"{assets}/{row['old_path']}": row["new_path"] for row in rows if row.get("kind") == "version" and row.get("old_path") and row.get("new_path", "").startswith(assets + "/") and "/versions/" in row["new_path"] and Path(row["new_path"]).is_dir()}
    return sorted(pairs.items(), key=lambda item: -len(item[0]))


def published_roots():
    return tuple(Path(item) for item in knob("OBS_PUBLICATION_EXTERNAL_ROOTS", "/data/shared/assets,/data/shared/raw,/data/shared/containers").split(","))


def manifest_closure(paths):
    from .launching import manifest_closure as closure

    # a published version is immutable and carries its own closure; the records its reports cite are not inputs of this package
    files = closure(paths, leaves=published_roots())
    for path in tuple(files):
        if path.suffix != ".json":
            continue
        record = json.loads(path.read_text())
        if isinstance(record, dict) and record.get("schema") == "observatory-veritas-adapter-v1":
            specification = checked_artifact(path.parent / "specification.json", record["specification_sha256"])
            files.update(closure([specification]))
    return files


def payload(root, session, extra_manifests=(), interpreter=None):
    """Files the hydrated attempt needs: the session's launch closure, every file the stage names by path, and the closures of the named manifests (mission archive, VERITAS asset)."""
    root = Path(root).resolve()
    receipt = launch_closure(root, session)
    files = {Path(path): checksum for path, checksum in receipt["dependencies"].items()}
    # the runtime opens terrain manifests, the asset and solar manifests and the scene config through the stage's string attributes, which the launch closure does not enumerate
    stage = root / Path(json.loads((root / "logs" / session / "launch.json").read_text())["stage"]).relative_to(root)
    named = stage_path_targets(root, stage, interpreter or usd_interpreter(root))
    for path in manifest_closure(named["seeds"]):
        if path not in files:
            files[path] = sha256(path)
    print(f"Publication stage path closure layers={len(named['layers'])} named_files={len(named['seeds'])} payload_files={len(files)}", flush=True)
    # the launcher's maneuver preflight loads this CPU artifact before any GPU allocation; it travels with the closure it was built from
    reconstruction = root / "outputs/mission/maneuver_reconstruction.json"
    if reconstruction.is_file():
        files[reconstruction] = sha256(reconstruction)
        # the published event table is part of the reconstruction's force identity; the loader refuses the artifact without it
        events = root / "outputs/mission/published_events.json"
        if events.is_file():
            files[events] = sha256(events)
        for path in json.loads(reconstruction.read_text()).get("input_hashes", {}):
            path = Path(path)
            if path.is_file() and path not in files:
                files[path] = sha256(path)
    for manifest in extra_manifests:
        manifest = Path(manifest).resolve()
        if not manifest.is_file():
            raise FileNotFoundError(f"publication manifest input is missing: {manifest}")
        pointer = manifest.parent / "latest.json"
        seeds = [manifest] + ([pointer] if pointer.is_file() else [])
        for path in manifest_closure(seeds):
            if path not in files:
                files[path] = sha256(path)
    # every retained raw download travels with its source manifest: the runtime reads kernels, gravity, predecessor states, colorimetry and solar spectra the launch closure does not enumerate
    # a retained dependency copy travels only when the closure names it; a copy an earlier release kept for an input this release no longer reads stays behind
    for path in sorted(p for p in (root / RAW_INPUT_DIR).rglob("*") if p.is_file() and not p.is_symlink() and p.relative_to(root / RAW_INPUT_DIR).parts[0] != RETAINED_DEPENDENCIES):
        if path not in files:
            files[path] = sha256(path)
    inside, external = {}, {}
    for path, checksum in sorted(files.items()):
        if path.is_relative_to(root):
            inside[str(path.relative_to(root))] = checksum
        else:
            external[str(path)] = checksum
    return {"inside": inside, "external": external, "receipt": receipt}


def parse_requirements(handoff_md):
    """The OBS requirement ledger as data: id, title, the six status axes and the bullet fields under each heading."""
    text = Path(handoff_md).read_text()
    entries = []
    blocks = re.split(r"\n(?=### OBS-\d\d )", text)
    for block in blocks:
        head = re.match(r"### (OBS-\d\d) (.+)\n", block)
        if not head:
            continue
        axes = re.search(r"\*\*Implemented: (.*?); Loaded: (.*?); Component: (.*?); Native: (.*?); Accepted: (.*?); Published: (.*?)\.\*\*\s*(.*?)\n\n", block, re.S)
        if not axes:
            raise ValueError(f"requirement {head.group(1)} lacks the six status axes line")
        fields = {m.group(1).strip().lower().replace(" ", "_"): m.group(2).strip() for m in re.finditer(r"^- \*\*(.+?):\*\* (.+)$", block, re.M)}
        entries.append(
            {
                "id": head.group(1),
                "title": head.group(2).strip(),
                "status_axes": {"implemented": axes.group(1), "loaded": axes.group(2), "component": axes.group(3), "native": axes.group(4), "accepted": axes.group(5), "published": axes.group(6)},
                "summary": axes.group(7).strip(),
                **fields,
            }
        )
    if not entries:
        raise ValueError(f"no OBS requirement headings in {handoff_md}")
    return entries


def parse_issues(warning_md):
    """Every bold-led bullet of the warning inventory as an issue row keyed by its section."""
    text = Path(warning_md).read_text()
    section = None
    issues = []
    for line in text.splitlines():
        heading = re.match(r"^## (.+)$", line)
        if heading:
            section = heading.group(1).strip()
            continue
        bullet = re.match(r"^- \*\*(.+?):\*\* (.+)$", line)
        if bullet and section and section != "Contents":
            issues.append({"section": section, "title": bullet.group(1).strip(), "disposition": bullet.group(2).strip()})
    if not issues:
        raise ValueError(f"no issue bullets in {warning_md}")
    return issues


def control_catalog(capabilities):
    """Markdown catalog of the loaded Director controls, the other action routes and the MCP commands from a live capabilities receipt."""
    controls = capabilities["presentation"]["controls"]
    lines = [
        "# Observatory Control Catalog",
        "",
        f"Generated from the live observatory.capabilities receipt of session `{capabilities['session']}`. Presence, help and routing describe the loaded Director; they do not claim every action passed native execution.",
        "",
        "## Contents",
        "",
        "- [Loaded Buttons](#loaded-buttons)",
        "- [Action Routes](#action-routes)",
        "- [MCP Commands](#mcp-commands)",
        "",
        "## Loaded Buttons",
        "",
    ]
    for control in controls:
        lines.append(f"### {control['section']}: {control['label']}")
        lines.append("")
        lines.append(f"- **Routing:** `{control['action']}` with `{json.dumps(control.get('params', {}), sort_keys=True)}`.")
        if control.get("help"):
            lines.append(f"- **Help:** {control['help']}")
        if control.get("prerequisite"):
            lines.append(f"- **Prerequisite at capture:** {control['prerequisite']}")
        lines.append("")
    lines += ["## Action Routes", ""]
    for action in capabilities["actions"]:
        parameters = capabilities["action_parameters"].get(action, {}).get("parameters", [])
        names = ", ".join(f"`{p['name']}`" + ("" if p.get("required") else f" (default {json.dumps(p.get('default'))})") for p in parameters) or "none"
        lines.append(f"- **`{action}`:** parameters {names}.")
    lines += ["", "## MCP Commands", ""]
    for command in capabilities["commands"]:
        lines.append(f"- **`{command}`**")
    lines.append("")
    return "\n".join(lines)


def package_manifest(out):
    """sha256 and byte count of every file in the staging directory, sorted by package-relative path."""
    out = Path(out)
    entries = {}
    files = sorted(p for p in out.rglob("*") if p.is_file() and p != out / "handoff/manifest.json")
    for index, path in enumerate(files, 1):
        entries[str(path.relative_to(out))] = {"sha256": sha256(path), "bytes": path.stat().st_size}
        if index % int(knob("OBS_PUBLICATION_PROGRESS_FILES", 500)) == 0:
            print(f"Publication manifest hashed {index}/{len(files)} files", flush=True)
    return entries


def readme(publication, requirements):
    """The package README: what the publication is, how it is laid out, how a member hydrates and launches it, what is and is not accepted."""
    accepted = [r for r in requirements if r["status_axes"]["accepted"].lower() not in ("no", "none", "open", "pending")]
    lines = [
        "# Solar System Observatory Publication",
        "",
        f"Published from attempt `{publication['source'].get('attempt_id', publication['source']['attempt_root'])}` at session `{publication['source']['session']}` on package commit `{publication['source']['commit']}`. The launch dependency closure of that session, with every file its stage names by path, is the payload under `attempt/`; every file is listed with its sha256 in `handoff/manifest.json`. No file names a member's home or scratch folder: the payload names this publication and the published Digital Twin package, and hydration rewrites both to the member's own attempt and clone.",
        "",
        f"Open `{publication.get('root_stage', 'attempt/' + publication['stage'])}` in USD Composer to view the scene as published. To run the observatory, hydrate a private attempt as below.",
        "",
        "## Contents",
        "",
        "- [Layout](#layout)",
        "- [Hydrate And Launch](#hydrate-and-launch)",
        "- [Mission Playback](#mission-playback)",
        "- [Acceptance](#acceptance)",
        "- [External References](#external-references)",
        "",
        "## Layout",
        "",
        "- **`solar_system_observatory.usdc`:** the root stage; it sublayers the published scene under `attempt/`.",
        "- **`attempt/`:** the attempt-relative payload: `outputs/config.json`, the reference trajectory pair, the selected scene and its textures and telescope assets, terrain, sky, ocean, Earth layers and solar products with their `latest.json` pointers, the VERITAS H asset, the mission trajectory archive with its leg records, `runtime_deps/` (container wheels) and `inputs/` (raw downloads with their source manifests).",
        "- **`handoff/`:** `requirements.json` (the OBS ledger with six status axes), `controls.json` and `control_catalog.md` (the live Director catalog), `issues.json` (the warning inventory), `publication.json` (source identity, closure digests, external dependencies) and `manifest.json` (every package file with sha256 and bytes).",
        f"- **`session_{publication['source']['session'][:8]}/`:** the publishing session's launch record, dependency receipt, status, first frame, console checks and Isaac log. Retained run records (this folder, `component_suite/`, `evidence/`, `film/` and `handoff/agent_logs/`) show private folder names as `${{HOME}}` and `${{DT_PRIVATE_SCRATCH}}`, as `handoff/publication.json` records.",
        "- **`component_suite/`:** one complete, source-bound passing receipt for each interpreter lane.",
        "- **`evidence/attempt/`:** the completed target surveys and all captured scientific buffers; retained for reuse without duplicating them during runtime hydration."
        + "".join(f" {item['target']} carries no survey in this version ({item['reason']})." for item in publication.get("omitted_surveys", [])),
        "- **`REPRODUCE.json`:** the canonical commit, the clean-clone recipe, the environment, the pinned publication the attempt was hydrated from and the publishing session's scheduler job.",
        "- **`film/`, `verification_notebook/`:** present when the publication carries them; each item lists its own manifest.",
        "- **`docs/`:** the handoff documents, the guide, the glossary, the observatory methods, the observatory state provider interface and the runtime configuration as published.",
        "",
        "## Hydrate And Launch",
        "",
        "A member never launches from this tree. Allocate a private attempt root, hydrate it from the publication and launch from the personal clone; the launcher refuses shared, retained and release roots.",
        "",
        "```bash",
        "cd ~/jwst_inspect/digital_twin",
        "R=$(python tools/allocate_attempt.py --study reuse_reproduction --experiment native_observatory_v1 | tail -1)",
        f"/usr/bin/python3 tools/observatory/launch.py --attempt \"$R\" --from-publication {publication['publication_root']} --dry-run",
        "/usr/bin/python3 tools/observatory/launch.py --attempt \"$R\"",
        "```",
        "",
        "The dry run hydrates the allocated attempt once. Subsequent launches use that attempt without `--from-publication`.",
        "",
        "Hydration copies `attempt/outputs`, `attempt/runtime_deps` and every JSON manifest under `attempt/inputs`, links each raw data file read-only, rewrites the publisher's absolute attempt and package paths inside JSON receipts and USD layers to the member's own, recomputes every `latest.json` pointer hash it changed, seeds the launcher's input hash cache from `handoff/manifest.json`, builds the CPU validation environment from `environment/observatory-validation.requirements.lock`, and writes `hydration.json` in the attempt with every rewritten file's hash before and after. The published scene becomes the attempt's default stage, so the first launch runs it with acceptance scope `existing default; scientific acceptance pending`: the publisher's native acceptance stays with the publisher's session receipts, and the member's own gates run on the member's session.",
        "",
        "## Mission Playback",
        "",
        f"{VERITAS_TRANSFER_DISCLOSURE} The overlay legend, the Director mission panel and the film's leg and burn chapters say so on screen, and the Director states each leg's recorded delta-v beside its reference line rather than as a budget.",
        "",
        "```bash",
        "P=\"$R/venv/bin/python tools/observatory/control.py --connection $R/connection.json\"",
        f"M=\"$R/{publication['mission']['veritas_manifest']}\"",
        "$P observatory.action --params \"{\\\"action\\\": \\\"mission\\\", \\\"running\\\": true, \\\"manifest\\\": \\\"$M\\\", \\\"config\\\": \\\"$PWD/config/observatory/encounter_jwst.json\\\"}\"",
        "$P observatory.action --params '{\"action\": \"focus\", \"target\": \"VERITAS\"}'",
        "```",
        "",
        f"The archive covers `{publication['mission']['coverage']['start_utc']}` to `{publication['mission']['coverage']['end_utc']}` ({', '.join(publication['mission']['segments'])}). Seeking into a dwell offers a physically checked handover through the `encounter` action. The target environment must match the archive reference, so the maintained film explicitly pauses, seeks and reseeds the environment before that handover while retaining the recorded inspector. `record_sequence` with `frames: survey` records the mounted-camera sweep with component coverage beside it. Recorded and actively controlled phases remain identified; fuel use is not a demo acceptance requirement.",
        "",
        "## Acceptance",
        "",
        f"`handoff/requirements.json` carries {len(requirements)} requirements with six independent axes each; {len(accepted)} carry an accepted scope. Read the axes, not this paragraph: an accepted scope is bounded to what its session receipts show, and a `published: no` axis means the requirement's own evidence is not in this package.",
        "",
        "## External References",
        "",
        "The payload references these files outside the attempt by absolute path; hydration verifies they exist and match the recorded sha256 before the first launch.",
        "",
    ]
    for path, checksum in sorted(publication["external_dependencies"].items()):
        lines.append(f"- `{path}` `{checksum[:12]}`")
    lines.append("")
    return "\n".join(lines)


def git_commit(root):
    process = subprocess.run(["git", "-C", str(root), "rev-parse", "HEAD"], capture_output=True, text=True)
    return process.stdout.strip() if process.returncode == 0 else "none"


def portable_dependencies(root, source_root, files):
    """Retain private upstream inputs and bind package files to the consumer's own checkout."""
    root, source_root = Path(root), Path(source_root)
    source_files, relocated, copies = {}, {}, {}

    def retained_sources(value, base):
        if isinstance(value, dict):
            if all(isinstance(value.get(key), str) for key in ("path", "retained_path", "sha256")):
                retained = contained_file(base, value["retained_path"])
                checked_artifact(retained, value["sha256"])
                relocated[value["path"]] = str(retained.relative_to(root))
            for child in value.values():
                retained_sources(child, base)
        elif isinstance(value, list):
            for child in value:
                retained_sources(child, base)

    for relative in files["inside"]:
        path = root / relative
        if path.suffix == ".json":
            retained_sources(json.loads(path.read_text()), path.parent)
    published_roots = tuple(Path(item).resolve() for item in knob("OBS_PUBLICATION_EXTERNAL_ROOTS", "/data/shared/assets,/data/shared/raw,/data/shared/containers").split(","))
    external = {}
    for name, checksum in files["external"].items():
        path = Path(name)
        if path.is_relative_to(source_root):
            source_files[str(path.relative_to(source_root))] = checksum
        elif name in relocated:
            continue
        elif any(path.is_relative_to(parent) for parent in published_roots):
            external[name] = checksum
        else:
            relative = f"{RAW_INPUT_DIR}/{RETAINED_DEPENDENCIES}/{checksum}/{path.name}"
            relocated[name] = relative
            # an attempt hydrated from an earlier package already retains this input at its content address; the payload carries it, so it is not copied twice
            if files["inside"].get(relative) == checksum:
                continue
            copies[relative] = {"path": name, "sha256": checksum}
    return {"external": external, "source_files": source_files, "relocated": relocated, "copies": copies}


def assemble(root, session, out, veritas_manifest, mission_archive, capabilities, publication_root, films=(), notebooks=(), source_root=None, closed_logs=(), log_index=None, suite_receipts=(), sweeps=(), mcp_receipt=None, omitted_surveys=(), reproduction=None):
    """Build the staging directory deterministically from the attempt's receipts; nothing is authored by hand."""
    root = Path(root).resolve()
    out = refuse_protected(out, "staging directory")
    if out.exists():
        raise FileExistsError(f"staging directory already exists: {out}")
    if notebooks:
        raise ValueError("assemble the candidate first, execute its verification notebook, then attach the proof with publish_package.py finalize")
    source_root = Path(source_root or package_root()).resolve()
    veritas_manifest = Path(veritas_manifest).resolve()
    mission_archive = Path(mission_archive).resolve()
    if not veritas_manifest.is_relative_to(root) or not mission_archive.is_relative_to(root):
        raise ValueError("the VERITAS manifest and the mission archive must live inside the published attempt")
    capabilities = json.loads(Path(capabilities).read_text())
    capabilities = capabilities.get("result", capabilities)
    if capabilities.get("session") != session:
        raise ValueError(f"capabilities receipt belongs to session {capabilities.get('session')}, not {session}")
    source_id = source_identity(source_root)
    retained_source = json.loads((root / "logs" / session / "source_identity.json").read_text())
    if retained_source != source_id:
        raise ValueError("publication session was launched from another source tree; finish changes and validate a fresh session")
    test_source = suite_test_identity(source_root)
    suites = checked_suites(suite_receipts, source_id, test_source)
    logs = closed_log_receipts(closed_logs, log_index or knob("OBS_AGENT_LOG_INDEX", "/data/groups/digital_twin/agent_logs/index.csv"))
    mcp_receipt = Path(mcp_receipt or "")
    mcp = json.loads(mcp_receipt.read_text())
    if mcp.get("status") != "passed" or mcp.get("identity", {}).get("session") != session:
        raise ValueError(f"MCP receipt did not pass for publication session {session}")
    minimum = int(knob("OBS_PUBLICATION_MIN_COMPONENTS", 8))
    surveys = [checked_sweep(path, root, minimum) for path in sweeps]
    targets = [target["name"] for target in json.loads((source_root / "config/observatory/reconstructed_targets.json").read_text())["targets"]]
    omitted = checked_omissions(omitted_surveys, [item["target"] for item in surveys], targets)
    reproduce = reproduction_record(root, session, reproduction)
    # the runtime's defaults for the mission action: the adapter pointer of the attempt and the mission archive pointer with its legs and sequence
    pointers = [path for path in (root / "outputs/assets/veritas/current.json", root / "outputs/mission/veritas_mission_v1/archive/latest.json") if path.is_file()]
    interpreter = usd_interpreter(root)
    files = payload(root, session, [veritas_manifest, mission_archive, *pointers], interpreter)
    for relative, checksum in files["inside"].items():
        checked_artifact(contained_file(root, relative), checksum)
    for path, checksum in files["external"].items():
        checked_artifact(path, checksum)
    dependencies = portable_dependencies(root, source_root, files)
    print(f"Publication payload inside={len(files['inside'])} external={len(files['external'])} session={session} out={out}", flush=True)
    attempt = out / "attempt"
    for rel in files["inside"]:
        link_or_copy(root / rel, attempt / rel)
    for relative, entry in dependencies["copies"].items():
        link_or_copy(Path(entry["path"]), attempt / relative)
    survey_files = {Path(path) for survey in surveys for path in survey["files"]}
    for path in sorted(survey_files):
        link_or_copy(path, out / SURVEY_EVIDENCE_ROOT / path.relative_to(root))
    session_dir = out / f"session_{session[:8]}"
    live = not (root / "logs" / session / "exit.json").is_file()
    if live:
        print(f"Publication session {session} has no exit record; its log and telemetry are copied as they stand now", flush=True)
    for name in SESSION_FILES:
        source = root / "logs" / session / name
        # a session's log and telemetry keep growing while it runs, so they are copied bytes, never links into the live files
        if source.is_file():
            session_dir.mkdir(parents=True, exist_ok=True)
            shutil.copy2(source, session_dir / name)
        elif source.is_dir():
            for path in sorted(p for p in source.rglob("*") if p.is_file()):
                (session_dir / name / path.relative_to(source)).parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(path, session_dir / name / path.relative_to(source))
    for suite in suites:
        for name in ("command.json", "result.json", "test_result.json", "regression.log"):
            path = Path(suite["directory"]) / name
            if path.is_file():
                link_or_copy(path, out / "component_suite" / suite["lane"] / name)
        suite["package_directory"] = f"component_suite/{suite['lane']}"
    for item in logs:
        link_or_copy(Path(item["path"]), out / item["package_path"])
    link_or_copy(mcp_receipt, out / "handoff/mcp_live.json")
    for group, items in (("film", films), ("verification_notebook", notebooks)):
        for item in items:
            item = Path(item).resolve()
            included_files = [item] if item.is_file() else sorted(p for p in item.rglob("*") if p.is_file())
            for path in included_files:
                link_or_copy(path, out / group / item.name / (path.relative_to(item) if item.is_dir() else path.name))
    # documents are copied, never linked: a published package is made read-only, and a link would carry that into the source tree
    for doc in DOC_SETS:
        source = source_root / doc
        paths = [source] if source.is_file() else sorted(p for p in source.rglob("*") if p.is_file() and "__pycache__" not in p.parts) if source.is_dir() else []
        for path in paths:
            destination = out / "docs" / doc / path.relative_to(source) if source.is_dir() else out / "docs" / doc
            destination.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(path, destination)
    handoff = out / "handoff"
    requirements = parse_requirements(source_root / "docs/handoffs/solar_system_observatory/handoff.md")
    atomic_json(handoff / "requirements.json", {"schema": "observatory-requirements-handoff-v2", "utc": utc(), "source": "docs/handoffs/solar_system_observatory/handoff.md", "source_sha256": sha256(source_root / "docs/handoffs/solar_system_observatory/handoff.md"), "requirements": requirements})
    atomic_json(handoff / "issues.json", {"schema": "observatory-issues-handoff-v2", "utc": utc(), "source": "docs/handoffs/solar_system_observatory/warning_inventory.md", "source_sha256": sha256(source_root / "docs/handoffs/solar_system_observatory/warning_inventory.md"), "issues": parse_issues(source_root / "docs/handoffs/solar_system_observatory/warning_inventory.md")})
    atomic_json(handoff / "controls.json", {"schema": "observatory-controls-handoff-v2", "utc": utc(), "session": session, "capabilities": capabilities})
    (handoff / "control_catalog.md").write_text(control_catalog(capabilities))
    archive = json.loads(mission_archive.read_text())
    # the package names the publication and the published Digital Twin package, never the publisher's attempt or clone
    published_attempt = Path(publication_root) / "attempt"
    published_package = str(knob("OBS_PUBLICATION_PACKAGE_ROOT", "/data/groups/digital_twin"))
    sealed = record_substitutions(root, knob("OBS_PUBLICATION_RECORDS", f"{published_package}/records/runs"))
    lineage, unretained = lineage_substitutions(root, files["inside"], published_attempt)
    print(f"Publication provenance sealed_folders={len(sealed)} retained_foreign_inputs={len(lineage)} unretained_foreign_inputs={len(unretained)}", flush=True)
    for foreign, missing in unretained.items():
        print(f"Publication foreign inputs not retained here, left for the audit foreign={foreign} missing={missing}", flush=True)
    substitutions = [(str(root), str(published_attempt)), (str(source_root), published_package), *lineage, *sealed, *[(name, str(published_attempt / relative)) for name, relative in dependencies["relocated"].items()]]
    original = {**files["inside"], **{relative: entry["sha256"] for relative, entry in dependencies["copies"].items()}}
    relocation = relocate_staging(out, substitutions, original, interpreter, redaction_pairs(), published_attempt)
    # the publication records the surveys as a reader verifies them, from the staged evidence and the published attempt root
    for item in surveys:
        staged = checked_sweep(out / SURVEY_EVIDENCE_ROOT / Path(item["directory"]).relative_to(root), out / SURVEY_EVIDENCE_ROOT, minimum, source_attempt=published_attempt)
        item.update(manifest_sha256=staged["manifest_sha256"], coverage_sha256=staged["coverage_sha256"])
    relocate = path_replacer(substitutions)
    logs = [{**item, "path": relocate(item["path"]), "package_sha256": sha256(out / item["package_path"])} for item in logs]
    for suite in suites:
        suite["directory"] = relocate(suite["directory"])
    stage_relative = Path(json.loads((root / "logs" / session / "launch.json").read_text())["stage"]).relative_to(root)
    root_stage = out / "solar_system_observatory.usdc"
    documentation = "Solar System Observatory publication root: sublayers the published scene so the package opens directly"
    wrapper = usd_tool("wrap", {"out": str(root_stage), "sublayer": f"./attempt/{stage_relative}", "source": str(out / "attempt" / stage_relative), "documentation": documentation}, interpreter)
    print(f"Publication root stage {root_stage} sublayer={wrapper['sublayer']} default_prim={wrapper['default_prim']}", flush=True)
    publication = {
        "schema": PACKAGE_SCHEMA,
        "utc": utc(),
        "publication_root": str(publication_root),
        "root_stage": root_stage.name,
        "source": {"attempt_root": str(published_attempt), "package_root": published_package, "attempt_id": root.name, "session": session, "session_live_at_staging": live, "commit": git_commit(source_root), "identity": source_id, "test_identity": test_source, "launch_receipt": {"scene_sha256": files["receipt"]["scene_sha256"], "dependencies_sha256": files["receipt"]["dependencies_sha256"], "source_runtime_sha256": files["receipt"]["source_runtime_sha256"], "runtime_image_sha256": files["receipt"]["runtime_image_sha256"]}},
        "relocation": {
            "targets": [str(published_attempt), published_package],
            "payload_rewritten": len(relocation["rewritten"]),
            "rewritten": relocation["rewritten"],
            "repointed": len(relocation["repointed"]),
            "evidence_repointed": len(relocation["evidence_repointed"]),
            "rekeyed_reference_paths": relocation["rekeyed"],
            "sealed_folders": [record for _, record in sealed],
            "retained_foreign_inputs": [Path(source).parent.name for source, _ in lineage],
            "rule": "every occurrence of the publisher's attempt root, package clone and retained private inputs was rewritten to the publication's attempt and the published package before hashing; raw inputs named inside an earlier attempt that this attempt retains at the same path name the publication's copy, and folders sealed under the group's records name their record; hydration rewrites the publication's paths to the member's own",
        },
        "provenance_redaction": {"records": list(REDACTED_RECORDS), "files": len(relocation["redacted"]), "tokens": {"${HOME}": "a local account's home folder", "${DT_PRIVATE_SCRATCH}": "a local account's private folder in /data/scratch", "${DT_PRIVATE_SCRATCH2}": "a local account's private folder in /data/scratch2", OTHER_SCRATCH_TOKEN.rstrip("/"): "any other folder in /data/scratch a retained record names", OTHER_SCRATCH2_TOKEN.rstrip("/"): "any other folder in /data/scratch2 a retained record names"}, "rule": "retained run records keep their bytes except that private folder names become these tokens; closed agent logs keep their index sha256 beside the packaged one"},
        "stage": str(Path(json.loads((root / "logs" / session / "launch.json").read_text())["stage"]).relative_to(root)),
        "mission": {"veritas_manifest": str(veritas_manifest.relative_to(root)), "archive": str(mission_archive.relative_to(root)), "coverage": archive["coverage"], "segments": [segment["name"] for segment in archive["segments"]]},
        "pointer_subtrees": list(POINTER_SUBTREES),
        "raw_input_dir": RAW_INPUT_DIR,
        "external_dependencies": dependencies["external"],
        "source_dependencies": dependencies["source_files"],
        "relocated_dependencies": {},
        "retained_dependencies": {str(published_attempt / relative): checksum for relative, checksum in sorted({relative: entry["sha256"] for relative, entry in dependencies["copies"].items()}.items())},
        "payload_files": len(files["inside"]),
        "closed_agent_logs": logs,
        "component_suites": suites,
        "surveys": [{**{key: relocate(value) if isinstance(value, str) else value for key, value in item.items() if key != "files"}, "package_directory": f"{SURVEY_EVIDENCE_ROOT}/{Path(item['directory']).relative_to(root)}", "files_verified": len(item["files"])} for item in surveys],
        "survey_evidence_root": SURVEY_EVIDENCE_ROOT,
        "required_targets": targets,
        "omitted_surveys": omitted,
        "reproduction": "REPRODUCE.json",
        "mcp_receipt": "handoff/mcp_live.json",
        "verification_scope": "candidate contents, full buffer hashes and declared survey coverage; the current verification session log binds the later forge request and is not an input to itself",
    }
    atomic_json(handoff / "publication.json", publication)
    atomic_json(out / "REPRODUCE.json", reproduce)
    (out / "README.md").write_text(readme(publication, requirements))
    manifest = package_manifest(out)
    atomic_json(handoff / "manifest.json", {"schema": "observatory-publication-manifest-v1", "utc": utc(), "files": manifest, "count": len(manifest), "bytes": sum(item["bytes"] for item in manifest.values())})
    print(f"Publication staged files={len(manifest)} bytes={sum(item['bytes'] for item in manifest.values())} out={out}", flush=True)
    audit = publication_audit(out, publication_root, interpreter)
    print(f"Publication audit private_findings={len(audit['private']['findings'])} usd_closure_findings={len(audit['usd_closure'])} missing_record_paths={len(audit['records'])}; publish_package.py audit lists them and finalize refuses any", flush=True)
    return out


def verify_publication(publication_root):
    """Every manifest entry present with its recorded sha256 and size; the publication is refused otherwise."""
    publication_root = Path(publication_root).resolve()
    manifest = json.loads((publication_root / "handoff/manifest.json").read_text())
    expected = set(manifest["files"])
    inventory = list(publication_root.rglob("*"))
    links = [str(path.relative_to(publication_root)) for path in inventory if path.is_symlink()]
    actual = {str(path.relative_to(publication_root)) for path in inventory if path.is_file()}
    extras = actual - expected - {"handoff/manifest.json"} - CUSTODY_FILES
    if extras or links or manifest["count"] != len(expected) or manifest["bytes"] != sum(item["bytes"] for item in manifest["files"].values()):
        raise ValueError(f"publication inventory mismatch: extras={sorted(extras)} symlinks={links}")
    mismatched = []
    for index, (rel, item) in enumerate(manifest["files"].items(), 1):
        try:
            path = contained_file(publication_root, rel)
            checked_artifact(path, item["sha256"], item["bytes"])
        except (ValueError, FileNotFoundError):
            mismatched.append(rel)
        if index % int(knob("OBS_PUBLICATION_PROGRESS_FILES", 500)) == 0:
            print(f"Publication verification {index}/{manifest['count']} files, mismatched={len(mismatched)}", flush=True)
    if mismatched:
        raise ValueError(f"publication manifest mismatch on {len(mismatched)} files, first {mismatched[:3]}")
    return manifest


def finalize(publication_root, proof_set, run_summary):
    """Attach a complete proof set to its unchanged verified candidate without recursive verification."""
    root = refuse_protected(publication_root, "candidate finalization")
    if (root / "handoff/finalization.json").exists():
        raise FileExistsError(f"candidate already finalized: {root}")
    summary_path, proof_set = Path(run_summary).resolve(), Path(proof_set).resolve()
    summary = json.loads(summary_path.read_text())
    publication = json.loads((root / "handoff/publication.json").read_text())
    candidate_digest = sha256(root / "handoff/manifest.json")
    if summary.get("acceptance_green") is not True or summary.get("run_mode") != "full" or summary.get("publication_manifest_sha256") != candidate_digest or summary.get("source_identity_now") != publication["source"]["identity"]["sha256"]:
        raise ValueError("notebook summary is not a green full verification of this exact candidate and source")
    proof_manifest = json.loads((proof_set / "manifest.json").read_text())
    records = proof_manifest.get("files", [])
    if proof_manifest.get("schema") != "dt-notebook-proof-set-v1" or sorted(item.get("kind", "") for item in records) != ["html", "ipynb", "pdf"]:
        raise ValueError("finalization needs one complete notebook, HTML and PDF proof set")
    proof_files = []
    for item in records:
        path = contained_file(proof_set.parent, item["path"])
        if not path.is_relative_to(proof_set) or item.get("run_mode") != "full" or item.get("run_id") != summary.get("run_id") or not item.get("slurm_job_id") or item["slurm_job_id"] != summary.get("slurm_job_id"):
            raise ValueError(f"proof file has another run or allocation identity: {path}")
        checked_artifact(path, item["sha256"], item["bytes"])
        if item["kind"] == "ipynb":
            notebook = json.loads(path.read_text())
            cells = [cell for cell in notebook.get("cells", []) if cell.get("cell_type") == "code"]
            if not cells or any(cell.get("execution_count") is None or not cell.get("outputs") or any(output.get("output_type") == "error" for output in cell.get("outputs", [])) for cell in cells):
                raise ValueError(f"verification notebook is incomplete or failed: {path}")
        proof_files.append(path)
    verify_publication(root)
    # a package that names anyone's private folder, or a stage whose assets resolve outside it, is not published
    audit = publication_audit(root, publication["publication_root"])
    proof_findings = private_path_findings(proof_set)["findings"] + private_matches(summary_path.read_bytes(), set(local_accounts()), int(knob("OBS_AUDIT_SAMPLES_PER_FILE", 5)))
    if audit["private"]["findings"] or audit["usd_closure"] or audit["records"] or proof_findings:
        raise ValueError(
            f"finalization refused: private_findings={len(audit['private']['findings'])} usd_closure_findings={len(audit['usd_closure'])} missing_record_paths={len(audit['records'])} proof_set_findings={len(proof_findings)}; run publish_package.py audit --candidate {root}"
        )
    destination = root / "verification_notebook" / proof_set.name
    destination.mkdir(parents=True, exist_ok=False)
    for path in [*proof_files, proof_set / "manifest.json"]:
        shutil.copy2(path, destination / path.name)
    shutil.copy2(summary_path, destination / "verification_run_summary.json")
    shutil.copy2(root / "handoff/manifest.json", destination / "verified_candidate_manifest.json")
    atomic_json(root / "handoff/finalization.json", {"schema": "observatory-publication-finalization-v1", "utc": utc(), "verified_candidate_sha256": candidate_digest, "proof_set": str(destination.relative_to(root)), "run_id": summary["run_id"], "slurm_job_id": summary["slurm_job_id"], "scope": "the executed proof verifies the preserved candidate manifest; the final custody manifest additionally hashes this proof set"})
    entries = package_manifest(root)
    atomic_json(root / "handoff/manifest.json", {"schema": "observatory-publication-manifest-v1", "utc": utc(), "files": entries, "count": len(entries), "bytes": sum(item["bytes"] for item in entries.values())})
    # the asset tool keeps each file's mode, so a file staged 0400 would stay unreadable to members once published
    changed = normalize_modes(root)
    print(f"Publication finalized candidate_sha256={candidate_digest} proof={destination} files={len(entries)} modes_made_readable={changed}", flush=True)
    return root


def normalize_modes(root):
    """Make every candidate file readable to every account and writable by no group or other, keeping the owner's write bit; returns how many changed."""
    changed = 0
    for path in Path(root).rglob("*"):
        if path.is_file() and not path.is_symlink():
            mode = path.stat().st_mode & 0o777
            # a staged file can be a hard link into the publishing attempt, whose own session must still write it
            wanted = (mode | 0o444) & ~0o022
            if wanted != mode:
                path.chmod(wanted)
                changed += 1
    return changed


def rewrite_usd_layers(paths, substitutions, interpreter, within=None):
    """Rewrite source prefixes in the copied USD layers' asset paths, string values, time samples and customData with an interpreter that carries pxr; returns each layer's counts. `within` maps the package's published root to its staged copy so asset paths into the package become layer-relative."""
    if not paths:
        return {}
    request = {"layers": [str(path) for path in paths], "substitutions": [list(pair) for pair in substitutions]}
    if within:
        request["within"] = within
    return usd_tool("rewrite", request, interpreter)


def rebuild_reconstruction(attempt, target_package_root, interpreter):
    """Rebuild the maneuver reconstruction in the hydrated attempt with the launcher's own rebuild command and compare every burn with the published artifact; the recorded identity names the relocated event table, so the artifact cannot be reused as copied."""
    published = attempt / "outputs/mission/maneuver_reconstruction.json"
    if not published.is_file():
        return None
    before = json.loads(published.read_text())
    tool = Path(target_package_root) / "tools/observatory/reconstruct_maneuvers.py"
    print(f"Hydration rebuilding the maneuver reconstruction tool={tool} attempt={attempt}", flush=True)
    process = subprocess.run([str(interpreter), str(tool), "--attempt", str(attempt)], env={**os.environ, "PYTHONPATH": str(Path(target_package_root) / "src")}, text=True, capture_output=True)
    if process.returncode:
        raise RuntimeError(f"maneuver reconstruction rebuild failed: {process.stderr.strip()[-2000:]}")
    after = json.loads(published.read_text())
    if len(after["burns"]) != len(before["burns"]):
        raise ValueError(f"rebuilt reconstruction has {len(after['burns'])} burns against {len(before['burns'])} published")
    tolerance = float(knob("OBS_HYDRATION_RECONSTRUCTION_TOL_M_S", 1e-6))
    worst = 0.0
    for mine, theirs in zip(after["burns"], before["burns"], strict=False):
        if mine.get("applied") != theirs.get("applied") or mine.get("event") != theirs.get("event"):
            raise ValueError(f"rebuilt burn differs from the published one: {mine.get('event')}")
        if mine.get("delta_v_m_s") is not None and theirs.get("delta_v_m_s") is not None:
            worst = max(worst, abs(float(mine["delta_v_m_s"]) - float(theirs["delta_v_m_s"])))
    if worst > tolerance:
        raise ValueError(f"rebuilt reconstruction differs from the published burns by {worst} m/s against the {tolerance} m/s tolerance")
    print(f"Hydration reconstruction rebuilt burns={len(after['burns'])} max_delta_v_difference_m_s={worst} tolerance={tolerance}", flush=True)
    return {"rebuilt": True, "burns": len(after["burns"]), "max_delta_v_difference_m_s": worst, "tolerance_m_s": tolerance, "published_sha256": sha256_text(json.dumps(before, sort_keys=True)), "rebuilt_sha256": sha256(published), "log": process.stdout[-4000:]}


def sha256_text(text):
    import hashlib

    return hashlib.sha256(text.encode()).hexdigest()


def rebind_hydrated_hashes(attempt, manifest, json_files, rewritten):
    """Rebind verified artifact digests in dependency order after relocation changes their bytes."""
    original = {attempt / Path(relative).relative_to("attempt"): item["sha256"] for relative, item in manifest["files"].items() if relative.startswith("attempt/")}
    by_digest = {}
    for path, checksum in original.items():
        by_digest.setdefault(checksum, set()).add(path)
    documents = {path: json.loads(path.read_text()) for path in json_files}
    graph = {path: set().union(*(by_digest.get(value, set()) for value in walk_strings(document))) for path, document in documents.items()}
    digests = {path: rewritten.get(str(path.relative_to(attempt)), {}).get("after", checksum) for path, checksum in original.items()}
    repointed = {}

    def replacement(checksum):
        candidates = by_digest.get(checksum, ())
        identities = {digests[path] for path in candidates}
        if len(identities) > 1:
            raise ValueError(f"relocated digest is ambiguous across retained copies: {checksum}")
        return next(iter(identities)) if identities else checksum

    def update(value, changes, trail=""):
        if isinstance(value, dict):
            result = {key: update(child, changes, f"{trail}{key}/") for key, child in value.items()}
            if "bytes" in value and isinstance(value.get("sha256"), str) and value["sha256"] in by_digest and result["sha256"] != value["sha256"]:
                sizes = {path.stat().st_size for path in by_digest[value["sha256"]]}
                if len(sizes) != 1:
                    raise ValueError("relocated copies have ambiguous byte counts")
                result["bytes"] = next(iter(sizes))
            return result
        if isinstance(value, list):
            return [update(child, changes, f"{trail}{index}/") for index, child in enumerate(value)]
        if isinstance(value, str):
            updated = replacement(value)
            if updated != value:
                changes[trail.rstrip("/")] = updated
            return updated
        return value

    try:
        order = tuple(TopologicalSorter(graph).static_order())
    except CycleError as exc:
        raise ValueError("retained artifact hashes form a cycle; hydration cannot safely rebind them") from exc
    for path in order:
        if path not in documents:
            continue
        changes = {}
        changed = update(documents[path], changes)
        if changes:
            before = original.get(path) or sha256(path)
            atomic_json(path, changed)
            relative = str(path.relative_to(attempt))
            repointed[relative] = changes
            rewritten[relative] = {**rewritten.get(relative, {"before": before, "kind": "json"}), "after": sha256(path)}
        digests[path] = sha256(path)
    return repointed


def rekey_reference_paths(attempt, rewritten=None, alias=None):
    """Re-key each relocated reference path cache: its key hashes a source that names the kernels by absolute path, so after relocation the cache directory, its manifest and every retained copy of that manifest carry the new key; each document it rewrites is recorded in rewritten with its new digest. alias is the root the documents name when it differs from where the files sit (a staged publication names its published location)."""
    alias = Path(alias) if alias else attempt
    renames = {}
    # the payload carries the selected manifest and the archive it names; a cache directory's own manifest travels only when the closure listed it
    for manifest_path in [attempt / "outputs/reference_paths.json", *sorted((attempt / "outputs/reference_paths").glob("*/*/manifest.json"))]:
        if not manifest_path.is_file():
            continue
        manifest = json.loads(manifest_path.read_text())
        if manifest.get("schema") != "observatory-reference-paths-v2" or manifest["key"] in renames:
            continue
        key = hashlib.sha256(json.dumps(manifest["source"], sort_keys=True).encode()).hexdigest()
        if key == manifest["key"]:
            continue
        named = Path(manifest["path"]).parent
        old = attempt / named.relative_to(alias) if named.is_relative_to(alias) else named
        if old.name != manifest["key"] or not old.is_dir() or not old.is_relative_to(attempt / "outputs/reference_paths"):
            raise ValueError(f"reference path archive {manifest['path']} does not sit in the cache directory of its key {manifest['key']}")
        new = old.with_name(key)
        if new.exists():
            raise FileExistsError(f"re-keyed reference path cache already exists: {new}")
        old.rename(new)
        renames[manifest["key"]] = (key, str(named), str(named.with_name(key)))
    if not renames:
        return {}
    directories = sorted(((old, new) for _key, old, new in renames.values()), key=lambda item: -len(item[0]))
    keys = {old: new for old, (new, _old_dir, _new_dir) in renames.items()}

    def rekey(value):
        if isinstance(value, dict):
            return {rekey(name): rekey(nested) for name, nested in value.items()}
        if isinstance(value, list):
            return [rekey(nested) for nested in value]
        if isinstance(value, str):
            value = keys.get(value, value)
            return substitute(value, directories)
        return value

    documents = [attempt / "outputs/reference_paths.json", *sorted((attempt / "outputs/reference_paths").rglob("*.json"))]
    for path in documents:
        if not path.is_file() or path.is_symlink():
            continue
        before = sha256(path)
        document = json.loads(path.read_text())
        changed = rekey(document)
        if changed != document:
            atomic_json(path, changed)
            if rewritten is not None:
                # the hash cache is seeded from these digests, so a document rewritten after the JSON pass carries its bytes as they now are
                relative = str(path.relative_to(attempt))
                rewritten[relative] = {**rewritten.get(relative, {"before": before, "kind": "json"}), "after": sha256(path)}
    return {old: {"key": new, "from": str(Path(old_dir).relative_to(alias)), "to": str(Path(new_dir).relative_to(alias))} for old, (new, old_dir, new_dir) in renames.items()}


def copy_private_payload(source, destination, checksum, size):
    """Atomically create independent owner-writable bytes for later private relocation."""
    source, destination = Path(source), Path(destination)
    if destination.is_symlink() or destination.parent.resolve() != destination.parent:
        raise ValueError(f"private hydration copy cannot traverse a symlink: {destination}")
    descriptor, name = tempfile.mkstemp(prefix=destination.name + ".", suffix=".hydrating", dir=destination.parent)
    os.close(descriptor)
    temporary = Path(name)
    try:
        shutil.copy2(source, temporary)
        temporary.chmod(temporary.stat().st_mode | file_stat.S_IWUSR)
        checked_artifact(temporary, checksum, size)
        temporary.replace(destination)
    finally:
        temporary.unlink(missing_ok=True)


def linked_in_place(relative, raw_input_dir, link_payload):
    """A payload file hydration leaves in the read-only publication behind one link: raw data always, and with link_payload every output the relocation never rewrites (anything but JSON and USD layers)."""
    if relative.suffix == ".json":
        return False
    return relative.parts[0] == raw_input_dir or (link_payload and relative.parts[0] == "outputs" and relative.suffix not in USD_SUFFIXES)


def check_partial_hydration(attempt, publication_root, manifest, raw_input_dir, link_payload=False):
    """Reuse only untouched payload copies and exact immutable raw-data links."""
    retained = set()
    for rel, item in manifest["files"].items():
        if not rel.startswith("attempt/"):
            continue
        relative = Path(rel).relative_to("attempt")
        destination = attempt / relative
        if destination.parent.resolve() != destination.parent:
            raise ValueError(f"hydration parent is a symlink: {destination.parent}")
        if not destination.exists() and not destination.is_symlink():
            continue
        if linked_in_place(relative, raw_input_dir, link_payload):
            if not destination.is_symlink() or destination.resolve() != publication_root / rel:
                raise ValueError(f"existing linked hydration input is not the expected publication link: {destination}")
        else:
            if destination.is_symlink():
                raise ValueError(f"mutable hydration payload cannot be a symlink: {destination}")
            try:
                checked_artifact(destination, item["sha256"], item["bytes"])
            except (ValueError, FileNotFoundError) as exc:
                raise ValueError(f"partial hydration has relocated or changed bytes; preserve this attempt and allocate another: {destination}") from exc
        retained.add(str(relative))
    return retained


def hydrate(publication_root, attempt_root, target_package_root=None, python=None, interpreter=None, release_rebuild=False, parent=None, link_payload=False):
    """Copy the payload into an attempt root under parent (either private scratch folder by default), relocate every absolute path to it, seed the hash cache and write the hydration receipt."""
    publication_root = Path(publication_root).resolve()
    attempt = Path(attempt_root).resolve()
    refuse_protected(attempt, "attempt root")
    parents = (Path(parent).resolve(),) if parent is not None else private_scratches()
    if not any(attempt.is_relative_to(folder) for folder in parents):
        raise ValueError(f"hydration needs an attempt root under {' or '.join(map(str, parents))}, not {attempt}")
    if not (attempt / "attempt.json").is_file():
        raise FileNotFoundError(f"attempt root was not allocated (no attempt.json): {attempt}; run tools/allocate_attempt.py first")
    if (attempt / "hydration.json").exists():
        raise FileExistsError(f"attempt root already carries a hydration receipt: {attempt}")
    target_package_root = Path(target_package_root or package_root()).resolve()
    manifest = verify_publication(publication_root)
    publication = json.loads((publication_root / "handoff/publication.json").read_text())
    source_attempt = publication["source"]["attempt_root"]
    source_package = publication["source"]["package_root"]
    # the published package maps to the member's clone entry by entry, so a path into the group's records or logs, which no clone carries, is left as published
    package_pairs = [(f"{source_package}/{child.name}", str(child)) for child in sorted(target_package_root.iterdir())]
    substitutions = sorted({source_attempt: str(attempt), **dict(package_pairs)}.items(), key=lambda item: -len(item[0]))
    substitutions = sorted([*substitutions, *[(original, str(attempt / relative)) for original, relative in publication.get("relocated_dependencies", {}).items()]], key=lambda item: -len(item[0]))
    # a release attempt rebuilds the scene from a checkout that deliberately changes what the published scene was built from; anyone else must match it
    source_changes = {}
    for relative, checksum in publication.get("source_dependencies", {}).items():
        path = contained_file(target_package_root, relative)
        if release_rebuild and path.is_file() and sha256(path) != checksum:
            source_changes[relative] = {"published_sha256": checksum, "checkout_sha256": sha256(path)}
            print(f"[hydration release rebuild] source dependency changed path={relative} published={checksum[:12]} checkout={source_changes[relative]['checkout_sha256'][:12]}; the scene must be rebuilt before launch", flush=True)
            continue
        checked_artifact(path, checksum)
    external = publication["external_dependencies"]
    present = {path: Path(path).resolve() for path in external if Path(path).is_file()}
    print(f"External dependency verification files={len(external)} present={len(present)} bytes={sum(p.stat().st_size for p in present.values())}", flush=True)
    # the identity is read before hashing, so a file that changes while it is hashed fails the digest or is hashed again at launch
    verified_external, missing = {}, [path for path in external if path not in present]
    for index, (path, resolved) in enumerate(present.items(), 1):
        stat = resolved.stat()
        if sha256(resolved) == external[path]:
            verified_external[str(resolved)] = {"identity": {"path": str(resolved), "size": stat.st_size, "mtime_ns": stat.st_mtime_ns, "ctime_ns": stat.st_ctime_ns, "inode": stat.st_ino}, "sha256": external[path], "verified_utc": utc()}
        else:
            missing.append(path)
        if index % int(knob("OBS_PUBLICATION_PROGRESS_FILES", 500)) == 0 or index == len(present):
            print(f"External dependency verification {index}/{len(present)} files, mismatched={len(missing)}", flush=True)
    if missing:
        raise FileNotFoundError(f"external dependencies missing or changed: {missing[:5]}")
    payload_root = publication_root / "attempt"
    target_configuration = json.loads((target_package_root / "config/observatory/observatory.json").read_text())
    # a legacy asset alias an earlier package carried moves to its pinned version path, as the asset rules require of every config and record
    legacy = legacy_substitutions()
    substitutions = sorted([*substitutions, *legacy], key=lambda item: -len(item[0]))
    # a raw subject the package reads from a shared dataset stays out of the attempt; its published paths relocate to that dataset
    shared = shared_input_subjects(attempt, target_configuration)
    shared_files = shared_published_inputs(manifest["files"], publication["raw_input_dir"], shared)
    substitutions = sorted([*substitutions, *[(f"{source_attempt}/{publication['raw_input_dir']}/{subject}", str(path)) for subject, path in shared.items()]], key=lambda item: -len(item[0]))
    retained = check_partial_hydration(attempt, publication_root, manifest, publication["raw_input_dir"], link_payload)
    copied, linked = [], []
    for rel in sorted(item for item in manifest["files"] if item.startswith("attempt/") and item not in shared_files):
        relative = Path(rel).relative_to("attempt")
        destination = attempt / relative
        destination.parent.mkdir(parents=True, exist_ok=True)
        # raw downloads (and, with link_payload, unrewritten outputs) stay in the read-only publication behind one link per file; JSON manifests and USD layers are copied so their absolute paths can be relocated
        if linked_in_place(relative, publication["raw_input_dir"], link_payload):
            if str(relative) not in retained:
                destination.symlink_to(payload_root / relative)
            linked.append(str(relative))
        else:
            if str(relative) not in retained or destination.stat().st_nlink != 1:
                item = manifest["files"][rel]
                copy_private_payload(payload_root / relative, destination, item["sha256"], item["bytes"])
            else:
                destination.chmod(destination.stat().st_mode | file_stat.S_IWUSR)
            copied.append(str(relative))
    print(f"Hydration private files={len(copied)} linked raw files={len(linked)} verified reused files={len(retained)} legacy aliases={len(legacy)} attempt={attempt}", flush=True)
    if interpreter is None:
        # the attempt's own CPU validation environment carries pxr for the layer rewrite and serves the launcher's scene closure afterwards
        python = Path(python or knob("OBS_VALIDATION_PYTHON", "/usr/bin/python3.11"))
        environment = subprocess.run(
            [str(python), "-m", "observatory.cli.data.prepare_validation_environment", "--attempt", str(attempt), "--python", str(python)],
            env={**os.environ, "PYTHONPATH": str(target_package_root / "src")},
            text=True,
        )
        if environment.returncode:
            raise RuntimeError("validation environment preparation failed; see logs/validation_environment under the attempt")
        interpreter = attempt / "venv/bin/python"
    interpreter = Path(interpreter)
    rewritten = {}
    json_files = sorted(p for p in list((attempt / "outputs").rglob("*.json")) + list((attempt / publication["raw_input_dir"]).rglob("*.json")) if p.is_file() and not p.is_symlink())
    relocate = path_replacer(substitutions)
    for path in json_files:
        before = sha256(path)
        if rewrite_text(path, relocate):
            json.loads(path.read_text())
            rewritten[str(path.relative_to(attempt))] = {"before": before, "after": sha256(path), "kind": "json"}
    layers = sorted(p for p in (attempt / "outputs").rglob("*") if p.is_file() and p.suffix in (".usd", ".usda", ".usdc"))
    for path, counts in rewrite_usd_layers(layers, substitutions, interpreter).items():
        if counts["asset_paths"] or counts["strings"]:
            rel = str(Path(path).relative_to(attempt))
            rewritten[rel] = {"before": manifest["files"]["attempt/" + rel]["sha256"], "after": sha256(path), "kind": "usd", **counts}
    reconstruction = rebuild_reconstruction(attempt, target_package_root, interpreter)
    if reconstruction is not None:
        path = attempt / "outputs/mission/maneuver_reconstruction.json"
        relative = str(path.relative_to(attempt))
        rewritten[relative] = {"before": manifest["files"]["attempt/" + relative]["sha256"], "after": sha256(path), "kind": "rebuilt reconstruction"}
    repointed = rebind_hydrated_hashes(attempt, manifest, json_files, rewritten)
    rekeyed = rekey_reference_paths(attempt, rewritten)
    json_files = sorted(p for p in list((attempt / "outputs").rglob("*.json")) + list((attempt / publication["raw_input_dir"]).rglob("*.json")) if p.is_file() and not p.is_symlink())
    stage = attempt / publication["stage"]
    default = attempt / "outputs/solar_system_observatory.usdc"
    if not stage.is_file():
        raise FileNotFoundError(f"published stage missing after hydration: {stage}")
    if stage != default:
        shutil.copy2(stage, default)
        # a package layer names package files relative to itself, so the copy's relative asset paths follow it to its folder
        usd_tool("reanchor", {"layer": str(default), "origin": str(stage.parent)}, interpreter)
    cache = {}
    for rel, item in manifest["files"].items():
        if not rel.startswith("attempt/"):
            continue
        path = attempt / Path(rel).relative_to("attempt")
        try:
            resolved = path.resolve(strict=True)
        except FileNotFoundError:
            continue
        stat = resolved.stat()
        checksum = rewritten.get(str(path.relative_to(attempt)), {}).get("after", item["sha256"])
        if str(path.relative_to(attempt)) in repointed:
            checksum = sha256(path)
        cache[str(resolved)] = {"identity": {"path": str(resolved), "size": stat.st_size, "mtime_ns": stat.st_mtime_ns, "ctime_ns": stat.st_ctime_ns, "inode": stat.st_ino}, "sha256": checksum, "verified_utc": utc()}
    for rel, shared_path in shared_files.items():
        if shared_path.endswith(".json"):
            continue
        stat = Path(shared_path).stat()
        cache[shared_path] = {"identity": {"path": shared_path, "size": stat.st_size, "mtime_ns": stat.st_mtime_ns, "ctime_ns": stat.st_ctime_ns, "inode": stat.st_ino}, "sha256": manifest["files"][rel]["sha256"], "verified_utc": utc()}
    # the external dependencies were hashed against the publication above; the launch reads them through this cache instead of hashing them again
    for resolved, entry in verified_external.items():
        cache.setdefault(resolved, entry)
    (attempt / "runtime").mkdir(exist_ok=True)
    atomic_json(attempt / "runtime/input_hash_cache.json", cache)
    dangling = []
    for path in json_files:
        for value in walk_strings(json.loads(path.read_text())):
            # a provenance citation may carry its file's sha256 prefix after an @, which must still name those bytes
            if value.startswith(str(attempt) + "/") and not cited_file_present(*digest_citation(value)):
                dangling.append((str(path.relative_to(attempt)), value))
    receipt = {
        "schema": HYDRATION_SCHEMA,
        "utc": utc(),
        "publication_root": str(publication_root),
        "publication_manifest_sha256": sha256(publication_root / "handoff/manifest.json"),
        "source": publication["source"],
        "attempt_root": str(attempt),
        "package_root": str(target_package_root),
        "substitutions": substitutions,
        "copied_files": len(copied),
        "linked_raw_files": len(linked),
        "linked_payload": link_payload,
        "attempt_parent": str(parent),
        "shared_raw_inputs": {"subjects": {subject: str(path) for subject, path in shared.items()}, "files": len(shared_files)},
        "legacy_aliases": {"mapping": str(legacy_mapping()), "pairs": len(legacy)},
        "release_rebuild": {"requested": release_rebuild, "source_dependencies_changed": source_changes},
        "verified_reused_files": len(retained),
        "rewritten": rewritten,
        "repointed": repointed,
        "rekeyed_reference_paths": rekeyed,
        "default_stage": {"path": str(default), "sha256": sha256(default), "published_stage": publication["stage"]},
        "maneuver_reconstruction": reconstruction,
        "interpreter": str(interpreter),
        "hash_cache_entries": len(cache),
        "dangling_references": dangling,
        "acceptance_scope": "hydrated publication; the publisher's native acceptance stays with its session receipts, this attempt's gates are pending",
    }
    atomic_json(attempt / "hydration.json", receipt)
    if dangling:
        raise ValueError(f"hydrated receipts reference {len(dangling)} paths that do not exist, first {dangling[:3]}; see hydration.json")
    print(f"Hydration complete attempt={attempt} rewritten={len(rewritten)} repointed={len(repointed)} default_stage={default} receipt={attempt / 'hydration.json'}", flush=True)
    return receipt
