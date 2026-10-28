"""We list the seeds earlier attempts already flew, and refuse a plan that would fly one of them again, so a held-out seed set stays unseen (D-jwei-083)."""

from __future__ import annotations

import csv
import datetime
import hashlib
import io
import json
import os
from pathlib import Path

from r2p_harness import base, export, streams
from r2p_harness.knobs import knob_bool, knob_str

# the knob naming a registry CSV whose seed column a plan must not meet; empty, the default, plans without the check
KNOB = "R2P_SEED_EXCLUDE_FILE"
# the knob letting cli seed-registry write a registry although a plan, a folder or an evidence file outside any attempt could not be read; 0, the default, refuses such a scan and writes nothing
ACCEPT_UNREAD_KNOB = "R2P_SEED_REGISTRY_ACCEPT_UNREAD"
# the plan-time copies of the registry and its sidecar kept beside plan.json, which load_plan holds to the block, as gate_spec.json is held to the gate block
COPY_FILE = "seed_exclusion.csv"
SIDECAR_SUFFIX = ".sidecar.json"
COPY_SIDECAR_FILE = Path(COPY_FILE).stem + SIDECAR_SUFFIX
BLOCK_SCHEMA = "r2p-seed-exclusion-v2"
REGISTRY_SCHEMA = "r2p-seed-registry-v2"
SEED_COLUMN = "seed"
REGISTRY_COLUMNS = (SEED_COLUMN, "attempt_id", "pair_id", "stream", "episode", "evidence", "evidence_path", "plan_path")
# the stream label of the per-episode seeds the base resets with, launcher_seed + e - 1, beside the four substreams of streams.STREAMS
EPISODE_STREAM = "episode"
# the stream label of the episode seeds of a launcher seed an evidence file records when it differs from its plan's, or when the file names a pair no plan read holds
EVIDENCE_EPISODE_STREAM = "evidence_episode"
# the episode count of an evidence file outside any attempt that names no plan's pair and records no --episodes: its launcher seed alone
UNPLANNED_EPISODES = 1
# the files that make a planned pair flown: an arm receipt, or failing that the argv a launch wrote, live, under retired_arms or outside any attempt folder
EVIDENCE_RECEIPT = "arm_receipt"
EVIDENCE_LAUNCH = "launcher_argv"
PLAN_FILE = "plan.json"
_BLOCK_KEYS = ("schema", "knob_value", "source", "file", "sha256", "rows", "distinct_seeds", "plan_seeds", "sidecar_file", "sidecar_sha256", "scan")
# the sidecar lists whose entries a scan could not read; any entry refuses the scan unless ACCEPT_UNREAD_KNOB is set
UNREAD_LISTS = ("plans_skipped", "walk_errors", "symlinks_not_followed", "evidence_unreadable")
# the sidecar lists a plan's scan record counts beside the unread ones
NOTED_LISTS = ("orphans", "orphans_unmatched", "seed_mismatches", "seed_unrecorded")
_SCAN_COUNTS = ("plans_found", "plans_read", "attempts_flown", "unread")
_RULE = (
    f"a planned pair is flown when any of its arms holds {EVIDENCE_RECEIPT} (arm_receipt.json) or, failing that, {EVIDENCE_LAUNCH} (launcher.argv.json), live under the arm root re-rooted to the attempt folder read, under retired_arms/, or outside any attempt folder naming the pair and an arm root under the plan's attempt root;"
    f" each flown pair lists its plan.json seed of every substream and the seed launcher_seed + e - 1 of every episode e, and, for every launcher seed an evidence file records (its seed field and the --seed of its argv) that differs from the plan's, that seed + e - 1 for the --episodes of its argv or else the plan's episodes as {EVIDENCE_EPISODE_STREAM};"
    f" an evidence file outside any attempt folder that names no pair of a plan read lists its own launcher and episode seeds the same way;"
    f" folders the walk could not read, symlinked folders, skipped plans and evidence files without a readable seed refuse the scan unless {ACCEPT_UNREAD_KNOB}=1"
)


def plan_seed_origins(plan_pairs: list[dict], episodes: int, seed_max: int) -> dict[int, list[str]]:
    """We map every seed a plan derives, each substream seed of every pair and every episode seed its launcher seed gives, to the places that derive it."""
    origins: dict[int, list[str]] = {}
    for pair in plan_pairs:
        for stream, seed in pair["seeds"].items():
            origins.setdefault(int(seed), []).append(f"pair {pair['pair_id']} stream {stream}")
        for episode, seed in enumerate(streams.episode_seeds(int(pair["launcher_seed"]), int(episodes), int(seed_max)), start=base.FIRST_EPISODE_ID):
            origins.setdefault(seed, []).append(f"pair {pair['pair_id']} {EPISODE_STREAM} {episode}")
    return origins


def sidecar_path(csv_path: Path) -> Path:
    """We name the sidecar JSON written beside a registry CSV."""
    return Path(csv_path).with_name(Path(csv_path).stem + SIDECAR_SUFFIX)


def _scan_record(sidecar, label: str) -> dict:
    """We reduce a registry sidecar to the scan record a plan's exclusion block keeps: schema, roots, time, harness commit, read counts and the count of every unread and noted list, refusing a sidecar that lacks one."""
    missing = [key for key in ("schema", "roots", "written_utc", "harness", "accept_unread", *_SCAN_COUNTS, *UNREAD_LISTS, *NOTED_LISTS) if not isinstance(sidecar, dict) or key not in sidecar]
    if missing:
        raise ValueError(f"{label}: the registry sidecar lacks {missing}; write the registry with cli seed-registry of this harness")
    lists = {key: sidecar[key] for key in (*UNREAD_LISTS, *NOTED_LISTS)}
    bad = [key for key, value in lists.items() if not isinstance(value, list)]
    if bad:
        raise ValueError(f"{label}: the registry sidecar's {bad} are not lists")
    harness = sidecar["harness"] if isinstance(sidecar["harness"], dict) else {}
    record = {"registry_schema": sidecar["schema"], "roots": sidecar["roots"], "written_utc": sidecar["written_utc"], "harness_commit": harness.get("commit"), "harness_dirty": harness.get("dirty"), "accept_unread": sidecar["accept_unread"]}
    record.update({key: sidecar[key] for key in _SCAN_COUNTS})
    record.update({key: len(value) for key, value in lists.items()})
    return record


def read_exclusion(path: Path) -> dict:
    """We read a seed registry CSV and the sidecar cli seed-registry wrote beside it, refusing a header other than the registry columns, a seed cell that is not a non-negative integer, no row, or a sidecar that is absent, of another schema, or describes other bytes, rows or seeds."""
    source = Path(path)
    if not source.is_file():
        raise ValueError(f"{KNOB}={source.as_posix()!r} names no file; write one with cli seed-registry or leave the knob empty (documented default) to plan without the check")
    data = source.read_bytes()
    digest = hashlib.sha256(data).hexdigest()
    seeds: dict[int, dict] = {}
    rows = 0
    try:
        reader = csv.DictReader(io.StringIO(data.decode("utf-8"), newline=""))
        header = tuple(reader.fieldnames or ())
        if header != REGISTRY_COLUMNS:
            raise ValueError(f"{KNOB}={source.as_posix()!r} carries columns {list(header)}, expected the registry columns {list(REGISTRY_COLUMNS)} cli seed-registry writes")
        for number, row in enumerate(reader, start=2):
            cell = str(row.get(SEED_COLUMN) or "").strip()
            if not cell.isdigit():
                raise ValueError(f"{KNOB}={source.as_posix()!r} line {number}: seed {cell!r} is not a non-negative integer")
            rows += 1
            seeds.setdefault(int(cell), {key: row.get(key) for key in ("attempt_id", "pair_id", "stream", "episode")})
    except UnicodeDecodeError as exc:
        raise ValueError(f"{KNOB}={source.as_posix()!r} is not UTF-8 text: {exc}") from exc
    if rows == 0:
        raise ValueError(f"{KNOB}={source.as_posix()!r} holds no seed row; an empty registry would refuse nothing, so name a registry cli seed-registry wrote or leave the knob empty")
    side = sidecar_path(source)
    if not side.is_file():
        raise ValueError(f"{KNOB}={source.as_posix()!r} has no sidecar {side.name} beside it; a registry is accepted only with the sidecar cli seed-registry wrote, which names the folders it scanned and what it could not read")
    side_bytes = side.read_bytes()
    try:
        sidecar = json.loads(side_bytes.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ValueError(f"the registry sidecar {side} is not UTF-8 JSON: {exc}") from exc
    recorded_schema = sidecar.get("schema") if isinstance(sidecar, dict) else None
    if recorded_schema != REGISTRY_SCHEMA:
        raise ValueError(f"the registry sidecar {side} records schema {recorded_schema!r}, expected {REGISTRY_SCHEMA!r}; write the registry again with cli seed-registry of this harness")
    expected = {"csv_sha256": digest, "columns": list(REGISTRY_COLUMNS), "rows": rows, "distinct_seeds": len(seeds)}
    differing = {key: (sidecar.get(key), value) for key, value in expected.items() if sidecar.get(key) != value}
    if differing:
        raise ValueError(f"the registry sidecar {side} does not describe {source.name}: {', '.join(f'{key} recorded {recorded!r} detected {detected!r}' for key, (recorded, detected) in differing.items())}; never edit a registry, write it again with cli seed-registry")
    scan = _scan_record(sidecar, f"{KNOB}={source.as_posix()!r}")
    found = {"path": source, "sha256": digest, "rows": rows, "seeds": seeds, "sidecar_path": side, "sidecar_sha256": hashlib.sha256(side_bytes).hexdigest(), "scan": scan}
    print(f"seed exclusion read path={source} rows={rows} distinct_seeds={len(seeds)} sha256={digest[:16]} sidecar={side.name} sidecar_sha256={found['sidecar_sha256'][:16]} roots={scan['roots']} written_utc={scan['written_utc']} harness_commit={scan['harness_commit']} plans_read={scan['plans_read']} unread={scan['unread']} accept_unread={scan['accept_unread']}", flush=True)
    return found


def _refuse_shared(origins: dict[int, list[str]], found: dict, label: str) -> None:
    """We refuse when any seed the plan derives appears in the registry, naming each such seed with where the plan derives it and where the registry lists it."""
    shared = sorted(set(origins) & set(found["seeds"]))
    if shared:
        named = "; ".join(f"seed {seed} at {', '.join(origins[seed])}, flown as {found['seeds'][seed]}" for seed in shared)
        raise ValueError(f"{label}: {len(shared)} seeds this plan derives appear in the seed registry {found['path']} (sha256 {found['sha256']}), so their flights would not be unseen: {named}; every seed follows from the scenario digest, the pair index and [R2P_SEED_MIN, R2P_SEED_MAX], so change the range or a scenario setting and record why, never edit the registry")


def exclusion_block(plan_pairs: list[dict], episodes: int, seed_max: int) -> dict | None:
    """We read R2P_SEED_EXCLUDE_FILE and refuse a plan any of whose seeds the registry lists, returning the block plan.json records, or None when the knob is empty."""
    value = knob_str(KNOB, "")
    if not value:
        print(f"seed exclusion off {KNOB}='' (documented default): no registry is checked", flush=True)
        return None
    source = Path(os.path.abspath(os.path.expanduser(value)))
    found = read_exclusion(source)
    origins = plan_seed_origins(plan_pairs, episodes, seed_max)
    _refuse_shared(origins, found, "build_plan")
    block = {"schema": BLOCK_SCHEMA, "knob_value": value, "source": source.as_posix(), "file": COPY_FILE, "sha256": found["sha256"], "rows": found["rows"], "distinct_seeds": len(found["seeds"]), "plan_seeds": len(origins), "sidecar_file": COPY_SIDECAR_FILE, "sidecar_sha256": found["sidecar_sha256"], "scan": found["scan"]}
    print(f"seed exclusion pass source={source} rows={found['rows']} distinct_seeds={len(found['seeds'])} plan_seeds={len(origins)} shared=0 scan_unread={found['scan']['unread']} scan_accept_unread={found['scan']['accept_unread']}", flush=True)
    return block


def stage_copy(block: dict) -> dict:
    """We read the registry and its sidecar the block names and hold their text, refusing either whose bytes no longer hash to the block or that is not UTF-8, so cli plan refuses before it creates the attempt root."""
    source = Path(block["source"])
    staged = {}
    for key, path, digest in (("csv", source, block["sha256"]), ("sidecar", sidecar_path(source), block["sidecar_sha256"])):
        data = path.read_bytes()
        found = hashlib.sha256(data).hexdigest()
        if found != digest:
            raise ValueError(f"the seed registry {'sidecar ' if key == 'sidecar' else ''}{path} hashes to {found} now, detected against the {digest} the plan was checked on; plan again")
        try:
            staged[key] = data.decode("utf-8")
        except UnicodeDecodeError as exc:
            raise ValueError(f"the seed registry {path} is not UTF-8 text: {exc}") from exc
    print(f"seed exclusion staged source={source} csv_sha256={block['sha256'][:16]} sidecar_sha256={block['sidecar_sha256'][:16]}", flush=True)
    return staged


def write_copy(block: dict, plan_dir: Path, staged: dict | None = None) -> Path:
    """We write the registry and its sidecar beside plan.json from the text stage_copy held, staging it now when not given, and refuse a copy whose bytes differ from the block."""
    held = stage_copy(block) if staged is None else staged
    target = export.atomic_write_text(Path(plan_dir) / block["file"], held["csv"])
    side = export.atomic_write_text(Path(plan_dir) / block["sidecar_file"], held["sidecar"])
    for path, digest in ((target, block["sha256"]), (side, block["sidecar_sha256"])):
        copied = export.sha256_file(path)
        if copied != digest:
            raise ValueError(f"the copy {path} hashes to {copied}, detected against the source's {digest}")
    print(f"seed exclusion copy source={block['source']} target={target} sidecar={side} sha256={block['sha256'][:16]} sidecar_sha256={block['sidecar_sha256'][:16]}", flush=True)
    return target


def check_block(block, plan_pairs: list[dict], episodes: int, seed_max: int, plan_dir: Path, label: str) -> None:
    """We refuse an exclusion block of another schema or shape, copies beside the plan that are absent or no longer hold the recorded bytes, rows and scan record, and a plan seed the copy lists."""
    if not isinstance(block, dict) or block.get("schema") != BLOCK_SCHEMA or sorted(block) != sorted(_BLOCK_KEYS):
        raise ValueError(f"{label}: seed exclusion block {block!r} is not a {BLOCK_SCHEMA} block with keys {list(_BLOCK_KEYS)}")
    if block["file"] != COPY_FILE or block["sidecar_file"] != COPY_SIDECAR_FILE:
        raise ValueError(f"{label}: seed exclusion block names copies {block['file']!r} and {block['sidecar_file']!r}, expected {COPY_FILE!r} and {COPY_SIDECAR_FILE!r}")
    path = Path(plan_dir) / COPY_FILE
    if not path.is_file():
        raise ValueError(f"{label}: a plan checked against a seed registry keeps {COPY_FILE} beside plan.json, and {path} is absent")
    found = read_exclusion(path)
    recorded = (block["sha256"], block["rows"], block["distinct_seeds"], block["sidecar_sha256"], block["scan"])
    detected = (found["sha256"], found["rows"], len(found["seeds"]), found["sidecar_sha256"], found["scan"])
    if detected != recorded:
        raise ValueError(f"{label}: {path} and {found['sidecar_path'].name} hold sha256 {found['sha256']} rows {found['rows']} distinct seeds {len(found['seeds'])} sidecar sha256 {found['sidecar_sha256']} scan {found['scan']}, detected against the recorded sha256 {block['sha256']} rows {block['rows']} distinct seeds {block['distinct_seeds']} sidecar sha256 {block['sidecar_sha256']} scan {block['scan']}; the copy was edited after the plan was built")
    origins = plan_seed_origins(plan_pairs, episodes, seed_max)
    if len(origins) != block["plan_seeds"]:
        raise ValueError(f"{label}: the plan derives {len(origins)} distinct seeds, detected against the {block['plan_seeds']} the exclusion block records")
    _refuse_shared(origins, found, label)


def _local_arm_root(attempt_dir: Path, recorded_root, arm: dict, pair_id: str) -> Path:
    """We re-root an arm root the plan recorded under the attempt folder actually read, so a copied attempt never reads the original's files."""
    from r2p_harness import pairs
    try:
        return attempt_dir / Path(arm["arm_root"]).relative_to(str(recorded_root))
    except (TypeError, ValueError):
        return Path(pairs.arm_root_for(attempt_dir, pair_id, arm["arm"]))


def _flag_value(argv: list, flag: str):
    """We return the token after the first FLAG of ARGV, or None when the flag is absent or last."""
    items = [str(item) for item in argv]
    return items[items.index(flag) + 1] if flag in items and items.index(flag) + 1 < len(items) else None


def _as_count(value):
    """We return VALUE as a non-negative int when it is one or its decimal text, else None."""
    if isinstance(value, bool):
        return None
    if isinstance(value, int):
        return value if value >= 0 else None
    text = str(value).strip() if isinstance(value, str) else ""
    return int(text) if text.isdigit() else None


def _launch_flag(source: str) -> str:
    """We name the launcher flag base.LAUNCH_FLAGS lists first for SOURCE."""
    return next(flag for key, flag in base.LAUNCH_FLAGS if key == source)


def _read_evidence(kind: str, path: Path) -> dict:
    """We read one evidence file: its pair id, its recorded arm root, the launcher seeds it records (its seed field and the --seed of its argv) and the --episodes of its argv, refusing a file that is not a JSON object."""
    doc = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(doc, dict):
        raise ValueError(f"{path} is not a JSON object")
    seeds: list[int] = []
    values = [doc.get("seed")]
    episodes = None
    argv = doc.get("argv")
    if isinstance(argv, list):
        values.append(_flag_value(argv, _launch_flag("harness.seed")))
        count = _as_count(_flag_value(argv, _launch_flag("episodes")))
        episodes = count if count else None
    for value in values:
        seed = None if value is None else _as_count(value)
        if seed is not None and seed not in seeds:
            seeds.append(seed)
    paths = doc.get("paths") if isinstance(doc.get("paths"), dict) else {}
    return {"kind": kind, "path": Path(path), "pair_id": doc.get("pair_id"), "arm_root": paths.get("arm_root"), "seeds": seeds, "episodes": episodes, "arranged_from": doc.get("arranged_from")}


def _pair_evidence(attempt_dir: Path, recorded_root, pair: dict, orphans: list[dict]) -> list[dict]:
    """We list every evidence file of PAIR: each arm's receipt and launcher argv, live then under retired_arms, then the files outside any attempt folder matched to it."""
    from r2p_harness import arms, cli
    retired = attempt_dir / cli.RETIRED_ARMS_DIR
    found: list[dict] = []
    for kind, name in ((EVIDENCE_RECEIPT, arms.RECEIPT_NAME), (EVIDENCE_LAUNCH, arms.ARGV_NAME)):
        for arm in pair["arms"]:
            local = _local_arm_root(attempt_dir, recorded_root, arm, pair["pair_id"])
            candidates = [local / name, *(sorted(retired.glob(f"*/{arm['run_id']}/{name}")) if retired.is_dir() else [])]
            found.extend(_read_evidence(kind, path) for path in candidates if path.is_file())
    return found + orphans


def walk_roots(roots: list[Path]) -> dict:
    """We walk ROOTS once without following symlinks, listing every plan.json in sorted order (descending into no attempt folder once its plan is found), every arm receipt or launcher argv outside any attempt folder, every symlinked folder outside one and every folder the walk could not read."""
    from r2p_harness import arms
    names = {arms.RECEIPT_NAME: EVIDENCE_RECEIPT, arms.ARGV_NAME: EVIDENCE_LAUNCH}
    plans: list[Path] = []
    orphans: list[tuple[str, Path]] = []
    links: list[dict] = []
    errors: list[dict] = []

    def record(exc: OSError) -> None:
        errors.append({"path": str(exc.filename), "error": f"{type(exc).__name__}: {exc.strerror or exc}"})
        print(f"seed-registry walk unreadable path={exc.filename} error={type(exc).__name__}: {exc.strerror or exc}", flush=True)

    for root in roots:
        if not root.is_dir():
            raise ValueError(f"seed-registry scan root {root} is not a directory")
        for dirpath, dirnames, filenames in os.walk(root, onerror=record):
            dirnames.sort()
            if PLAN_FILE in filenames:
                plans.append(Path(dirpath) / PLAN_FILE)
                dirnames[:] = []
                continue
            for name in dirnames:
                if os.path.islink(os.path.join(dirpath, name)):
                    links.append({"path": os.path.join(dirpath, name), "target": os.readlink(os.path.join(dirpath, name))})
                    print(f"seed-registry walk symlinked folder not followed path={links[-1]['path']} target={links[-1]['target']}", flush=True)
            orphans.extend((names[name], Path(dirpath) / name) for name in sorted(filenames) if name in names)
    return {"plans": sorted(set(plans)), "orphans": sorted(set(orphans)), "symlinks": links, "errors": errors}


def find_plans(roots: list[Path]) -> list[Path]:
    """We list every plan.json under ROOTS in sorted order, descending into no attempt folder once its plan is found, and following no symlink."""
    return walk_roots(roots)["plans"]


def _within(path, root) -> bool:
    """We tell whether PATH lies at or under ROOT, both read as text paths."""
    try:
        Path(str(path)).relative_to(str(root))
        return True
    except ValueError:
        return False


def _seed_rows(seed: int, episodes: int, common: dict, kind: str, path: Path) -> list[dict]:
    """We list the evidence_episode rows of a launcher seed an evidence file records, one per episode seed seed + e - 1."""
    return [{SEED_COLUMN: base.episode_seed(seed, episode), "stream": EVIDENCE_EPISODE_STREAM, "episode": episode, **common, "evidence": kind, "evidence_path": path.as_posix()} for episode in range(base.FIRST_EPISODE_ID, base.FIRST_EPISODE_ID + episodes)]


def _plan_rows(plan_path: Path, plan: dict, orphans_by_pair: dict, notes: dict) -> tuple[list[dict], dict]:
    """We list the registry rows of one plan's flown pairs and count its planned, receipted, launch-only and outside-only pairs, refusing a pair whose seeds are not non-negative integers and noting every evidence seed that differs from the plan's or is unrecorded."""
    attempt_dir = plan_path.parent
    episodes = (plan.get("settings") or {}).get("episodes")
    if isinstance(episodes, bool) or not isinstance(episodes, int) or episodes < 1:
        raise ValueError(f"settings.episodes {episodes!r} is not a positive int")
    attempt_id = plan.get("attempt_id") or attempt_dir.name
    counts = {"pairs": len(plan["pairs"]), EVIDENCE_RECEIPT: 0, EVIDENCE_LAUNCH: 0, "outside_only": 0}
    rows = []
    mismatches, unrecorded = [], []
    for pair in plan["pairs"]:
        evidence = _pair_evidence(attempt_dir, plan.get("attempt_root"), pair, orphans_by_pair.get((plan_path, pair.get("pair_id")), []))
        if not evidence:
            continue
        seeds = pair.get("seeds")
        launcher = pair.get("launcher_seed")
        if not isinstance(seeds, dict) or not seeds or any(isinstance(v, bool) or not isinstance(v, int) or v < 0 for v in [*seeds.values(), launcher]):
            raise ValueError(f"pair {pair.get('pair_id')!r} records seeds {seeds!r} and launcher_seed {launcher!r}, expected non-negative ints")
        kind = EVIDENCE_RECEIPT if any(item["kind"] == EVIDENCE_RECEIPT for item in evidence) else EVIDENCE_LAUNCH
        first = next(item for item in evidence if item["kind"] == kind)
        counts[kind] += 1
        if all(item.get("outside") for item in evidence):
            counts["outside_only"] += 1
        common = {"attempt_id": attempt_id, "pair_id": pair["pair_id"], "plan_path": plan_path.as_posix()}
        ordered = [stream for stream in streams.STREAMS if stream in seeds] + sorted(stream for stream in seeds if stream not in streams.STREAMS)
        rows.extend({SEED_COLUMN: seeds[stream], "stream": stream, "episode": "", **common, "evidence": kind, "evidence_path": first["path"].as_posix()} for stream in ordered)
        rows.extend({SEED_COLUMN: base.episode_seed(launcher, episode), "stream": EPISODE_STREAM, "episode": episode, **common, "evidence": kind, "evidence_path": first["path"].as_posix()} for episode in range(base.FIRST_EPISODE_ID, base.FIRST_EPISODE_ID + episodes))
        listed: set[int] = set()
        for item in evidence:
            if not item["seeds"]:
                unrecorded.append({"evidence_path": item["path"].as_posix(), "plan_path": plan_path.as_posix(), "pair_id": pair["pair_id"], "plan_launcher_seed": launcher, "arranged_from": item["arranged_from"]})
            for seed in item["seeds"]:
                if seed == launcher:
                    continue
                mismatches.append({"evidence_path": item["path"].as_posix(), "plan_path": plan_path.as_posix(), "pair_id": pair["pair_id"], "plan_launcher_seed": launcher, "evidence_seed": seed, "episodes": item["episodes"] or episodes})
                print(f"seed-registry seed mismatch pair={pair['pair_id']} plan_launcher_seed={launcher} evidence_seed={seed} evidence={item['path']}", flush=True)
                if seed not in listed:
                    listed.add(seed)
                    rows.extend(_seed_rows(seed, item["episodes"] or episodes, common, item["kind"], item["path"]))
    notes["seed_mismatches"].extend(mismatches)
    notes["seed_unrecorded"].extend(unrecorded)
    return rows, counts


def _match_orphans(orphans: list[tuple[str, Path]], loaded: list[tuple[Path, dict]], notes: dict) -> tuple[dict, list[dict]]:
    """We read every evidence file found outside an attempt folder and attach it to each plan read that holds its pair under the arm root it records, returning the attached files by plan and pair and the unmatched ones."""
    attached: dict[tuple[Path, str], list[dict]] = {}
    unmatched: list[dict] = []
    for kind, path in orphans:
        try:
            item = _read_evidence(kind, path)
        except (OSError, ValueError) as exc:
            notes["evidence_unreadable"].append({"evidence_path": path.as_posix(), "reason": f"{type(exc).__name__}: {exc}"})
            print(f"seed-registry evidence unreadable path={path} reason={type(exc).__name__}: {exc}", flush=True)
            continue
        item["outside"] = True
        owners = [plan_path for plan_path, plan in loaded
                  if item["pair_id"] in {pair.get("pair_id") for pair in plan["pairs"]} and item["arm_root"] is not None
                  and (_within(item["arm_root"], plan.get("attempt_root")) or _within(item["arm_root"], plan_path.parent))]
        for owner in owners:
            attached.setdefault((owner, item["pair_id"]), []).append(item)
        entry = {"evidence_path": path.as_posix(), "evidence": kind, "pair_id": item["pair_id"], "arm_root": item["arm_root"], "seeds": item["seeds"], "plans": [owner.as_posix() for owner in owners]}
        notes["orphans"].append(entry)
        print(f"seed-registry evidence outside any attempt path={path} pair={item['pair_id']} seeds={item['seeds']} matched_plans={len(owners)}", flush=True)
        if not owners:
            notes["orphans_unmatched"].append(entry)
            if not item["seeds"]:
                notes["evidence_unreadable"].append({"evidence_path": path.as_posix(), "reason": "outside any attempt folder, naming no pair of a plan read and recording no launcher seed"})
            else:
                unmatched.append(item)
    return attached, unmatched


def scan(roots: list[Path]) -> tuple[list[dict], dict]:
    """We read every plan under ROOTS and list one row per seed of each pair any of whose arms left a receipt or a launcher argv, inside its attempt or outside any, with a summary of what was read, noted and left unread."""
    walked = walk_roots(roots)
    plans = walked["plans"]
    print(f"seed-registry scan roots={[root.as_posix() for root in roots]} plans_found={len(plans)} evidence_outside_attempts={len(walked['orphans'])} symlinked_folders={len(walked['symlinks'])} walk_errors={len(walked['errors'])}", flush=True)
    notes: dict[str, list] = {"plans_skipped": [], "walk_errors": list(walked["errors"]), "symlinks_not_followed": list(walked["symlinks"]), "evidence_unreadable": [], "orphans": [], "orphans_unmatched": [], "seed_mismatches": [], "seed_unrecorded": []}
    loaded: list[tuple[Path, dict]] = []
    for plan_path in plans:
        try:
            plan = json.loads(plan_path.read_text(encoding="utf-8"))
            if not isinstance(plan, dict) or not isinstance(plan.get("pairs"), list) or not all(isinstance(pair, dict) for pair in plan["pairs"]):
                raise ValueError("not a harness plan with a pairs list")
        except (OSError, ValueError) as exc:
            notes["plans_skipped"].append({"plan_path": plan_path.as_posix(), "reason": f"{type(exc).__name__}: {exc}"})
            print(f"seed-registry plan skipped path={plan_path} reason={type(exc).__name__}: {exc}", flush=True)
            continue
        loaded.append((plan_path, plan))
    attached, unmatched = _match_orphans(walked["orphans"], loaded, notes)
    rows: list[dict] = []
    totals = {"pairs_planned": 0, "pairs_flown_receipt": 0, "pairs_flown_launch_only": 0, "pairs_flown_outside_only": 0}
    attempts = []
    for index, (plan_path, plan) in enumerate(loaded, start=1):
        try:
            plan_rows, counts = _plan_rows(plan_path, plan, attached, notes)
        except (OSError, ValueError, KeyError, TypeError) as exc:
            notes["plans_skipped"].append({"plan_path": plan_path.as_posix(), "reason": f"{type(exc).__name__}: {exc}"})
            print(f"seed-registry plan {index}/{len(loaded)} skipped path={plan_path} reason={type(exc).__name__}: {exc}", flush=True)
            continue
        rows.extend(plan_rows)
        totals["pairs_planned"] += counts["pairs"]
        totals["pairs_flown_receipt"] += counts[EVIDENCE_RECEIPT]
        totals["pairs_flown_launch_only"] += counts[EVIDENCE_LAUNCH]
        totals["pairs_flown_outside_only"] += counts["outside_only"]
        if plan_rows:
            attempts.append(plan_path.parent.as_posix())
        print(f"seed-registry plan {index}/{len(loaded)} path={plan_path} pairs={counts['pairs']} flown_receipt={counts[EVIDENCE_RECEIPT]} flown_launch_only={counts[EVIDENCE_LAUNCH]} flown_outside_only={counts['outside_only']} rows={len(plan_rows)}", flush=True)
    for item in unmatched:
        common = {"attempt_id": "", "pair_id": item["pair_id"] or "", "plan_path": ""}
        for seed in item["seeds"]:
            rows.extend(_seed_rows(seed, item["episodes"] or UNPLANNED_EPISODES, common, item["kind"], item["path"]))
    unread = sum(len(notes[key]) for key in UNREAD_LISTS)
    summary = {
        "schema": REGISTRY_SCHEMA,
        "written_utc": datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "roots": [root.as_posix() for root in roots],
        "rule": _RULE,
        "plans_found": len(plans),
        "plans_read": len(plans) - len(notes["plans_skipped"]),
        **notes,
        "unread": unread,
        "accept_unread": knob_bool(ACCEPT_UNREAD_KNOB, False),
        "attempts_flown": len(attempts),
        **totals,
        "rows": len(rows),
        "distinct_seeds": len({row[SEED_COLUMN] for row in rows}),
        "distinct_episode_seeds": len({row[SEED_COLUMN] for row in rows if row["stream"] in (EPISODE_STREAM, EVIDENCE_EPISODE_STREAM)}),
    }
    print(f"seed-registry scan done plans_read={summary['plans_read']} skipped={len(notes['plans_skipped'])} walk_errors={len(notes['walk_errors'])} symlinked_folders={len(notes['symlinks_not_followed'])} evidence_unreadable={len(notes['evidence_unreadable'])} unread={unread} evidence_outside_attempts={len(notes['orphans'])} unmatched={len(notes['orphans_unmatched'])} seed_mismatches={len(notes['seed_mismatches'])} seed_unrecorded={len(notes['seed_unrecorded'])} attempts_flown={summary['attempts_flown']} pairs_planned={totals['pairs_planned']} pairs_flown_receipt={totals['pairs_flown_receipt']} pairs_flown_launch_only={totals['pairs_flown_launch_only']} pairs_flown_outside_only={totals['pairs_flown_outside_only']} rows={len(rows)} distinct_seeds={summary['distinct_seeds']} distinct_episode_seeds={summary['distinct_episode_seeds']}", flush=True)
    return rows, summary


def refuse_unread(summary: dict) -> None:
    """We refuse a scan that could not read a plan, a folder, a symlinked folder or an evidence file outside any attempt, unless R2P_SEED_REGISTRY_ACCEPT_UNREAD=1, so a registry with a hole is never written by default."""
    if not summary["unread"]:
        return
    named = "; ".join(f"{key} {len(summary[key])}: {[entry.get('plan_path') or entry.get('evidence_path') or entry.get('path') for entry in summary[key]][:5]}" for key in UNREAD_LISTS if summary[key])
    if not summary["accept_unread"]:
        raise ValueError(f"the scan could not read {summary['unread']} items, so a registry written from it could miss flown seeds: {named}; make them readable, or set {ACCEPT_UNREAD_KNOB}=1 (documented default 0) to write the registry with every such item named in its sidecar")
    print(f"seed-registry accepts unread={summary['unread']} because {ACCEPT_UNREAD_KNOB}=1: {named}", flush=True)


def write_registry(rows: list[dict], summary: dict, out: Path, harness: dict) -> tuple[Path, Path]:
    """We write the registry CSV and its sidecar with the scan roots, the UTC time, the counts, every unread and noted item, the code identity and the CSV's sha256."""
    target = export.write_csv(out, rows, REGISTRY_COLUMNS)
    sidecar = {**summary, "csv": target.name, "csv_sha256": export.sha256_file(target), "columns": list(REGISTRY_COLUMNS), "harness": harness}
    written = export.atomic_write_json(sidecar_path(target), sidecar)
    print(f"seed-registry written csv={target} rows={len(rows)} sha256={sidecar['csv_sha256']} sidecar={written}", flush=True)
    return target, written
