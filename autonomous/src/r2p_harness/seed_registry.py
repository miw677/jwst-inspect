"""We list the seeds earlier attempts already flew, and refuse a plan that would fly one of them again, so a held-out seed set stays unseen (D-jwei-083)."""

from __future__ import annotations

import csv
import datetime
import json
import os
from pathlib import Path

from r2p_harness import base, export, streams
from r2p_harness.knobs import knob_str

# the knob naming a registry CSV whose seed column a plan must not meet; empty, the default, plans without the check
KNOB = "R2P_SEED_EXCLUDE_FILE"
# the plan-time copy of the registry kept beside plan.json, which load_plan holds to the block, as gate_spec.json is held to the gate block
COPY_FILE = "seed_exclusion.csv"
BLOCK_SCHEMA = "r2p-seed-exclusion-v1"
REGISTRY_SCHEMA = "r2p-seed-registry-v1"
SEED_COLUMN = "seed"
REGISTRY_COLUMNS = (SEED_COLUMN, "attempt_id", "pair_id", "stream", "episode", "evidence", "evidence_path", "plan_path")
# the stream label of the per-episode seeds the base resets with, launcher_seed + e - 1, beside the four substreams of streams.STREAMS
EPISODE_STREAM = "episode"
# the files that make a planned pair flown: an arm receipt, or failing that the argv a launch wrote, live or under retired_arms
EVIDENCE_RECEIPT = "arm_receipt"
EVIDENCE_LAUNCH = "launcher_argv"
SIDECAR_SUFFIX = ".sidecar.json"
PLAN_FILE = "plan.json"
_BLOCK_KEYS = ("schema", "knob_value", "source", "file", "sha256", "rows", "distinct_seeds", "plan_seeds")


def plan_seed_origins(plan_pairs: list[dict], episodes: int, seed_max: int) -> dict[int, list[str]]:
    """We map every seed a plan derives, each substream seed of every pair and every episode seed its launcher seed gives, to the places that derive it."""
    origins: dict[int, list[str]] = {}
    for pair in plan_pairs:
        for stream, seed in pair["seeds"].items():
            origins.setdefault(int(seed), []).append(f"pair {pair['pair_id']} stream {stream}")
        for episode, seed in enumerate(streams.episode_seeds(int(pair["launcher_seed"]), int(episodes), int(seed_max)), start=base.FIRST_EPISODE_ID):
            origins.setdefault(seed, []).append(f"pair {pair['pair_id']} {EPISODE_STREAM} {episode}")
    return origins


def read_exclusion(path: Path) -> dict:
    """We read a seed registry CSV, refusing one without a seed column, with a seed cell that is not a non-negative integer, or with no row, and return its sha256, row count and first row per seed."""
    source = Path(path)
    if not source.is_file():
        raise ValueError(f"{KNOB}={source.as_posix()!r} names no file; write one with cli seed-registry or leave the knob empty (documented default) to plan without the check")
    seeds: dict[int, dict] = {}
    rows = 0
    with open(source, encoding="utf-8", newline="") as stream:
        reader = csv.DictReader(stream)
        if SEED_COLUMN not in (reader.fieldnames or []):
            raise ValueError(f"{KNOB}={source.as_posix()!r} carries columns {reader.fieldnames}, expected a {SEED_COLUMN!r} column")
        for number, row in enumerate(reader, start=2):
            cell = str(row.get(SEED_COLUMN) or "").strip()
            if not cell.isdigit():
                raise ValueError(f"{KNOB}={source.as_posix()!r} line {number}: seed {cell!r} is not a non-negative integer")
            rows += 1
            seeds.setdefault(int(cell), {key: row.get(key) for key in ("attempt_id", "pair_id", "stream", "episode") if key in row})
    if rows == 0:
        raise ValueError(f"{KNOB}={source.as_posix()!r} holds no seed row; an empty registry would refuse nothing, so name a registry cli seed-registry wrote or leave the knob empty")
    found = {"path": source, "sha256": export.sha256_file(source), "rows": rows, "seeds": seeds}
    print(f"seed exclusion read path={source} rows={rows} distinct_seeds={len(seeds)} sha256={found['sha256'][:16]}", flush=True)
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
    block = {"schema": BLOCK_SCHEMA, "knob_value": value, "source": source.as_posix(), "file": COPY_FILE, "sha256": found["sha256"], "rows": found["rows"], "distinct_seeds": len(found["seeds"]), "plan_seeds": len(origins)}
    print(f"seed exclusion pass source={source} rows={found['rows']} distinct_seeds={len(found['seeds'])} plan_seeds={len(origins)} shared=0", flush=True)
    return block


def write_copy(block: dict, plan_dir: Path) -> Path:
    """We copy the registry the block names beside plan.json, refusing a source whose bytes changed since the plan read it."""
    source = Path(block["source"])
    data = source.read_bytes()
    found = export.sha256_file(source)
    if found != block["sha256"]:
        raise ValueError(f"the seed registry {source} hashes to {found} now, detected against the {block['sha256']} the plan was checked on; plan again")
    target = export.atomic_write_text(Path(plan_dir) / block["file"], data.decode("utf-8"))
    copied = export.sha256_file(target)
    if copied != block["sha256"]:
        raise ValueError(f"the copy {target} hashes to {copied}, detected against the source's {block['sha256']}")
    print(f"seed exclusion copy source={source} target={target} sha256={copied[:16]}", flush=True)
    return target


def check_block(block, plan_pairs: list[dict], episodes: int, seed_max: int, plan_dir: Path, label: str) -> None:
    """We refuse an exclusion block of another schema or shape, a copy beside the plan that is absent or no longer holds the recorded bytes and rows, and a plan seed the copy lists."""
    if not isinstance(block, dict) or block.get("schema") != BLOCK_SCHEMA or sorted(block) != sorted(_BLOCK_KEYS):
        raise ValueError(f"{label}: seed exclusion block {block!r} is not a {BLOCK_SCHEMA} block with keys {list(_BLOCK_KEYS)}")
    if block["file"] != COPY_FILE:
        raise ValueError(f"{label}: seed exclusion block names copy {block['file']!r}, expected {COPY_FILE!r}")
    path = Path(plan_dir) / COPY_FILE
    if not path.is_file():
        raise ValueError(f"{label}: a plan checked against a seed registry keeps {COPY_FILE} beside plan.json, and {path} is absent")
    found = read_exclusion(path)
    if found["sha256"] != block["sha256"] or found["rows"] != block["rows"] or len(found["seeds"]) != block["distinct_seeds"]:
        raise ValueError(f"{label}: {path} holds sha256 {found['sha256']} rows {found['rows']} distinct seeds {len(found['seeds'])}, detected against the recorded sha256 {block['sha256']} rows {block['rows']} distinct seeds {block['distinct_seeds']}; the copy was edited after the plan was built")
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


def _pair_evidence(attempt_dir: Path, recorded_root, pair: dict) -> tuple[str, Path] | None:
    """We name the first arm receipt, live or retired, of any arm of PAIR, or failing that the first launcher argv, or None when no arm of the pair was launched."""
    from r2p_harness import arms, cli
    retired = attempt_dir / cli.RETIRED_ARMS_DIR
    found: dict[str, list[Path]] = {EVIDENCE_RECEIPT: [], EVIDENCE_LAUNCH: []}
    for arm in pair["arms"]:
        local = _local_arm_root(attempt_dir, recorded_root, arm, pair["pair_id"])
        for kind, name in ((EVIDENCE_RECEIPT, arms.RECEIPT_NAME), (EVIDENCE_LAUNCH, arms.ARGV_NAME)):
            candidates = [local / name, *(sorted(retired.glob(f"*/{arm['run_id']}/{name}")) if retired.is_dir() else [])]
            found[kind].extend(path for path in candidates if path.is_file())
    for kind in (EVIDENCE_RECEIPT, EVIDENCE_LAUNCH):
        if found[kind]:
            return kind, found[kind][0]
    return None


def find_plans(roots: list[Path]) -> list[Path]:
    """We list every plan.json under ROOTS in sorted order, descending into no attempt folder once its plan is found, and following no symlink."""
    plans = []
    for root in roots:
        if not root.is_dir():
            raise ValueError(f"seed-registry scan root {root} is not a directory")
        for dirpath, dirnames, filenames in os.walk(root):
            dirnames.sort()
            if PLAN_FILE in filenames:
                plans.append(Path(dirpath) / PLAN_FILE)
                dirnames[:] = []
    return sorted(set(plans))


def _plan_rows(plan_path: Path, plan: dict) -> tuple[list[dict], dict]:
    """We list the registry rows of one plan's flown pairs and count its planned, receipted and launch-only pairs, refusing a pair whose seeds are not non-negative integers."""
    attempt_dir = plan_path.parent
    episodes = (plan.get("settings") or {}).get("episodes")
    if isinstance(episodes, bool) or not isinstance(episodes, int) or episodes < 1:
        raise ValueError(f"settings.episodes {episodes!r} is not a positive int")
    attempt_id = plan.get("attempt_id") or attempt_dir.name
    counts = {"pairs": len(plan["pairs"]), EVIDENCE_RECEIPT: 0, EVIDENCE_LAUNCH: 0}
    rows = []
    for pair in plan["pairs"]:
        evidence = _pair_evidence(attempt_dir, plan.get("attempt_root"), pair)
        if evidence is None:
            continue
        kind, path = evidence
        counts[kind] += 1
        seeds = pair.get("seeds")
        launcher = pair.get("launcher_seed")
        if not isinstance(seeds, dict) or not seeds or any(isinstance(v, bool) or not isinstance(v, int) or v < 0 for v in [*seeds.values(), launcher]):
            raise ValueError(f"pair {pair.get('pair_id')!r} records seeds {seeds!r} and launcher_seed {launcher!r}, expected non-negative ints")
        common = {"attempt_id": attempt_id, "pair_id": pair["pair_id"], "evidence": kind, "evidence_path": path.as_posix(), "plan_path": plan_path.as_posix()}
        ordered = [stream for stream in streams.STREAMS if stream in seeds] + sorted(stream for stream in seeds if stream not in streams.STREAMS)
        rows.extend({SEED_COLUMN: seeds[stream], "stream": stream, "episode": "", **common} for stream in ordered)
        rows.extend({SEED_COLUMN: base.episode_seed(launcher, episode), "stream": EPISODE_STREAM, "episode": episode, **common} for episode in range(base.FIRST_EPISODE_ID, base.FIRST_EPISODE_ID + episodes))
    return rows, counts


def scan(roots: list[Path]) -> tuple[list[dict], dict]:
    """We read every plan under ROOTS and list one row per seed of each pair any of whose arms left a receipt or a launcher argv, with a summary of what was read and skipped."""
    plans = find_plans(roots)
    print(f"seed-registry scan roots={[root.as_posix() for root in roots]} plans_found={len(plans)}", flush=True)
    rows: list[dict] = []
    skipped = []
    totals = {"pairs_planned": 0, "pairs_flown_receipt": 0, "pairs_flown_launch_only": 0}
    attempts = []
    for index, plan_path in enumerate(plans, start=1):
        try:
            plan = json.loads(plan_path.read_text(encoding="utf-8"))
            if not isinstance(plan, dict) or not isinstance(plan.get("pairs"), list):
                raise ValueError("not a harness plan with a pairs list")
            plan_rows, counts = _plan_rows(plan_path, plan)
        except (OSError, ValueError, KeyError, TypeError) as exc:
            skipped.append({"plan_path": plan_path.as_posix(), "reason": f"{type(exc).__name__}: {exc}"})
            print(f"seed-registry plan {index}/{len(plans)} skipped path={plan_path} reason={type(exc).__name__}: {exc}", flush=True)
            continue
        rows.extend(plan_rows)
        totals["pairs_planned"] += counts["pairs"]
        totals["pairs_flown_receipt"] += counts[EVIDENCE_RECEIPT]
        totals["pairs_flown_launch_only"] += counts[EVIDENCE_LAUNCH]
        if plan_rows:
            attempts.append(plan_path.parent.as_posix())
        print(f"seed-registry plan {index}/{len(plans)} path={plan_path} pairs={counts['pairs']} flown_receipt={counts[EVIDENCE_RECEIPT]} flown_launch_only={counts[EVIDENCE_LAUNCH]} rows={len(plan_rows)}", flush=True)
    summary = {
        "schema": REGISTRY_SCHEMA,
        "written_utc": datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "roots": [root.as_posix() for root in roots],
        "rule": f"a planned pair is flown when any of its arms holds {EVIDENCE_RECEIPT} (arm_receipt.json) or, failing that, {EVIDENCE_LAUNCH} (launcher.argv.json), live under the arm root re-rooted to the attempt folder read or under retired_arms/; each flown pair lists its plan.json seed of every substream and the seed launcher_seed + e - 1 of every episode e",
        "plans_found": len(plans),
        "plans_read": len(plans) - len(skipped),
        "plans_skipped": skipped,
        "attempts_flown": len(attempts),
        **totals,
        "rows": len(rows),
        "distinct_seeds": len({row[SEED_COLUMN] for row in rows}),
        "distinct_episode_seeds": len({row[SEED_COLUMN] for row in rows if row["stream"] == EPISODE_STREAM}),
    }
    print(f"seed-registry scan done plans_read={summary['plans_read']} skipped={len(skipped)} attempts_flown={summary['attempts_flown']} pairs_planned={totals['pairs_planned']} pairs_flown_receipt={totals['pairs_flown_receipt']} pairs_flown_launch_only={totals['pairs_flown_launch_only']} rows={len(rows)} distinct_seeds={summary['distinct_seeds']} distinct_episode_seeds={summary['distinct_episode_seeds']}", flush=True)
    return rows, summary


def sidecar_path(csv_path: Path) -> Path:
    """We name the sidecar JSON written beside a registry CSV."""
    return csv_path.with_name(csv_path.stem + SIDECAR_SUFFIX)


def write_registry(rows: list[dict], summary: dict, out: Path, harness: dict) -> tuple[Path, Path]:
    """We write the registry CSV and its sidecar with the scan roots, the UTC time, the counts, the code identity and the CSV's sha256."""
    target = export.write_csv(out, rows, REGISTRY_COLUMNS)
    sidecar = {**summary, "csv": target.name, "csv_sha256": export.sha256_file(target), "columns": list(REGISTRY_COLUMNS), "harness": harness}
    written = export.atomic_write_json(sidecar_path(target), sidecar)
    print(f"seed-registry written csv={target} rows={len(rows)} sha256={sidecar['csv_sha256']} sidecar={written}", flush=True)
    return target, written
