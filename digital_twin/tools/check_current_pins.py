#!/usr/bin/env python3
"""Refuse live code that names a retired Digital Twin asset version or a legacy alias, so every live default stays on the current release set.

A reference is retired when its deliverable's current version in CURRENT.csv differs from the version it names, or when it names a flat alias listed in LEGACY_PATHS.csv. A file is history, and exempt, when it belongs to an experiment the registry records as executed, retracted or stopped, when it matches a declared history glob, or when the reference is a declared lineage entry; every exemption is reported with its reason.
"""

from __future__ import annotations

import argparse
import csv
import fnmatch
import json
import os
import re
import sys
from dataclasses import asdict, dataclass
from pathlib import Path

import yaml

PACKAGE_ROOT = Path(__file__).resolve().parents[1]
GROUP = "digital_twin"
HISTORY_STATUSES = {"executed", "retracted", "stopped"}
TEXT_SUFFIXES = {".py", ".yaml", ".yml", ".json", ".csv", ".sbatch", ".sh", ".env", ".toml", ".usda", ".md", ".kit", ".txt"}


@dataclass(frozen=True)
class Reference:
    path: str
    line: int
    reference: str
    deliverable: str
    named: str
    current: str
    state: str
    reason: str


def knobs() -> dict[str, Path]:
    """Inputs the check reads; each is an environment knob with a documented default."""
    return {
        "current": Path(os.environ.get("DT_CURRENT_CSV", "/data/shared/assets/CURRENT.csv")),
        "legacy": Path(os.environ.get("DT_LEGACY_PATHS_CSV", "/data/shared/assets/LEGACY_PATHS.csv")),
        "package": Path(os.environ.get("DT_CURRENCY_PACKAGE_ROOT", str(PACKAGE_ROOT))),
        "rules": Path(os.environ.get("DT_CURRENCY_RULES", str(PACKAGE_ROOT / "config/currency/currency_rules.yaml"))),
        "assets": Path(os.environ.get("DT_ASSETS_ROOT", "/data/shared/assets")),
    }


def current_versions(path: Path) -> dict[str, str]:
    """Current version of every Digital Twin deliverable."""
    with path.open(newline="", encoding="utf-8") as handle:
        return {row["deliverable"]: row["current_version"] for row in csv.DictReader(handle) if row["group"] == GROUP}


def legacy_aliases(path: Path) -> dict[str, tuple[str, str]]:
    """Flat alias name to the (deliverable, version) it stands for."""
    aliases: dict[str, tuple[str, str]] = {}
    pattern = re.compile(rf"/data/shared/assets/{GROUP}/([a-z0-9_]+)/versions/([A-Za-z0-9_]+)$")
    with path.open(newline="", encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            old = row["old_path"]
            if not old.startswith(f"{GROUP}/"):
                continue
            match = pattern.match(row["new_path"])
            if match:
                aliases[old.split("/", 1)[1]] = (match.group(1), match.group(2))
    return aliases


def experiment_status(package: Path) -> dict[str, tuple[str, str]]:
    """Experiment id to (status, study) from the study registries."""
    registry: dict[str, tuple[str, str]] = {}
    for path in sorted(package.glob("research/studies/*/experiments/*.yaml")):
        entry = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
        registry[entry.get("id", path.stem)] = (str(entry.get("status", "")), path.parts[-3])
    return registry


def load_rules(path: Path) -> dict:
    """Scan scope, history globs, lineage entries and pending repins, each with its reason; a pending repin also names the card that resolves it."""
    rules = yaml.safe_load(path.read_text(encoding="utf-8"))
    if rules.get("schema") != "dt-currency-rules-v1":
        raise SystemExit(f"{path}: schema {rules.get('schema')!r} is not dt-currency-rules-v1")
    for entry in rules.get("history", []) + rules.get("lineage", []) + rules.get("pending", []):
        if not entry.get("reason"):
            raise SystemExit(f"{path}: entry {entry} names no reason")
    for entry in rules.get("pending", []):
        if not entry.get("card"):
            raise SystemExit(f"{path}: pending entry {entry['glob']} names no card")
    return rules


def published_spec(relative: str, assets: Path, current: dict[str, str]) -> str | None:
    """A versioned release spec whose version is already published describes that version, so it is history."""
    match = re.fullmatch(r"config/releases/([a-z0-9_]+?)_(v[0-9][A-Za-z0-9_]*)\.ya?ml", relative)
    if match and match.group(1) in current and (assets / GROUP / match.group(1) / "versions" / match.group(2)).is_dir():
        return f"release spec of published {match.group(1)} {match.group(2)}"
    return None


def owning_experiment(relative: str, text: str, registry: dict[str, tuple[str, str]]) -> str | None:
    """The registered experiment a file belongs to, by its stem or, for a batch script, the notebook or config it runs."""
    stem = Path(relative).stem
    if relative.startswith("sbatch/"):
        for name in re.findall(r"(?:notebooks/experiments/[a-z_]+/|config/experiments/)([a-z0-9_]+)\.(?:py|yaml)", text):
            if name in registry:
                return name
        stem = stem.removeprefix("run_")
    if stem in registry:
        return stem
    # tools and batch scripts drop the experiment's version suffix, so a single <stem>_vN experiment owns them
    versioned = [eid for eid in registry if re.fullmatch(rf"{re.escape(stem)}_v[0-9]+", eid)]
    return versioned[0] if len(versioned) == 1 else None


def scan(package: Path, assets: Path, current: dict[str, str], aliases: dict[str, tuple[str, str]], registry: dict[str, tuple[str, str]], rules: dict) -> list[Reference]:
    """Every reference to a Digital Twin version or alias in the live scope, classified retired, pending, history, lineage or current."""
    deliverables = "|".join(sorted(map(re.escape, current), key=len, reverse=True))
    versioned = re.compile(rf"(?<![A-Za-z0-9_])({deliverables})/versions/([A-Za-z0-9_]+)")
    alias_names = "|".join(sorted(map(re.escape, aliases), key=len, reverse=True))
    # an alias is a path segment under the asset tree, never a file or experiment that happens to share its name
    flat = re.compile(rf"(?:(?:assets|{GROUP})/|\$A/|\}}/)({alias_names})(?=[/\"'\s,)]|$)") if aliases else None
    lineage = {(e["path"], e["reference"]): e["reason"] for e in rules.get("lineage", [])}
    found: list[Reference] = []
    for scope in rules["scope"]:
        for path in sorted((package / scope).rglob("*")):
            if not path.is_file() or path.suffix not in TEXT_SUFFIXES:
                continue
            relative = path.relative_to(package).as_posix()
            text = path.read_text(encoding="utf-8", errors="replace")
            history = next((e["reason"] for e in rules.get("history", []) if fnmatch.fnmatch(relative, e["glob"])), None)
            history = history or published_spec(relative, assets, current)
            owner = owning_experiment(relative, text, registry)
            if history is None and owner and registry[owner][0] in HISTORY_STATUSES:
                history = f"belongs to experiment {owner}, status {registry[owner][0]}"
            pending = next((e for e in rules.get("pending", []) if fnmatch.fnmatch(relative, e["glob"])), None)
            for number, line in enumerate(text.splitlines(), start=1):
                hits = [(m.group(0), m.group(1), m.group(2)) for m in versioned.finditer(line)]
                if flat:
                    hits += [(m.group(0), *aliases[m.group(1)]) for m in flat.finditer(line)]
                for reference, deliverable, named in hits:
                    now = current.get(deliverable, "")
                    is_alias = "/versions/" not in reference
                    if named == now and not is_alias:
                        continue
                    if (relative, reference) in lineage:
                        state, reason = "lineage", lineage[(relative, reference)]
                    elif history is not None:
                        state, reason = "history", history
                    elif pending is not None:
                        state, reason = "pending", f"{pending['card']}: {pending['reason']}"
                    else:
                        state = "retired"
                        reason = f"legacy alias of {deliverable} {named}" if is_alias else f"{deliverable} {named} is retired"
                    found.append(Reference(relative, number, reference, deliverable, named, now, state, reason))
    return found


def sha256(path: Path) -> str:
    """Digest of an input file the classification depended on."""
    import hashlib

    return hashlib.sha256(path.read_bytes()).hexdigest()


def summarize(branch_report: Path, main_report: Path, out: Path) -> int:
    """Counts per state, deliverable, pending card and alias for both trees, the input digests, and the references each tree refuses that the other does not."""
    trees = {name: json.loads(path.read_text(encoding="utf-8")) for name, path in (("branch", branch_report), ("main", main_report))}
    summary: dict = {"schema": "dt-current-pins-summary-v1", "inputs": {name: {"path": str(p), "sha256": sha256(p)} for name, p in knobs().items() if p.is_file()}}
    for name, refs in trees.items():
        retired = [r for r in refs if r["state"] == "retired"]
        summary[name] = {
            "by_state": {s: sum(r["state"] == s for r in refs) for s in ("retired", "pending", "history", "lineage")},
            "retired_by_deliverable": {d: sum(r["deliverable"] == d for r in retired) for d in sorted({r["deliverable"] for r in retired})},
            "pending_by_card": {c: sum(r["reason"].startswith(f"{c}:") for r in refs if r["state"] == "pending") for c in sorted({r["reason"].split(":", 1)[0] for r in refs if r["state"] == "pending"})},
            "alias_citations": {a: sum(r["reference"] == a for r in refs if "/versions/" not in r["reference"]) for a in sorted({r["reference"] for r in refs if "/versions/" not in r["reference"]})},
            "retired_files": len({r["path"] for r in retired}),
        }
    keys = {name: {(r["path"], r["reference"]) for r in refs if r["state"] == "retired"} for name, refs in trees.items()}
    summary["refused_on_main_only"] = sorted(f"{p} {ref}" for p, ref in keys["main"] - keys["branch"])
    summary["refused_on_branch_only"] = sorted(f"{p} {ref}" for p, ref in keys["branch"] - keys["main"])
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_suffix(out.suffix + ".tmp")
    tmp.write_text(json.dumps(summary, indent=1) + "\n", encoding="utf-8")
    tmp.replace(out)
    print(f"branch {summary['branch']['by_state']} main {summary['main']['by_state']}; refused on main only {len(summary['refused_on_main_only'])}, on branch only {len(summary['refused_on_branch_only'])}; wrote {out}")
    if not trees["main"]:
        print("FAIL: the main control classified no reference, so the archive it scans is empty or wrong")
        return 1
    return 1 if summary["refused_on_branch_only"] or summary["branch"]["by_state"]["retired"] else 0


def main(argv: list[str] | None = None) -> int:
    """Print every retired reference with its current version, write the full classification when asked, and fail while any remains."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--report", type=Path, help="write every classified reference as JSON")
    parser.add_argument("--summarize", nargs=2, type=Path, metavar=("BRANCH", "MAIN"), help="compare two reports instead of scanning")
    parser.add_argument("--out", type=Path, help="where --summarize writes its summary")
    args = parser.parse_args(argv)
    if args.summarize:
        if not args.out:
            parser.error("--summarize needs --out")
        return summarize(*args.summarize, args.out)
    paths = knobs()
    print(f"checking {paths['package']} against {paths['current']} and {paths['legacy']} with rules {paths['rules']}")
    current = current_versions(paths["current"])
    aliases = legacy_aliases(paths["legacy"])
    registry = experiment_status(paths["package"])
    rules = load_rules(paths["rules"])
    references = scan(paths["package"], paths["assets"], current, aliases, registry, rules)
    counts = {state: sum(r.state == state for r in references) for state in ("retired", "pending", "history", "lineage")}
    print(f"{len(current)} current deliverables, {len(aliases)} legacy aliases, {len(registry)} registered experiments; references: {counts}")
    for ref in references:
        if ref.state in ("retired", "pending"):
            print(f"{ref.state.upper()} {ref.path}:{ref.line} {ref.reference} (current {ref.deliverable} {ref.current}): {ref.reason}")
    if args.report:
        args.report.parent.mkdir(parents=True, exist_ok=True)
        tmp = args.report.with_suffix(args.report.suffix + ".tmp")
        tmp.write_text(json.dumps([asdict(r) for r in references], indent=1) + "\n", encoding="utf-8")
        tmp.replace(args.report)
        print(f"wrote {args.report}")
    if counts["retired"]:
        print(f"FAIL: {counts['retired']} live references name a retired version or a legacy alias")
        return 1
    print("PASS: every live reference names a current version")
    return 0


if __name__ == "__main__":
    sys.exit(main())
