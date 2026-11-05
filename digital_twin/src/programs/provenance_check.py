#!/usr/bin/env python
"""Judge one package on provenance and on the filesystem paths it names, as a separately named check of the release gate.

A consumer has to be able to trace every file to a source and follow every path the package names. The manifest
lists every shipped file once and states where it came from and under what licence, the composition stays inside
the package and the published roots, and no text file names a path outside the declared roots. Headless and CPU-only.
"""

from __future__ import annotations

import argparse
import collections
import csv
import fnmatch
import json
import os
import re
import sys
import time
from pathlib import Path
from typing import Any

import yaml

from dtlib import acceptance, composition, gaterows

CHECK = "provenance"
PROVENANCE_COLUMNS = ("source", "license", "retrieved_at_utc", "intended_use")
DERIVED = re.compile(r"^derived by run (?P<run>\S+) from (?P<upstream>.+)$")
WRITTEN = re.compile(r"^written by run (?P<run>\S+) from commit (?P<commit>[0-9a-f]{40})$")
TEXT_SUFFIXES = (".json", ".yaml", ".yml", ".md", ".csv", ".usda", ".txt", ".mdl")
# the raw corpus a derived file's named upstream sources live under
RAW_ROOT = Path(os.environ.get("DT_GATE_RAW_ROOT", "/data/shared/raw"))
# the roots a published file may name: published inputs, the pinned container store and each group's sealed records
DECLARED_ROOTS = tuple(p for p in os.environ.get("DT_GATE_DECLARED_ROOTS", "/data/shared/assets,/data/shared/raw,/data/shared/datasets,/data/shared/checkpoints,/data/shared/containers,/data/groups/*/records").split(",") if p)
# the roots a composition may resolve into besides its own package
EXTERNAL_ROOTS = tuple(p for p in os.environ.get("DT_GATE_EXTERNAL_ROOTS", "/data/shared/assets,/data/shared/raw").split(",") if p)
# renderer-native modules a material may name by search path
NATIVE_MODULES = frozenset(p for p in os.environ.get("DT_GATE_NATIVE_MODULES", "OmniPBR.mdl,OmniPBR_ClearCoat.mdl,OmniSurface.mdl,pbr.mdl").split(",") if p)
# top-level directories that mark a token as a filesystem path and not a prim path or a renderer setting
FILESYSTEM_TOPS = tuple(p for p in os.environ.get("DT_GATE_FILESYSTEM_TOPS", "data,home,tmp,mnt,scratch").split(",") if p)
# how many offending paths a row lists before it summarises
DETAIL_LIMIT = int(os.environ.get("DT_GATE_DETAIL_LIMIT", "20"))
# files at the top of a package that its manifest does not list: the manifest itself and the publication's own records
UNLISTED_FILES = frozenset(p for p in os.environ.get("DT_GATE_UNLISTED_FILES", "asset_manifest.csv,PUBLICATION.json,PUBLICATION_MANIFEST.csv").split(",") if p)
# the licence a release provenance gives an upstream source whose licence review is still owed
LICENCE_PENDING = os.environ.get("DT_GATE_LICENCE_PENDING", "pending license review").strip().lower()
# licence statements that name no licence at all, compared case-insensitively
LICENCE_PLACEHOLDERS = frozenset(p.strip().lower() for p in os.environ.get("DT_GATE_LICENCE_PLACEHOLDERS", "unknown,tbd,todo,n/a,none,not recorded,?").split(",") if p.strip())
# whether files may ship while an upstream's licence review is owed; set 0 for the G1-28 release clearance
ALLOW_PENDING_LICENCE = os.environ.get("DT_GATE_ALLOW_PENDING_LICENCE", "1") == "1"


def row(name: str, expected: str, measured: str, threshold: str, passed: bool | None, detail: list[str] | None = None, *, blocked: bool = False) -> dict[str, Any]:
    """One line of this check."""
    return gaterows.row(CHECK, name, expected, measured, threshold, passed, (detail or [])[:DETAIL_LIMIT], blocked=blocked)


def declared(path: str, roots: tuple[str, ...] = DECLARED_ROOTS) -> bool:
    """Whether a filesystem path sits at or under a declared root; a root may carry a wildcard component."""
    parts = Path(os.path.normpath(path)).parts
    return any(len(parts) >= len(Path(root).parts) and all(fnmatch.fnmatchcase(part, pattern) for part, pattern in zip(parts, Path(root).parts, strict=False)) for root in roots)


def named_paths(text: str, tops: tuple[str, ...] = FILESYSTEM_TOPS) -> list[str]:
    """Every filesystem path a text names, recognised by its top-level directory."""
    pattern = re.compile(r"(?<![\w.:/-])/(?:" + "|".join(re.escape(top) for top in tops) + r")/(?:[A-Za-z0-9_.-]+/)*[A-Za-z0-9_.-]+")
    return pattern.findall(text)


def text_files(package: Path) -> list[Path]:
    """The text files of a package."""
    return sorted(path for path in package.rglob("*") if path.is_file() and path.suffix in TEXT_SUFFIXES)


def listing_row(package: Path, table: list[dict[str, str]]) -> dict[str, Any]:
    """Every shipped file listed once: no duplicate, no path leaving the package, nothing listed that is not shipped and nothing shipped that is not listed."""
    counts = collections.Counter((entry.get("path") or "").strip() for entry in table)
    escaping = {path for path in counts if not path or Path(path).is_absolute() or ".." in Path(path).parts}
    shipped = {str(path.relative_to(package)) for path in package.rglob("*") if path.is_file() and not (path.parent == package and path.name in UNLISTED_FILES)}
    duplicated = [f"{path} listed {count} times" for path, count in sorted(counts.items()) if count > 1]
    missing = [f"{path} listed and not shipped" for path in sorted(set(counts) - escaping - shipped)]
    unlisted = [f"{path} shipped and not listed" for path in sorted(shipped - set(counts))]
    offending = [*duplicated, *(f"{path or '(empty path)'} leaves the package" for path in sorted(escaping)), *missing, *unlisted]
    measured = f"{len(shipped)} shipped, {len(counts)} listed, {len(duplicated)} duplicated, {len(escaping)} escaping, {len(missing)} missing, {len(unlisted)} unlisted"
    return row("manifest_lists_each_file_once", f"every shipped file but {', '.join(sorted(UNLISTED_FILES))} listed exactly once at a path inside the package", measured, "0 duplicated, 0 escaping, 0 missing, 0 unlisted", not offending, offending)


def licence_row(table: list[dict[str, str]], provenance: dict[str, Any] | None) -> dict[str, Any]:
    """Every licence statement names a licence, each derived file carries the licence its release provenance declares, and an upstream under review is listed as owed, never shipped as something else."""
    placeholders, differing = [], []
    pending_files, pending_named = 0, set()
    for entry in table:
        statement = (entry.get("license") or "").strip()
        if not statement:
            continue
        terms = [statement, *(part.split(":", 1)[-1].strip() for part in statement.split(";"))]
        if any(term.lower() in LICENCE_PLACEHOLDERS for term in terms):
            placeholders.append(f"{entry.get('path')}: licence {statement[:80]!r} names no licence")
        pending_files += LICENCE_PENDING in statement.lower()
        pending_named |= {part.split(":", 1)[0].strip().rsplit(" ", 1)[-1] for part in statement.split(";") if ":" in part and part.split(":", 1)[1].strip().lower() == LICENCE_PENDING}
        if provenance is not None and DERIVED.match((entry.get("source") or "").strip()):
            try:
                declared_licence = acceptance.provenance_row(entry.get("role") or "", provenance, produced_by_run="", created_at_utc="")["license"]
            except KeyError as missing_rule:
                differing.append(f"{entry.get('path')}: {missing_rule.args[0]}")
                continue
            if statement != declared_licence:
                differing.append(f"{entry.get('path')}: states {statement!r}, the release provenance declares {declared_licence!r}")
    upstream = (provenance or {}).get("upstream") or {}
    owed = set((provenance or {}).get("license_review_owed_for") or [])
    pending = sorted(pending_named | {name for name, source in upstream.items() if str(source.get("license", "")).strip().lower() == LICENCE_PENDING})
    undisclosed = [f"upstream {name} is {LICENCE_PENDING} and not listed in license_review_owed_for" for name in pending if provenance is not None and name not in owed]
    refused = [f"{pending_files} files ship with {LICENCE_PENDING} for {', '.join(pending) or 'an upstream'} and DT_GATE_ALLOW_PENDING_LICENCE is 0"] if pending_files and not ALLOW_PENDING_LICENCE else []
    compared = "each derived file against its release provenance" if provenance is not None else "no release provenance supplied, so declared licences are not compared"
    measured = f"{len(table)} statements, {len(placeholders)} placeholders, {len(differing)} differing, {len(undisclosed)} undisclosed, {pending_files} carrying {LICENCE_PENDING} for {', '.join(pending) or 'none named'} (review {(provenance or {}).get('license_review_status', 'not stated')})"
    threshold = "0 placeholders, 0 differing, 0 undisclosed" + ("" if ALLOW_PENDING_LICENCE else f", 0 carrying {LICENCE_PENDING}")
    offending = [*placeholders, *differing, *undisclosed, *refused]
    return row("licences_are_disposed", f"every licence names a licence and every upstream under review is disclosed as owed; {compared}", measured, threshold, not offending, offending)


def check_package(package: Path, *, root: Path | None = None, manifest: Path | None = None, extra_text: tuple[Path, ...] = (), provenance: dict[str, Any] | None = None) -> dict[str, Any]:
    """Judge one package against its release provenance when given; `root` and `manifest` replace the real ones and `extra_text` is read as if shipped, for fixtures derived from the package."""
    manifest = manifest or package / "asset_manifest.csv"
    roots = sorted(package.glob("*.usda"))
    root = root or (roots[0] if len(roots) == 1 else None)
    rows = []

    table = list(csv.DictReader(manifest.read_text(encoding="utf-8").splitlines())) if manifest.is_file() else []
    if not table:
        rows.append(row("manifest_states_provenance", "a manifest with a row per file", "absent or empty", "present", False, [f"no rows in {manifest}"]))
        rows.append(row("sources_resolve", "every stated source resolves", "not judged", "0 unresolved", None, ["the manifest is absent"], blocked=True))
        rows.append(row("manifest_lists_each_file_once", "every shipped file listed exactly once", "not judged", "0 duplicated, 0 escaping, 0 missing, 0 unlisted", None, ["the manifest is absent"], blocked=True))
        rows.append(row("licences_are_disposed", "every licence names a licence and every upstream under review is disclosed as owed", "not judged", "0 placeholders, 0 differing, 0 undisclosed", None, ["the manifest is absent"], blocked=True))
    else:
        blank = [f"{entry.get('path')} states no {column}" for entry in table for column in PROVENANCE_COLUMNS if not (entry.get(column) or "").strip()]
        rows.append(row("manifest_states_provenance", f"each of {len(table)} manifest rows states {', '.join(PROVENANCE_COLUMNS)}", f"{len(blank)} statements missing", "0 missing", not blank, blank))
        unresolved, derived, written = [], 0, 0
        for entry in table:
            source = (entry.get("source") or "").strip()
            if match := DERIVED.match(source):
                derived += 1
                unresolved += [f"{entry['path']}: upstream {name!r} is not under {RAW_ROOT}" for name in (part.strip() for part in match["upstream"].split(",")) if not (RAW_ROOT / name).is_dir()]
            elif WRITTEN.match(source):
                written += 1
            elif source:
                unresolved.append(f"{entry['path']}: source {source[:80]!r} names neither a run with its upstream sources nor a run with its commit")
        rows.append(row("sources_resolve", "every stated source is a run with upstream sources in the raw corpus, or a run with its full commit", f"{derived} derived, {written} written, {len(unresolved)} unresolved", "0 unresolved", not unresolved, unresolved))
        rows.append(listing_row(package, table))
        rows.append(licence_row(table, provenance))

    if root is None:
        rows.append(row("composition_stays_inside", "one root layer at the top of the package", f"{len(roots)} root layers", "1", False))
    else:
        escapes = composition.package_escapes(root, (str(package), *EXTERNAL_ROOTS), NATIVE_MODULES)
        rows.append(row("composition_stays_inside", "every layer and asset the root depends on resolves inside the package or a published root", f"{len(escapes)} escapes", "0 escapes", not escapes, escapes))

    files = [*text_files(package), *extra_text]
    undeclared = sorted({f"{path.name}: {named}" for path in files for named in named_paths(path.read_text(encoding="utf-8", errors="replace")) if not declared(named)})
    rows.append(row("paths_are_declared", f"no text file of {len(files)} names a filesystem path outside the declared roots", f"{len(undeclared)} undeclared paths", "0 undeclared", not undeclared, undeclared))
    return {"check": CHECK, "package": str(package), "declared_roots": list(DECLARED_ROOTS), "passed": gaterows.passed(rows), "rows": rows}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--package", type=Path, required=True, help="the package directory under judgement")
    parser.add_argument("--provenance", type=Path, default=None, help="the target's release_provenance.yaml the package's manifest was built from, to compare each derived file's licence against")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--allow-fail", action="store_true", help="write the report and exit 0 even when a row fails, for a dry run")
    args = parser.parse_args(argv)
    started = time.perf_counter()
    print(f"[PROVENANCE start] package={args.package} provenance={args.provenance or 'none'} declared_roots={','.join(DECLARED_ROOTS)} external_roots={','.join(EXTERNAL_ROOTS)} unlisted={','.join(sorted(UNLISTED_FILES))} allow_pending_licence={ALLOW_PENDING_LICENCE}", flush=True)
    result = check_package(args.package, provenance=yaml.safe_load(args.provenance.read_text(encoding="utf-8")) if args.provenance else None)
    for line in result["rows"]:
        print(f"[PROVENANCE {line['status']}] {line['check']} expected={line['expected']} measured={line['measured']} threshold={line['threshold']}", flush=True)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    temporary = args.out.with_suffix(".tmp")
    temporary.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    temporary.replace(args.out)
    print(f"[PROVENANCE done] status={'MEASURED' if result['passed'] else 'FAILED'} passed={result['passed']} rows={len(result['rows'])} failed={gaterows.failed(result['rows']) or 'none'} out={args.out} elapsed_s={time.perf_counter() - started:,.1f}", flush=True)
    return 0 if result["passed"] or args.allow_fail else 1


if __name__ == "__main__":
    sys.exit(main())
