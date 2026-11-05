"""Resolve Group 1's published semantic contract into Factory path_rules.

Group 1's scene authors semantic class directly on every mesh prim (the
`label_attribute` named in semantic_labels_v1.json). This script reads that
attribute as ground truth, derives the minimal set of path_rules the
Factory's existing SemanticManager already knows how to consume
(factory/semantics.py: exact `mappings` or substring `path_rules`), then
verifies the derived rules reproduce the ground truth exactly before writing
anything. Owner per FactoryV2EndtoEnd.html's "Semantic Contract Adapter"
component: Crystal, support Yaimara.
"""

import json
import hashlib
import os
import sys
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path

import yaml
from pxr import Usd

# GROUP1_SCENE_VERSION selects which published Group 1 release to resolve;
# a new scene version (v1_2, v2, ...) is a new invocation, never an edit to
# this script. Every path below is derived from it unless overridden
# individually, and the output filename carries the version so re-running
# against a newer scene adds an artifact rather than silently replacing one.
GROUP1_ASSETS_ROOT = os.environ.get("GROUP1_ASSETS_ROOT", "/data/shared/assets")
GROUP1_SCENE_VERSION = os.environ.get("GROUP1_SCENE_VERSION", "jwst_inspect_scene_v1_1")

SCENE_USD = os.environ.get(
    "GROUP1_SCENE_USD",
    f"{GROUP1_ASSETS_ROOT}/{GROUP1_SCENE_VERSION}/{GROUP1_SCENE_VERSION}.usda",
)
LABELS_JSON = os.environ.get(
    "GROUP1_SEMANTIC_LABELS",
    f"{GROUP1_ASSETS_ROOT}/{GROUP1_SCENE_VERSION}/semantic_labels_v1.json",
)
OUTPUT_PATH = os.environ.get(
    "SEMANTIC_ADAPTER_OUTPUT",
    str(Path(__file__).resolve().parents[2] / "interface" / f"group1_semantic_adapter_{GROUP1_SCENE_VERSION}.yaml"),
)


def derive_group_token(path):
    """First path segment under /World, the level Group 1's scene groups a class at."""
    parts = path.strip("/").split("/")
    return parts[1] if len(parts) > 1 else parts[0]


def apply_path_rules(path, rules):
    """Mirror factory/semantics.py's matching exactly: first substring match wins."""
    lower = path.lower()
    for rule in rules:
        if any(keyword.lower() in lower for keyword in rule["contains"]):
            return rule["class"]
    return None


def main():
    started = datetime.now(timezone.utc)
    print(f"[before] resolving Group 1 semantic contract, retrieved_at={started.isoformat()}")
    print(f"[before] group1_scene_version={GROUP1_SCENE_VERSION}")
    print(f"[before] scene={SCENE_USD}")
    print(f"[before] labels={LABELS_JSON}")
    print(f"[before] output={OUTPUT_PATH}")

    with open(LABELS_JSON) as f:
        labels = json.load(f)

    label_attribute = labels["label_attribute"]
    declared_classes = set(labels["classes"].keys())
    print(f"[during] label_attribute={label_attribute!r}, {len(declared_classes)} classes declared in contract")

    stage = Usd.Stage.Open(SCENE_USD)
    if stage is None:
        raise FileNotFoundError(f"could not open stage: {SCENE_USD}")

    if stage.GetCompositionErrors():
        raise RuntimeError(f"Scene composition errors: {stage.GetCompositionErrors()}")

    paths_by_class = defaultdict(list)
    unattributed = []

    for prim in stage.Traverse():
        if prim.GetTypeName() != "Mesh":
            continue
        path = str(prim.GetPath())
        attr = prim.GetAttribute(label_attribute)
        value = attr.Get() if attr.IsValid() else None
        if value is None:
            unattributed.append(path)
        else:
            paths_by_class[value].append(path)

    total_meshes = sum(len(v) for v in paths_by_class.values()) + len(unattributed)
    print(f"[during] {total_meshes} mesh prims traversed, {len(unattributed)} missing {label_attribute}")

    if unattributed:
        print(f"[during] WARNING: {len(unattributed)} meshes have no {label_attribute}, e.g. {unattributed[0]}")

    present_classes = set(paths_by_class.keys())
    undeclared = present_classes - declared_classes
    absent = declared_classes - present_classes

    if undeclared:
        print(f"[during] WARNING: {len(undeclared)} classes present in the scene but not in the contract: {sorted(undeclared)}")
    if absent:
        print(f"[during] {len(absent)} declared classes not present in this scene's hierarchy: {sorted(absent)}")

    if total_meshes == 0 or unattributed or undeclared:
        raise RuntimeError(
            f"Scene contract check failed: meshes={total_meshes}, "
            f"missing_labels={len(unattributed)}, undeclared={sorted(undeclared)}"
        )

    # one path_rule per class, contains lists every group token that class's
    # meshes actually appear under. The verification pass below is what
    # actually proves this is safe, not this grouping step by itself.
    rules = []

    for class_name, paths in sorted(paths_by_class.items()):
        tokens = sorted({derive_group_token(p) for p in paths})
        if len(tokens) > 1:
            print(f"[during] {class_name} spans {len(tokens)} path groups: {tokens}")
        rules.append({"class": class_name, "contains": [f"/{t}/" for t in tokens]})

    # verify the derived rules actually reproduce the ground truth before
    # writing anything; a rule set that looks right and isn't is worse than
    # no rule set
    mismatches = 0
    unmatched = 0
    for class_name, paths in paths_by_class.items():
        for path in paths:
            predicted = apply_path_rules(path, rules)
            if predicted is None:
                unmatched += 1
            elif predicted != class_name:
                mismatches += 1

    verified = mismatches == 0 and unmatched == 0
    print(f"[after] verification: {mismatches} mismatched, {unmatched} unmatched against {total_meshes - len(unattributed)} attributed meshes")

    if not verified:
        raise RuntimeError(
            f"derived path_rules do not reproduce the authored {label_attribute} exactly "
            f"({mismatches} mismatched, {unmatched} unmatched); refusing to write an unverified adapter output"
        )

    group2_mask_by_class = {
        name: meta["group2_mask"]
        for name, meta in labels["classes"].items()
        if "group2_mask" in meta
    }

    output = {
        "provenance": {
            "generated_utc": datetime.now(timezone.utc).isoformat(),
            "scene_sha256": hashlib.sha256(Path(SCENE_USD).read_bytes()).hexdigest(),
            "contract_sha256": hashlib.sha256(Path(LABELS_JSON).read_bytes()).hexdigest(),
            "group1_scene_version": GROUP1_SCENE_VERSION,
            "source_scene": SCENE_USD,
            "source_labels": LABELS_JSON,
            "contract_schema_version": labels.get("schema_version"),
            "contract_frozen_by_run": labels.get("frozen_by_run"),
            "verified_against_authored_attribute": True,
        },
        "semantics": {
            "enabled": True,
            "classification_mode": "path_rules",
            "mappings": {},
            "path_rules": rules,
        },
        "group2_mask_by_class": group2_mask_by_class,
    }

    out_path = Path(OUTPUT_PATH)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w") as f:
        yaml.safe_dump(output, f, sort_keys=False)

    print(f"[after] wrote {len(rules)} verified path_rules covering {total_meshes - len(unattributed)} meshes to {out_path}")
    print(f"[after] elapsed={(datetime.now(timezone.utc) - started).total_seconds():.1f}s")

    return output


if __name__ == "__main__":
    main()
