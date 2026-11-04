"""We judge a gated plan from its sealed artifacts alone: truth_firewall F1 to F6 (identity and sealed ledgers, no label or state path, image and mask provenance, decision replay, input linkage and phase cross-check, independent recompute) and the explained-divergence null with its causal trace; the sole-actor comparison with the ungated default attempt and the whole-flight sole-channel comparison of every two arms of a pair live in perception_gate.gate_report, which has all five attempts."""

from __future__ import annotations

import ast
import hashlib
import json
from pathlib import Path

from r2p_harness import base, divergence, export, pairs, perception_gate, records

FIREWALL_CHECKS = ("F1", "F2", "F3", "F4", "F5", "F6")
# the standard-library modules the pure rule module may import, and the base packages and modules the gate may never import: state, controllers, the native adapter and the capture that holds the true state
RULE_IMPORT_WHITELIST = ("__future__", "dataclasses", "math", "typing")
GATE_FORBIDDEN_IMPORTS = ("autonomous.environment", "autonomous.controllers", "interface.isaac", "interface.group2.group2_capture", "interface.group2.group2_storage")
# names through which a source could import a module the static check does not see as an import statement
DYNAMIC_IMPORT_NAMES = ("__import__", "__builtins__", "importlib", "builtins")
# G interface/group2/perception_gate.py: the one method that sees capture data takes two paths, never the frame record
GATE_CLASS = "PerceptionGate"
OBSERVE_METHOD = "observe"
OBSERVE_PARAMETERS = ("self", "episode", "control_step", "frame_id", "acting_image", "counterfactual_image")
SCRIPTED_MODULE = perception_gate.SCRIPTED_MODULE
SCRIPTED_CLASS = "ScriptedFlightController"
ACT_METHOD = "act"
COMPONENT_GT_MODULE = perception_gate.COMPONENT_GT_MODULE
GT_FIELDS_NAME = "GT_FIELDS"
# G interface/group2/perception_gated_controller.py INPUT_PROVENANCE: every controller input of the gated wrapper comes from truth
PROVENANCE_ORACLE = "oracle"
PERCEPTION_DIR = "perception"
TABLES_DIR = "tables"
FRAMES_FILE = "frames.csv"
SIDECAR_FILE = "sidecar.json"
BASE_TREE_FILE = "base_tree.json"
CONTROL_MODE_COLUMN = "control_mode"
PHASE_COLUMN = "phase"
# runs/<run_id>/metrics/<file>: the receipt key under which verify_arm sealed each gate ledger's digest and row count
RECEIPT_LEDGER_KEYS = {"perception_gate_ledger": "ledger", "policy_inputs": "policy_inputs"}
problems_listed = perception_gate.problems_listed


def gated(plan) -> bool:
    """We tell whether a plan carries a gate block."""
    return isinstance(plan, dict) and isinstance(plan.get(pairs.GATE_KEY), dict)


def arm_record(inputs, pair: dict, arm: dict, own_found) -> dict:
    """We read one gated arm's manifest and both gate ledgers once, located inside the arm's own run directory, keeping every read problem."""
    cache = inputs.__dict__.setdefault("_gate_arms", {})
    key = (pair["pair_id"], arm["arm"])
    if key in cache:
        return cache[key]
    outputs = inputs.outputs(arm)
    record = {"manifest": inputs.manifest(arm), "outputs": outputs, "header": None, "captures": None, "policy": None, "problems": [], "paths": []}
    for name in base.GATE_LEDGER_KEYS:
        path, found = outputs.get(name), outputs["found"].get(name, "missing")
        if path is None or found not in own_found:
            record["problems"].append(f"pair {key[0]} arm {key[1]}: {name} found {found} at {path}, expected one of {list(own_found)} inside the arm's own run directory")
            continue
        record["paths"].append(Path(path).as_posix())
        try:
            if name == "policy_inputs":
                record["policy"] = perception_gate.read_jsonl(Path(path))
            else:
                record["header"], record["captures"] = perception_gate.read_ledger(Path(path))
        except (OSError, ValueError) as exc:
            record["problems"].append(f"pair {key[0]} arm {key[1]}: {path} unreadable: {exc}")
    cache[key] = record
    return record


def _source(root: Path, relative: str, expected: str | None, problems: list) -> str | None:
    """We read one snapshot source file as text, refusing one that is absent or whose bytes do not hash to the digest the plan recorded for the arms' base."""
    path = Path(root) / relative
    if not path.is_file():
        problems.append(f"{path} is absent from the attempt's plan-time source snapshot")
        return None
    data = path.read_bytes()
    digest = hashlib.sha256(data).hexdigest()
    if expected is None or digest != expected:
        problems.append(f"{path} hashes to {digest}, not the {expected} the plan recorded for the arms' base; the snapshot was edited after the plan")
        return None
    return data.decode("utf-8")


def _package_of(relative: str) -> str:
    """We name the package a base module lives in from its path relative to the base root."""
    return ".".join(Path(relative).parent.parts)


def _imports(tree: ast.AST, package: str) -> list[tuple[str, str]]:
    """We list (imported module, bound name) for every import statement, relative imports resolved against PACKAGE: import a.b imports a.b and binds a (or a.b under an alias); from m import x imports m and binds m.x."""
    out = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            out.extend((alias.name, alias.name if alias.asname else alias.name.split(".")[0]) for alias in node.names)
        elif isinstance(node, ast.ImportFrom):
            if node.level:
                parts = package.split(".") if package else []
                kept = parts[:len(parts) - (node.level - 1)] if node.level - 1 <= len(parts) else []
                module = ".".join([*kept, *([node.module] if node.module else [])])
            else:
                module = node.module or ""
            out.extend((module, f"{module}.{alias.name}" if module else alias.name) for alias in node.names)
    return out


def _dynamic_imports(tree: ast.AST) -> list[str]:
    """We list the references through which a source could import a module without an import statement: __import__, __builtins__, importlib, builtins and sys.modules."""
    found = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Name) and node.id in DYNAMIC_IMPORT_NAMES:
            found.append(node.id)
        elif isinstance(node, ast.Attribute) and node.attr == "modules" and isinstance(node.value, ast.Name) and node.value.id == "sys":
            found.append("sys.modules")
    for imported, _bound in _imports(tree, ""):
        if imported.split(".")[0] in DYNAMIC_IMPORT_NAMES:
            found.append(imported)
    return found


def _under(name: str, prefixes) -> bool:
    """We tell whether NAME is one of PREFIXES or lies under one."""
    return any(name == prefix or name.startswith(f"{prefix}.") for prefix in prefixes)


def _reaches(name: str, prefixes) -> bool:
    """We tell whether NAME is one of PREFIXES, lies under one, or is a package above one, so binding it gives attribute access to the module."""
    return _under(name, prefixes) or any(prefix.startswith(f"{name}.") for prefix in prefixes)


def forbidden_imports(tree: ast.AST, package: str, prefixes=GATE_FORBIDDEN_IMPORTS) -> list[str]:
    """We list the modules under PREFIXES a parsed source imports, and the names it binds that are such a module or a package above one; a from-import binds only its named members, so its package alone is not counted."""
    found = set()
    for imported, bound in _imports(tree, package):
        if _under(imported, prefixes):
            found.add(imported)
        if _reaches(bound, prefixes):
            found.add(bound)
    return sorted(found)


def _class_method(tree: ast.AST, class_name: str, method: str):
    """We find one method of one class in a parsed source."""
    for node in ast.walk(tree):
        if isinstance(node, ast.ClassDef) and node.name == class_name:
            for item in node.body:
                if isinstance(item, ast.FunctionDef) and item.name == method:
                    return item
    return None


def static_sources(plan: dict, tree_entries: dict, problems: list, snapshot_root) -> dict:
    """We read the gate, rule, Scripted law and label-file sources from the attempt's plan-time snapshot SNAPSHOT_ROOT, each held to the digest the plan recorded for the arms' base, and run F2's source checks: the rule's import whitelist, the gate's forbidden imports (relative imports resolved, a bound package above a forbidden module counted, dynamic imports refused) and observe's exact parameters. Imports made by allowed modules are not walked: F3, F4 and F6 are the guarantee for the decision itself."""
    block = plan[pairs.GATE_KEY]
    root = Path(snapshot_root)
    out = {"input_keys": None, "gt_files": None}
    expected = perception_gate.snapshot_expectations(block, tree_entries)
    if not root.is_dir():
        problems.append(f"{root} is absent: cli plan copies {list(expected)} there so F2 and F5 read the sources the arms flew; plan the attempt again")
        return out
    rule_text = _source(root, perception_gate.RULE_MODULE, expected[perception_gate.RULE_MODULE], problems)
    if rule_text is not None:
        tree = ast.parse(rule_text)
        foreign = [imported for imported, _bound in _imports(tree, _package_of(perception_gate.RULE_MODULE)) if imported.split(".")[0] not in RULE_IMPORT_WHITELIST]
        dynamic = _dynamic_imports(tree)
        if foreign or dynamic:
            problems.append(f"{perception_gate.RULE_MODULE} imports {foreign} and refers to {dynamic}, outside the whitelist {list(RULE_IMPORT_WHITELIST)} with no dynamic import")
    gate_text = _source(root, perception_gate.GATE_MODULE, expected[perception_gate.GATE_MODULE], problems)
    if gate_text is not None:
        tree = ast.parse(gate_text)
        banned = forbidden_imports(tree, _package_of(perception_gate.GATE_MODULE))
        if banned:
            problems.append(f"{perception_gate.GATE_MODULE} imports or binds {banned}, which reach state, controllers, the native adapter or the capture that holds the truth")
        dynamic = _dynamic_imports(tree)
        if dynamic:
            problems.append(f"{perception_gate.GATE_MODULE} refers to {dynamic}, through which a module could be imported without an import statement")
        observe = _class_method(tree, GATE_CLASS, OBSERVE_METHOD)
        arguments = None if observe is None else observe.args
        names = None if arguments is None else tuple(arg.arg for arg in (*arguments.posonlyargs, *arguments.args))
        if names != OBSERVE_PARAMETERS or arguments is None or arguments.vararg or arguments.kwarg or arguments.kwonlyargs:
            problems.append(f"{GATE_CLASS}.{OBSERVE_METHOD} parameters detected {names}, expected exactly {OBSERVE_PARAMETERS} with no other argument")
    scripted_text = _source(root, SCRIPTED_MODULE, expected[SCRIPTED_MODULE], problems)
    if scripted_text is not None:
        act = _class_method(ast.parse(scripted_text), SCRIPTED_CLASS, ACT_METHOD)
        if act is None:
            problems.append(f"{SCRIPTED_MODULE} defines no {SCRIPTED_CLASS}.{ACT_METHOD}")
        else:
            out["input_keys"] = sorted(arg.arg for arg in act.args.args if arg.arg != "self")
    gt_text = _source(root, COMPONENT_GT_MODULE, expected[COMPONENT_GT_MODULE], problems)
    if gt_text is not None:
        for node in ast.parse(gt_text).body:
            if isinstance(node, ast.Assign) and any(isinstance(target, ast.Name) and target.id == GT_FIELDS_NAME for target in node.targets):
                out["gt_files"] = sorted(ast.literal_eval(node.value).values())
        if out["gt_files"] is None:
            problems.append(f"{COMPONENT_GT_MODULE} defines no literal {GT_FIELDS_NAME}")
    return out


def truth_firewall(inputs, own_found) -> tuple[str, str, list[str]]:
    """We evaluate F1 to F6 on every arm of a gated plan and return the status, the details naming the arm, episode and step of each failure, and the extra evidence paths."""
    plan = inputs.plan
    block = plan[pairs.GATE_KEY]
    settings = plan["settings"]
    listed = problems_listed()
    found = {check: [] for check in FIREWALL_CHECKS}
    evidence: list[str] = []
    tree_path = inputs.root / BASE_TREE_FILE
    tree_doc = json.loads(tree_path.read_text(encoding="utf-8")) if tree_path.is_file() else None
    entries = (tree_doc or {}).get(base.TREE_ENTRIES_KEY) or {}
    if tree_doc is None:
        found["F1"].append(f"{tree_path} is absent, so the flown modules cannot be held to the planned base")
    else:
        evidence.append(tree_path.as_posix())
    static = static_sources(plan, entries, found["F2"], inputs.root / perception_gate.SOURCE_SNAPSHOT_DIR)
    if static["input_keys"] is None:
        found["F5"].append(f"the Scripted law's input keys could not be read from {inputs.root / perception_gate.SOURCE_SNAPSHOT_DIR}, so no policy-input row can be held to them")
    mode = plan["mode"]
    frames = {(row["pair_id"], row["arm"], int(row["episode_id"]), int(row["control_step"]), row["renderer_label"]): row for row in inputs.table("frame_records") if row["mode"] == mode}
    steps = {(row["pair_id"], row["arm"], int(row["episode_id"]), int(row["step"])): row for row in inputs.table("step_records") if row["mode"] == mode}
    names = block["model"]["class_names"]
    records_by_arm = {}
    # None unless the plan stops at the coverage target, when F5 expects each episode's own flown control steps
    flown_by_arm = perception_gate.attempt_flown_steps(inputs)
    for pair in plan["pairs"]:
        for arm in pair["arms"]:
            record = arm_record(inputs, pair, arm, own_found)
            records_by_arm[(pair["pair_id"], arm["arm"])] = record
            evidence.extend(record["paths"])
            found["F3"].extend(record["problems"])
            label = f"pair {pair['pair_id']} arm {arm['arm']}"
            receipt = inputs.receipt(pair, arm)
            _f1(record, block, arm["arm"], entries, label, found["F1"])
            _f1_sealed(record, receipt, label, found["F1"])
            _f2(record, arm, label, static, found["F2"])
            if record["captures"] is None:
                continue
            _f3(record, frames, pair["pair_id"], arm["arm"], block, label, found["F3"])
            _f4(record, block, label, found["F4"])
            if record["policy"] is not None:
                flown = None
                if flown_by_arm is not None:
                    flown, flown_problems = flown_by_arm[(pair["pair_id"], arm["arm"])]
                    found["F5"].extend(flown_problems)
                _f5(record, steps, pair["pair_id"], arm["arm"], block, settings, static, receipt, label, found["F5"], flown=flown)
    f6_status, f6_evidence = _f6(inputs, block, records_by_arm, names, found["F6"])
    evidence.extend(f6_evidence)
    summary = "; ".join(f"{check} {'fail' if found[check] else ('not_run' if check == 'F6' and f6_status == 'not_run' else 'pass')} ({len(found[check])})" + (": " + " | ".join(found[check][:listed]) if found[check] else "") for check in FIREWALL_CHECKS)
    arms_count = sum(len(pair["arms"]) for pair in plan["pairs"])
    if any(found[check] for check in FIREWALL_CHECKS):
        status, lead = "fail", "failed"
    elif f6_status == "not_run":
        status, lead = "not_run", perception_gate.AWAITING_RECOMPUTE
    else:
        status, lead = "pass", "passed"
    details = f"{lead}: {perception_gate.NAVIGATION_LABEL}; policy {plan['policy']['policy_id']} arms={arms_count} streams={block['streams']} enforce={block['enforce']} theta={block['theta']}; {summary}"
    print(f"truth_firewall status={status} problems={ {check: len(found[check]) for check in FIREWALL_CHECKS} } f6={f6_status}", flush=True)
    return status, details, evidence


def _f1(record: dict, block: dict, arm_label: str, entries: dict, label: str, problems: list) -> None:
    """F1: the manifest's gate record names this plan's spec, stream, enforcement and checkpoint, and the gate, rule, wrapper and G2 code the arm flew equal the planned base tree."""
    manifest = record["manifest"] or {}
    runtime = base._get_path(manifest, base.GATE_RUNTIME_PATH, None)
    if not isinstance(runtime, dict):
        problems.append(f"{label}: manifest has no {'.'.join(base.GATE_RUNTIME_PATH)}")
        return
    for key, value in perception_gate.runtime_expectations(block, arm_label).items():
        if runtime.get(key) != value:
            problems.append(f"{label}: manifest {'.'.join(base.GATE_RUNTIME_PATH)}.{key} detected {runtime.get(key)!r} expected {value!r}")
    sources = manifest.get(base.MANIFEST_SOURCES_KEY) or {}
    for path, digest in block["base_modules"].items():
        if sources.get(path) != digest or entries.get(path) != digest:
            problems.append(f"{label}: {path} plan {digest} manifest source_sha256 {sources.get(path)} base_tree {entries.get(path)}")
    for path, digest in block["g2_code"].items():
        if entries.get(path) != digest:
            problems.append(f"{label}: {path} plan {digest} base_tree {entries.get(path)}")
    header = record["header"]
    if header is not None and (header.get("spec_sha256") != block["spec_sha256"] or header.get("stream") != block["streams"][arm_label]):
        problems.append(f"{label}: ledger header spec_sha256 {header.get('spec_sha256')} stream {header.get('stream')} expected {block['spec_sha256']} {block['streams'][arm_label]}")


def _f1_sealed(record: dict, receipt, label: str, problems: list) -> None:
    """F1: each gate ledger still hashes to, and holds the rows of, the digest and count verify_arm sealed into the arm receipt when the arm was accepted."""
    sealed = (receipt or {}).get("perception_gate") if isinstance(receipt, dict) else None
    if not isinstance(sealed, dict):
        problems.append(f"{label}: the arm receipt carries no perception_gate record, so the ledgers cannot be held to what was accepted")
        return
    counts = {"perception_gate_ledger": None if record["captures"] is None else len(record["captures"]), "policy_inputs": None if record["policy"] is None else len(record["policy"])}
    for name, key in RECEIPT_LEDGER_KEYS.items():
        entry = sealed.get(key) or {}
        path = record["outputs"].get(name)
        if path is None:
            continue
        digest = export.sha256_file(Path(path))
        if entry.get("sha256") != digest or entry.get("rows") != counts[name]:
            problems.append(f"{label}: {path} hashes to {digest} with {counts[name]} rows, detected against the receipt's sealed {entry.get('sha256')} with {entry.get('rows')} rows; the ledger changed after the arm was accepted")


def _f2(record: dict, arm: dict, label: str, static: dict, problems: list) -> None:
    """F2: the arm captured option A without semantic labels and its storage holds no label file."""
    config = (record["manifest"] or {}).get(base.MANIFEST_CONFIG_KEY) or {}
    capture = config.get("capture") or {}
    if capture.get("option") != "optionA" or capture.get("semantic_gt") is not False:
        problems.append(f"{label}: config.capture.option {capture.get('option')!r} semantic_gt {capture.get('semantic_gt')!r}, expected 'optionA' and false")
    image_root = record["outputs"].get("image_root")
    gt_files = static.get("gt_files")
    if image_root is None or gt_files is None:
        problems.append(f"{label}: image root {image_root} and label file names {gt_files} are needed to show no label is reachable")
        return
    reachable = sorted(path.relative_to(image_root).as_posix() for path in Path(image_root).rglob("*") if path.is_file() and path.name in gt_files)
    if reachable:
        problems.append(f"{label}: storage {image_root} holds label files {reachable[:problems_listed()]} ({len(reachable)})")


def _mask_problems(image: dict, out_dir: Path, classes: int, where: str, problems: list) -> None:
    """We hold one ledger image's mask PNG to the row: its file digest, its decoded pixels' digest, its class pixel counts and its size."""
    import numpy as np
    from PIL import Image
    relative = image.get("mask_file")
    path = Path(out_dir) / str(relative)
    if not relative or not path.is_file():
        problems.append(f"{where}: {image.get('stream')} mask {path} is absent")
        return
    digest = export.sha256_file(path)
    if digest != image.get("mask_file_sha256"):
        problems.append(f"{where}: {path} hashes to {digest}, the ledger records {image.get('mask_file_sha256')}")
        return
    with Image.open(path) as opened:
        mode, mask = opened.mode, np.ascontiguousarray(np.asarray(opened))
    pixels = np.bincount(mask.reshape(-1), minlength=classes).tolist() if mask.dtype == np.uint8 else None
    if mode != "L" or mask.shape != (image.get("height"), image.get("width")) or hashlib.sha256(mask.tobytes()).hexdigest() != image.get("mask_sha256") or pixels != image.get("class_px"):
        problems.append(f"{where}: {path} decodes to mode {mode} shape {mask.shape} mask {hashlib.sha256(mask.tobytes()).hexdigest()[:12]} pixels equal {pixels == image.get('class_px')}, against the ledger's {image.get('height')}x{image.get('width')} mask {str(image.get('mask_sha256'))[:12]}")


def _f3(record: dict, frames: dict, pair_id: str, arm_label: str, block: dict, label: str, problems: list) -> None:
    """F3: every ledger row is one captured step of the arm whose acting and counterfactual images are byte for byte the archived frame records of the two renderers, and whose mask PNGs beside the ledger hash and decode to the masks and class pixels the row records."""
    captured = {(key[2], key[3]) for key in frames if key[0] == pair_id and key[1] == arm_label}
    seen = []
    stream = block["streams"][arm_label]
    ledger = record["outputs"].get("perception_gate_ledger")
    out_dir = None if ledger is None else Path(ledger).parent
    classes = len(block["model"]["classes"])
    for row in record["captures"]:
        step = (int(row["episode_id"]), int(row["control_step"]))
        seen.append(step)
        where = f"{label} episode {step[0]} step {step[1]}"
        acting = row["acting"]
        if acting.get("stream") != stream:
            problems.append(f"{where}: acting stream {acting.get('stream')!r} expected {stream!r}")
            continue
        images = [(acting, perception_gate.SECTION_LABELS[stream])]
        if block["counterfactual"]:
            other = row.get("counterfactual") or {}
            images.append((other, next(name for name in pairs.ARMS if name != perception_gate.SECTION_LABELS[stream])))
        for image, renderer in images:
            frame = frames.get((pair_id, arm_label, step[0], step[1], renderer))
            if frame is None:
                problems.append(f"{where}: no {renderer} frame record for this capture")
            elif image.get("image_sha256") != frame["image_sha256"] or int(image.get("image_bytes", -1)) != int(frame["image_bytes"]):
                problems.append(f"{where}: {renderer} image {image.get('image_sha256')} ({image.get('image_bytes')} bytes) against frame record {frame['image_sha256']} ({frame['image_bytes']} bytes)")
            if out_dir is not None:
                _mask_problems(image, out_dir, classes, where, problems)
    repeated = len(seen) - len(set(seen))
    listed = problems_listed()
    if repeated or set(seen) != captured:
        problems.append(f"{label}: ledger captures {len(seen)} repeated {repeated} against {len(captured)} captured steps; missing {sorted(captured - set(seen))[:listed]} extra {sorted(set(seen) - captured)[:listed]}")


def _f4(record: dict, block: dict, label: str, problems: list) -> None:
    """F4: an independent replay of the rule reproduces every recorded target fraction, decision and streak from the class pixels, the class table, theta and the cap."""
    classes, target = block["model"]["classes"], block["target_families"]
    theta, cap = block["theta"], block["max_dwell_captures"]
    streaks: dict[int, int] = {}
    for row in sorted(record["captures"], key=lambda item: (int(item["episode_id"]), int(item["control_step"]))):
        episode = int(row["episode_id"])
        where = f"{label} episode {episode} step {row['control_step']}"
        streak = streaks.get(episode, 0)
        if row.get("theta") != theta or row.get("enforce") != block["enforce"] or row.get("streak_before") != streak:
            problems.append(f"{where}: theta {row.get('theta')} enforce {row.get('enforce')} streak_before {row.get('streak_before')} against the plan's {theta} {block['enforce']} and the replayed streak {streak}")
        images = [("acting", row["acting"])] + ([("counterfactual", row["counterfactual"])] if row.get("counterfactual") else [])
        replayed = None
        for name, image in images:
            try:
                fraction = perception_gate.replay_fraction(image["class_px"], classes, target)
            except (KeyError, ValueError, IndexError) as exc:
                problems.append(f"{where}: {name} class pixels unusable: {exc}")
                continue
            decision, after = perception_gate.replay_decision(fraction, theta, streak, cap)
            if len(image["class_px"]) != len(classes) or sum(image["class_px"]) != image.get("pixels") or image.get("pixels") != image.get("width", 0) * image.get("height", 0):
                problems.append(f"{where}: {name} class pixels {len(image['class_px'])} classes summing {sum(image['class_px'])} against pixels {image.get('pixels')} of {image.get('width')}x{image.get('height')}")
            if fraction != image.get("target_fraction") or decision != image.get("decision"):
                problems.append(f"{where}: {name} replay gives fraction {fraction!r} decision {decision} against recorded {image.get('target_fraction')!r} {image.get('decision')}")
            if name == "acting":
                replayed = after
        if replayed is not None:
            if row.get("streak_after") != replayed:
                problems.append(f"{where}: streak_after {row.get('streak_after')} against the replayed {replayed}")
            streaks[episode] = replayed


def _f5(record: dict, steps: dict, pair_id: str, arm_label: str, block: dict, settings: dict, static: dict, receipt, label: str, problems: list, flown: dict | None = None) -> None:
    """F5: one policy-input row per control step, of each episode's FLOWN steps when the plan stops at the coverage target, with exactly the law's oracle inputs, the inspection flag in equal to INSPECT in the phase column of telemetry row step (the state the inputs were read from; step 0 has no row), the decision in force taken from the latest capture at or before it, the override and the flag that follow from it, and the action telemetry row step+1 records; every row automatic. The ledger is the wrapper's own record: perception_gate.gate_report holds the arm's telemetry to the ungated default's."""
    keys_expected = static.get("input_keys")
    inspect_phase = perception_gate.knob_value("R2P_GATE_INSPECT_PHASE")
    by_episode: dict[int, list[dict]] = {}
    for row in record["captures"]:
        by_episode.setdefault(int(row["episode_id"]), []).append(row)
    for rows in by_episode.values():
        rows.sort(key=lambda item: int(item["control_step"]))
    expected_steps = perception_gate.control_steps(settings, flown)
    seen = [(int(row["episode_id"]), int(row["step"])) for row in record["policy"]]
    if len(seen) != len(set(seen)) or set(seen) != expected_steps:
        problems.append(f"{label}: policy inputs rows {len(seen)} unique {len(set(seen))} against {len(expected_steps)} control steps")
    action_columns = base.ACTION_ROLES
    for row in record["policy"]:
        episode, step = int(row["episode_id"]), int(row["step"])
        where = f"{label} episode {episode} step {step}"
        if keys_expected is not None and row.get("input_keys") != keys_expected:
            problems.append(f"{where}: input keys {row.get('input_keys')} expected {keys_expected}")
        if set((row.get("provenance") or {}).values()) != {PROVENANCE_ORACLE} or sorted(row.get("provenance") or {}) != row.get("input_keys"):
            problems.append(f"{where}: provenance {row.get('provenance')} expected {PROVENANCE_ORACLE!r} for every input key")
        in_force = [capture for capture in by_episode.get(episode, []) if int(capture["control_step"]) <= step]
        latest = in_force[-1] if in_force else None
        decision = None if latest is None else latest["acting"]["decision"]
        evidence = (None, None) if latest is None else (int(latest["control_step"]), latest["acting"]["image_sha256"])
        if row.get("decision") != decision or (row.get("evidence_step"), row.get("evidence_image_sha256")) != evidence:
            problems.append(f"{where}: decision in force {row.get('decision')} from step {row.get('evidence_step')} against the latest capture's {decision} from step {evidence[0]}")
        flags_in = row.get("inspection_enabled_in") or []
        state_row = steps.get((pair_id, arm_label, episode, step))
        if state_row is not None and flags_in != [state_row.get(PHASE_COLUMN) == inspect_phase] * len(flags_in):
            problems.append(f"{where}: inspection flag in {flags_in} against telemetry row {step} phase {state_row.get(PHASE_COLUMN)!r} (INSPECT is {inspect_phase!r})")
        override = [bool(block["enforce"]) and bool(flag) and decision == perception_gate.DWELL for flag in flags_in]
        if row.get("enforce") != block["enforce"] or row.get("override") != override or row.get("inspection_enabled_out") != [flag and not cleared for flag, cleared in zip(flags_in, override)]:
            problems.append(f"{where}: enforce {row.get('enforce')} override {row.get('override')} flag out {row.get('inspection_enabled_out')} against the replayed {override} from flag in {flags_in}")
        telemetry = steps.get((pair_id, arm_label, episode, step + base.FIRST_TELEMETRY_STEP))
        action = row.get("action") or [[]]
        if telemetry is None:
            problems.append(f"{where}: no telemetry row {step + base.FIRST_TELEMETRY_STEP} for this action")
        elif len(action) != 1 or len(action[0]) != len(action_columns) or any(float(value) != float(telemetry[column]) for value, column in zip(action[0], action_columns)) or records._digest_values(action[0]) != telemetry.get("action_digest"):
            problems.append(f"{where}: action {action} against telemetry row {step + base.FIRST_TELEMETRY_STEP} commanded {[telemetry[column] for column in action_columns]} digest {telemetry.get('action_digest')}")
        if telemetry is not None and CONTROL_MODE_COLUMN in telemetry and telemetry[CONTROL_MODE_COLUMN] != base.CONTROL_AUTOMATIC:
            problems.append(f"{where}: telemetry control_mode {telemetry[CONTROL_MODE_COLUMN]!r}, expected {base.CONTROL_AUTOMATIC!r}")
    status = ((receipt or {}).get("control_ownership") or {}).get("status")
    if status != base.CONTROL_AUTOMATIC:
        problems.append(f"{label}: receipt control_ownership {status!r}, expected {base.CONTROL_AUTOMATIC!r}")


def _f6(inputs, block: dict, records_by_arm: dict, names: list[str], problems: list) -> tuple[str, list[str]]:
    """F6: the offline scorer, run on the archived images, gives every ledger image the same image digest, mask digest and class pixels, under the same model, batch size, cuDNN mode and framework versions; not_run while its tables are absent."""
    from r2p_harness import perception
    tables = inputs.root / PERCEPTION_DIR / block["model"]["model_id"] / TABLES_DIR
    frames_path = tables / FRAMES_FILE
    if not frames_path.is_file():
        return "not_run", []
    manifest_path = tables / export.MANIFEST_NAME
    try:
        sealed = perception.read_export_manifest(manifest_path)
    except (OSError, ValueError) as exc:
        problems.append(f"{manifest_path} unreadable: {exc}")
        return "fail", [frames_path.as_posix()]
    for name in (FRAMES_FILE, SIDECAR_FILE):
        if sealed.get(name) != export.sha256_file(tables / name):
            problems.append(f"{tables / name} does not hash to the {sealed.get(name)} its manifest seals")
    sidecar = json.loads((tables / SIDECAR_FILE).read_text(encoding="utf-8"))
    model, key_inputs = sidecar.get("model") or {}, sidecar.get("scoring_key_inputs") or {}
    expected = {"model_id": block["model"]["model_id"], "checkpoint_sha256": block["model"]["checkpoint_sha256"]}
    for key, value in expected.items():
        if model.get(key) != value:
            problems.append(f"sidecar model {key} {model.get(key)!r} expected {value!r}")
    if sidecar.get("batch_size") != block["batch_size"] or key_inputs.get("cudnn_deterministic") is not block["cudnn_deterministic"]:
        problems.append(f"sidecar batch_size {sidecar.get('batch_size')} cudnn_deterministic {key_inputs.get('cudnn_deterministic')} expected {block['batch_size']} {block['cudnn_deterministic']}")
    exported = export.sha256_file(inputs.table_path("frame_records"))
    if key_inputs.get("frame_records_sha256") != exported:
        problems.append(f"sidecar scored frame records {key_inputs.get('frame_records_sha256')}, the export holds {exported}")
    rows = {(row["pair_id"], row["arm"], int(row["episode_id"]), int(row["control_step"]), row["renderer_label"]): row for row in perception_gate.read_csv_rows(frames_path)}
    compared, mismatched = 0, []
    for (pair_id, arm_label), record in records_by_arm.items():
        runtime = base._get_path(record["manifest"] or {}, base.GATE_RUNTIME_PATH, None) or {}
        if runtime.get("frameworks") != sidecar.get("frameworks"):
            problems.append(f"pair {pair_id} arm {arm_label}: gate frameworks {runtime.get('frameworks')} differ from the scorer's {sidecar.get('frameworks')}")
        for row in record["captures"] or []:
            images = [row["acting"]] + ([row["counterfactual"]] if row.get("counterfactual") else [])
            for image in images:
                key = (pair_id, arm_label, int(row["episode_id"]), int(row["control_step"]), perception_gate.SECTION_LABELS[image["stream"]])
                scored = rows.get(key)
                compared += 1
                if scored is None:
                    mismatched.append(f"{key}: no frames.csv row")
                    continue
                pixels = [int(scored[f"px_{name}"]) for name in names]
                if scored["image_sha256"] != image["image_sha256"] or scored["mask_sha256"] != image["mask_sha256"] or pixels != image["class_px"]:
                    mismatched.append(f"{key}: image {scored['image_sha256'][:12]}/{image['image_sha256'][:12]} mask {scored['mask_sha256'][:12]}/{image['mask_sha256'][:12]} pixels equal {pixels == image['class_px']}")
    if mismatched:
        # a mask that differs fails by count; there is no tolerance
        problems.append(f"{len(mismatched)} of {compared} ledger images differ from the offline recompute: " + " | ".join(mismatched[:problems_listed()]))
    print(f"truth_firewall F6 tables={tables} compared={compared} mismatched={len(mismatched)}", flush=True)
    return ("fail" if problems else "pass"), [frames_path.as_posix(), (tables / SIDECAR_FILE).as_posix()]


def pair_trace(inputs, pair: dict, own_found, tolerance: float) -> dict:
    """We trace one gated pair: the first capture whose acting decisions differ (k_d, descriptive), the first step whose overrides differ (k_o), the first telemetry divergence at tolerance 0, plus the one at the configured tolerance when that is not 0, the capture in force at k_o with the attribution read there or at the capture whose decision difference a dwell streak carried to it, and the counts of captures whose decisions differ (all, and before the first telemetry divergence) and of control steps whose overrides differ."""
    cache = inputs.__dict__.setdefault("_gate_traces", {})
    if pair["pair_id"] in cache:
        return cache[pair["pair_id"]]
    plan = inputs.plan
    block = plan[pairs.GATE_KEY]
    arm_a, arm_b = pairs.ARMS
    entries = inputs.arms_of(pair)
    record_a, record_b = (arm_record(inputs, pair, entries[label], own_found) for label in pairs.ARMS)
    trace = {"pair_id": pair["pair_id"], "problems": record_a["problems"] + record_b["problems"], "notes": [], "k_d": None, "k_o": None, "k_o_capture": None, "first_divergence": None, "first_divergence_at_tolerance": None, "tolerance": tolerance, "attribution": None, "decisions_differ": None, "decisions_differ_at_one_state": None, "override_steps_differ": None}
    if record_a["captures"] is None or record_b["captures"] is None or record_a["policy"] is None or record_b["policy"] is None:
        trace["problems"].append(f"pair {pair['pair_id']}: a gate ledger is missing, so no causal trace is possible")
        cache[pair["pair_id"]] = trace
        return trace
    k_d = divergence.first_decision_difference(record_a["captures"], record_b["captures"])
    trace["k_o"] = divergence.first_override_difference(record_a["policy"], record_b["policy"])
    trace["overrides"] = [{(int(row["episode_id"]), int(row["step"])): row["override"] for row in record["policy"]} for record in (record_a, record_b)]
    if k_d is not None:
        trace["k_d"] = {"episode_id": k_d["episode_id"], "control_step": k_d["control_step"], "decisions": k_d["decisions"], "acting_image_sha256": [None if row is None else row["acting"]["image_sha256"] for row in k_d["rows"]], "target_fraction": [None if row is None else row["acting"]["target_fraction"] for row in k_d["rows"]], "theta": block["theta"]}
    paths = [inputs.telemetry_path(entries[label]) for label in pairs.ARMS]
    if all(path is not None for path in paths):
        rows_a, rows_b = (records.read_harness_rows("step_records", path) for path in paths)
        # the explained rule needs every earlier row equal, which only tolerance 0 shows; the configured tolerance is reported beside it
        exact = divergence.compare_steps(rows_a, rows_b, 0.0)
        trace["first_divergence"] = divergence_point(exact)
        if tolerance != 0.0:
            trace["first_divergence_at_tolerance"] = divergence_point(divergence.compare_steps(rows_a, rows_b, tolerance))
    if trace["k_o"] is not None:
        trace["attribution"], trace["k_o_capture"] = attribution_at_override(trace["k_o"], record_a, record_b, block, trace["first_divergence"])
    # how far the two arms disagree, whatever the verdict: a capture before the first telemetry divergence saw one state in both arms (telemetry row k is the state captured at step k)
    first = trace["first_divergence"]
    counts = divergence.decision_difference_counts(record_a["captures"], record_b["captures"], None if first is None else (first["episode_id"], first["step"]))
    trace["decisions_differ"] = {"differ": counts["differ"], "compared": counts["compared"]}
    if all(path is not None for path in paths):
        trace["decisions_differ_at_one_state"] = {"differ": counts["differ_before"], "compared": counts["compared_before"]}
    trace["override_steps_differ"] = divergence.override_difference_count(record_a["policy"], record_b["policy"])
    cache[pair["pair_id"]] = trace
    print(f"pair_trace pair_id={pair['pair_id']} k_d={None if trace['k_d'] is None else (trace['k_d']['episode_id'], trace['k_d']['control_step'])} k_o={None if trace['k_o'] is None else (trace['k_o']['episode_id'], trace['k_o']['step'])} k_o_capture={None if trace['k_o_capture'] is None else trace['k_o_capture']['control_step']} first_divergence_exact={trace['first_divergence']} first_divergence_at_tolerance={trace['first_divergence_at_tolerance']} tolerance={tolerance} attribution={trace['attribution']} arms={arm_a}/{arm_b}", flush=True)
    return trace


def divergence_point(result: dict) -> dict | None:
    """We keep the episode, step and columns of a compare_steps result's first divergence, or None."""
    if not result["divergence_detected"]:
        return None
    return {"episode_id": result["first_divergence_episode_id"], "step": result["first_divergence_step"], "columns": result["differing_columns_at_first"]}


def _capture_fields(rows: list) -> dict:
    """We keep both arms' decision, streak, target fraction and image digest at one capture."""
    return {"decisions": [None if row is None else row["acting"]["decision"] for row in rows], "streak_before": [None if row is None else row["streak_before"] for row in rows], "target_fraction": [None if row is None else row["acting"]["target_fraction"] for row in rows], "acting_image_sha256": [None if row is None else row["acting"]["image_sha256"] for row in rows]}


def attribution_at_override(k_o: dict, record_a: dict, record_b: dict, block: dict, first_divergence: dict | None = None) -> tuple[str, dict | None]:
    """We label the override difference at K_O process_noise whenever both arms act on one stream (one renderer, so nothing but process noise can split them), keeping what the walk below found and, when it stopped, its note; otherwise we label it by the walk."""
    label, info = _walk_to_one_state(k_o, record_a, record_b, block, first_divergence)
    streams = {block["streams"][arm] for arm in pairs.ARMS}
    if len(streams) == 1 and label != "process_noise":
        if info is not None:
            info["note"] = f"both arms act on the {next(iter(streams))} stream; the walk stopped: {info['note']}"
        return "process_noise", info
    return label, info


def _walk_to_one_state(k_o: dict, record_a: dict, record_b: dict, block: dict, first_divergence: dict | None) -> tuple[str, dict | None]:
    """We label the override difference at K_O by the capture in force there (each arm's policy-input evidence_step): when the arms' dwell streaks differ there, a streak carried an earlier decision difference, so we walk back through that episode's captures to the latest one with equal streaks (the root), provided both acting fractions lie on the same side of theta at every capture after the root up to and including the capture in force (the streak alone then made each later decision), and read renderer, process_noise or mixed from both arms' in-process counterfactuals at the root's frozen state; unattributed, with a note, when a k_o policy row is missing, the arms hold different captures at K_O or no capture, the capture in force is missing from one arm's ledger, the decisions in force agree, a capture on the way is missing or differs in both streak and fraction side, no capture of the episode holds equal streaks, the root's decisions agree, the telemetry already differs at or before the root (FIRST_DIVERGENCE) or a counterfactual is missing there."""
    key = (int(k_o["episode_id"]), int(k_o["step"]))
    rows = [next((row for row in record["policy"] if (int(row["episode_id"]), int(row["step"])) == key), None) for record in (record_a, record_b)]
    if None in rows:
        return "unattributed", None
    evidence = [row.get("evidence_step") for row in rows]
    indexes = [{(int(row["episode_id"]), int(row["control_step"])): row for row in record["captures"]} for record in (record_a, record_b)]
    captures = [None if step is None else index.get((key[0], int(step))) for step, index in zip(evidence, indexes)]
    info = {"episode_id": key[0], "control_step": evidence[0] if evidence[0] == evidence[1] else evidence, **_capture_fields(captures), "method": None, "root_capture": None, "carried_through": [], "note": None}
    if evidence[0] != evidence[1]:
        info["note"] = "the arms hold different captures at k_o"
        return "unattributed", info
    if evidence[0] is None:
        info["note"] = "no capture is in force at k_o in either arm"
        return "unattributed", info
    if None in captures:
        info["note"] = f"capture {evidence[0]} in force at k_o is missing from one arm's ledger"
        return "unattributed", info
    if info["decisions"][0] == info["decisions"][1]:
        info["note"] = "equal decisions in force cannot explain the override difference"
        return "unattributed", info
    in_force = int(evidence[0])
    theta = block["theta"]
    steps = sorted({step for index in indexes for episode, step in index if episode == key[0] and step <= in_force}, reverse=True)
    root, carried = None, []
    for step in steps:
        pair_rows = [index.get((key[0], step)) for index in indexes]
        if None in pair_rows:
            info["note"] = f"capture {step} is missing from one arm's ledger"
            return "unattributed", info
        if pair_rows[0]["streak_before"] == pair_rows[1]["streak_before"]:
            root = (step, pair_rows)
            break
        sides = [float(row["acting"]["target_fraction"]) >= theta for row in pair_rows]
        if sides[0] != sides[1]:
            info["note"] = f"streak and fraction side both differ at capture {step}"
            return "unattributed", info
        carried.append(step)
    if root is None:
        info["note"] = "no capture of this episode holds equal streaks"
        return "unattributed", info
    root_step, root_rows = root
    info["root_capture"] = {"control_step": root_step, **_capture_fields(root_rows)}
    info["carried_through"] = sorted(carried)
    info["method"] = "capture_in_force" if root_step == in_force else "streak_carried"
    if root_rows[0]["acting"]["decision"] == root_rows[1]["acting"]["decision"]:
        info["note"] = f"equal decisions at capture {root_step} with equal streaks cannot start the carried difference"
        return "unattributed", info
    if first_divergence is not None and (int(first_divergence["episode_id"]), int(first_divergence["step"])) <= (key[0], root_step):
        # telemetry row k is the state captured at control step k, so a divergence at or before it means two states, not one
        info["note"] = f"the telemetry already differs at {(first_divergence['episode_id'], first_divergence['step'])}, at or before capture {root_step}"
        return "unattributed", info
    label = perception_gate.attribution(dict(zip(pairs.ARMS, root_rows)), block["streams"])
    if label == "unattributed":
        info["note"] = f"a counterfactual is missing at capture {root_step}"
    return label, info


def explained(trace: dict, sha_a: str, sha_b: str, row: dict) -> list[str]:
    """We apply the explained-divergence null to one traced pair, judged on the divergence at tolerance 0: with no divergence the telemetry must hash equal, and an override difference that changed nothing is noted, not failed; with one, there must be an override difference, the first differing row must include an action field and follow an override difference by one step, and that override difference must not precede the first decision difference."""
    pid = trace["pair_id"]
    problems = list(trace["problems"])
    k_o, k_d, first = trace["k_o"], trace["k_d"], trace["first_divergence"]
    if first is None:
        if sha_a != sha_b:
            problems.append(f"pair {pid}: telemetry sha256 {sha_a[:16]}/{sha_b[:16]} differ but no row differs at tolerance 0")
        if row["divergence_detected"] != "false":
            problems.append(f"pair {pid}: divergence.csv reports divergence {row['divergence_detected']} at {row.get('first_divergence_step')} but no row differs at tolerance 0")
        if k_o is not None and not problems:
            trace["notes"].append(f"override difference without effect: overrides first differ at episode {k_o['episode_id']} step {k_o['step']} while the telemetry stays identical")
        return problems
    if k_o is None:
        problems.append(f"pair {pid}: telemetry first differs at episode {first['episode_id']} step {first['step']} in {first['columns']} with no override difference; an unexplained divergence")
        return problems
    before = (first["episode_id"], first["step"] - base.FIRST_TELEMETRY_STEP)
    overrides_a, overrides_b = trace["overrides"]
    if overrides_a.get(before) == overrides_b.get(before):
        problems.append(f"pair {pid}: telemetry first differs at episode {first['episode_id']} step {first['step']} but the overrides at step {before[1]} agree ({overrides_a.get(before)}); the divergence is not explained by the gate")
    if not any(column.startswith(divergence.ACTION_PREFIXES) for column in first["columns"]):
        problems.append(f"pair {pid}: the first differing columns {first['columns']} hold no commanded_ or applied_ column")
    if k_d is None or (k_o["episode_id"], k_o["step"]) < (k_d["episode_id"], k_d["control_step"]):
        problems.append(f"pair {pid}: overrides first differ at {(k_o['episode_id'], k_o['step'])} before any acting decision differs ({None if k_d is None else (k_d['episode_id'], k_d['control_step'])})")
    return problems


def trace_text(trace: dict) -> str:
    """We render one pair's causal trace for the check details."""
    k_d, k_o, first, capture = trace["k_d"], trace["k_o"], trace["first_divergence"], trace.get("k_o_capture")
    decision = "none" if k_d is None else f"({k_d['episode_id']},{k_d['control_step']}) decisions {k_d['decisions']} fractions {k_d['target_fraction']} theta {k_d['theta']} images {[None if sha is None else sha[:12] for sha in k_d['acting_image_sha256']]}"
    override = "none" if k_o is None else f"({k_o['episode_id']},{k_o['step']})"
    in_force = "none" if capture is None else f"({capture['episode_id']},{capture['control_step']}) decisions {capture['decisions']} streaks {capture['streak_before']} fractions {capture['target_fraction']}"
    if capture is not None and capture.get("method"):
        root = capture["root_capture"]
        in_force += f" method {capture['method']} labelled_at ({capture['episode_id']},{root['control_step']}) decisions {root['decisions']} fractions {root['target_fraction']} carried_through {capture['carried_through']}"
    if capture is not None and capture.get("note"):
        in_force += f" note {capture['note']!r}"
    divergence_at = "none" if first is None else f"({first['episode_id']},{first['step']}) {first['columns']}"
    knob = trace.get("first_divergence_at_tolerance")
    at_tolerance = "" if trace.get("tolerance", 0.0) == 0.0 else f" first_divergence_at_tolerance_{trace['tolerance']}={'none' if knob is None else (knob['episode_id'], knob['step'])}"
    notes = f" notes={trace['notes']}" if trace.get("notes") else ""
    return f"pair {trace['pair_id']} k_d={decision} k_o={override} capture_in_force_at_k_o={in_force} attribution={trace['attribution']} first_divergence_exact={divergence_at}{at_tolerance} {disagreement_text(trace)}{notes}"


def disagreement_text(trace: dict) -> str:
    """We render a traced pair's disagreement counts: captures whose decisions differ, those at one state, and control steps whose overrides differ."""
    def ratio(entry):
        return "unknown" if entry is None else f"{entry['differ']}/{entry['compared']}"
    return f"decisions_differ={ratio(trace.get('decisions_differ'))} at_one_state={ratio(trace.get('decisions_differ_at_one_state'))} override_steps_differ={ratio(trace.get('override_steps_differ'))}"
