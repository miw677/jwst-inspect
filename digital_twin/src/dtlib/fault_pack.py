"""Assemble the G1-24 fault pack from G1-12S variant runs and G1-24 episode runs: run resolution, strict visual labels taken only from measured captures, the frozen sample budget against what the runs achieved, and a scan for private paths in anything published."""

from __future__ import annotations

import hashlib
import json
import math
import re
from collections import Counter
from pathlib import Path
from typing import Any

VISUAL_STATES = ("visible", "marginal", "occluded", "below_resolution", "unresolved", "out_of_frame")
DECLARED = {"closeup": "visible", "occlusion_control": "occluded", "below_resolution": "below_resolution"}
PRIVATE = re.compile(r"/(?:data/scratch2?|home)/[A-Za-z0-9_.-]+")
FOOTPRINT_MASK = re.compile(r"^(?P<anomaly_key>A\d+)__(?P<footprint>[a-z0-9_]+)__(?P<preset>[a-z0-9_]+)__(?P<view>[A-Za-z0-9_]+)__damage_mask\.npy$")
# a camera-model exposure variant of a render: sensor/<stop>/<the render's mask stem>__<stop>__damage_mask.npy
SENSOR_MASK = re.compile(r"^sensor/(?P<stop>[^/]+)/(?P<anomaly_key>A\d+)__(?P<footprint>[a-z0-9_]+)__(?P<preset>[a-z0-9_]+)__(?P<view>[A-Za-z0-9_]+)__(?P=stop)__damage_mask\.npy$")


def repeat_marks(masks: list[dict[str, Any]], run_of_stage: dict[str, str], verdicts: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Mask rows with the release's repeat verdict for their damage footprint in their capture: the folded status, whether it is marginal, and whether the mask may count as an image-only positive or negative.

    A stage whose run the release folded across repeat renders must find a verdict for every one of its footprint masks; a stage the release did not repeat keeps an empty verdict.
    The release folds renders, not their exposure variants: a sensor-variant mask carries its render's verdict as its base status, leaves image-only use when that render is marginal, and records no repeat status of its own.
    """
    by_run: dict[str, dict[tuple[str, str, str], dict[str, Any]]] = {}
    for row in verdicts:
        primary = json.loads(row["repeat_attempts"])[0]
        by_run.setdefault(primary, {})[(row["anomaly_key"], row["capture"], row["footprint"])] = row
    out, missing = [], []
    for mask in masks:
        folded = by_run.get(run_of_stage.get(mask["stage"], ""))
        mark = {"repeat_scene": None, "repeat_status": None, "repeat_base_status": None, "marginal": False, "marginal_reason": None, "image_only_eligible": True}
        if folded is not None:
            name = FOOTPRINT_MASK.match(mask["mask"])
            variant = None if name else SENSOR_MASK.match(mask["mask"])
            parsed = name or variant
            verdict = folded.get((parsed["anomaly_key"], f"{parsed['preset']}/{parsed['view']}", parsed["footprint"])) if parsed else None
            if verdict is None:
                missing.append(mask["mask"])
            else:
                marginal = verdict["status"] == "marginal"
                reason = verdict.get("marginal_reason") or None
                mark = {"repeat_scene": verdict["scene"], "repeat_status": None if variant else verdict["status"], "repeat_base_status": verdict["status"], "marginal": marginal,
                        "marginal_reason": (f"exposure variant {variant['stop']} of a marginal render: {reason}" if variant and marginal else reason), "image_only_eligible": not marginal}
        out.append({**mask, **mark})
    if missing:
        raise ValueError(f"{len(missing)} footprint masks of a repeated scene have no repeat verdict in the release, first: {missing[:5]}")
    return out


def sha256_file(path: Path) -> str:
    """Streamed digest of one artifact."""
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def write_json_atomic(path: Path, payload: Any) -> None:
    """Write one JSON document through a temporary file."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(payload, indent=2, default=str) + "\n", encoding="utf-8")
    temporary.replace(path)


def rebase_capture_close_receipt(receipt_path: Path, output_root: Path) -> dict[str, Any]:
    """Rebase a capture close receipt's pinned report reference into packaged outputs."""
    receipt_path = Path(receipt_path)
    output_root = Path(output_root).resolve()
    if receipt_path.name != "capture_report.close.json":
        raise ValueError(f"not a capture close receipt: {receipt_path}")
    receipt = json.loads(receipt_path.read_text(encoding="utf-8"))
    if not isinstance(receipt, dict):
        raise ValueError(f"capture close receipt must be a JSON object: {receipt_path}")
    report_value = receipt.get("report")
    if not isinstance(report_value, str) or not report_value:
        raise ValueError(f"capture close receipt has no report path: {receipt_path}")
    report_path = Path(report_value)
    if not report_path.is_absolute():
        report_path = output_root / report_path
    report_path = report_path.resolve()
    try:
        relative_report = report_path.relative_to(output_root)
    except ValueError as exc:
        raise ValueError(f"capture report escapes the packaged outputs: {report_path}") from exc
    if not report_path.is_file():
        raise FileNotFoundError(f"capture close receipt report is absent: {report_path}")
    expected = receipt.get("report_sha256")
    if not isinstance(expected, str) or not re.fullmatch(r"[0-9a-f]{64}", expected):
        raise ValueError(f"capture close receipt has no valid report digest: {receipt_path}")
    if sha256_file(report_path) != expected:
        raise ValueError(f"capture close receipt report digest mismatch: {report_path}")
    receipt["report"] = relative_report.as_posix()
    return receipt


def rebase_fault_plan_units(plan_path: Path, output_root: Path) -> str:
    """Rebase each temporal plan command path relative to its packaged output root."""
    plan_path = Path(plan_path)
    output_root = Path(output_root).resolve()
    rows = []
    for line_number, line in enumerate(plan_path.read_text(encoding="utf-8").splitlines(), start=1):
        if not line.strip():
            raise ValueError(f"temporal plan contains a blank row at line {line_number}: {plan_path}")
        unit = json.loads(line)
        if not isinstance(unit, dict):
            raise ValueError(f"temporal plan row {line_number} must be a JSON object: {plan_path}")
        command_value = unit.get("command_path")
        if command_value is None and unit.get("kind") == "healthy":
            rows.append(json.dumps(unit))
            continue
        if not isinstance(command_value, str) or not command_value:
            raise ValueError(f"temporal plan row {line_number} has no command path: {plan_path}")
        command_path = Path(command_value)
        if not command_path.is_absolute():
            command_path = output_root / command_path
        command_path = command_path.resolve()
        try:
            relative_command = command_path.relative_to(output_root)
        except ValueError as exc:
            raise ValueError(f"temporal plan command escapes the packaged outputs: {command_path}") from exc
        if not command_path.is_file():
            raise FileNotFoundError(f"temporal plan command is absent: {command_path}")
        unit["command_path"] = relative_command.as_posix()
        rows.append(json.dumps(unit))
    if not rows:
        raise ValueError(f"temporal plan is empty: {plan_path}")
    return "\n".join(rows) + "\n"


def rebase_temporal_run_summary(summary_path: Path, output_root: Path) -> dict[str, Any]:
    """Replace attempt-local paths in a temporal summary with portable references."""
    summary_path = Path(summary_path)
    output_root = Path(output_root).resolve()
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    if not isinstance(summary, dict):
        raise ValueError(f"temporal run summary must be a JSON object: {summary_path}")

    attempt_value = summary.get("attempt")
    if not isinstance(attempt_value, str) or not attempt_value:
        raise ValueError(f"temporal run summary has no attempt path: {summary_path}")
    attempt_path = Path(attempt_value)
    if not attempt_path.is_absolute():
        attempt_path = output_root.parent / attempt_path
    attempt_path = attempt_path.resolve()
    if attempt_path != output_root.parent:
        raise ValueError(f"temporal run summary attempt does not match its output root: {attempt_path}")
    summary.pop("attempt")
    summary["attempt_id"] = attempt_path.name

    for field in ("episodes_index", "detection_summary"):
        value = summary.get(field)
        if not isinstance(value, str) or not value:
            raise ValueError(f"temporal run summary has no {field} path: {summary_path}")
        artifact_path = Path(value)
        if not artifact_path.is_absolute():
            artifact_path = output_root / artifact_path
        artifact_path = artifact_path.resolve()
        try:
            relative_path = artifact_path.relative_to(output_root)
        except ValueError as exc:
            raise ValueError(f"temporal run summary {field} escapes the packaged outputs: {artifact_path}") from exc
        if not artifact_path.is_file():
            raise FileNotFoundError(f"temporal run summary {field} is absent: {artifact_path}")
        summary[field] = relative_path.as_posix()
    return summary


def resolve_run(attempt_root: Path, records_root: Path, study: str) -> dict[str, Any]:
    """The copy of a run the pack reads: its sealed record when the seal exists, else the working attempt, with the sealed path it will carry either way."""
    attempt_root = Path(attempt_root)
    sealed = Path(records_root) / "runs" / study / attempt_root.name
    if (sealed / "seal.json").is_file():
        return {"run_id": attempt_root.name, "root": sealed / "attempt", "sealed": True, "sealed_record": str(sealed)}
    if not (attempt_root / "attempt.json").is_file():
        raise FileNotFoundError(f"{attempt_root} is neither a sealed record nor an allocated attempt")
    return {"run_id": attempt_root.name, "root": attempt_root, "sealed": False, "sealed_record": str(sealed)}


def buffer_root(run: dict[str, Any], renders: str, records_root: Path, study: str, snapshots: list[str]) -> Path:
    """Where a stage's render buffers live: the first sealed `<run>__buffers` snapshot that carries them, else the run's own renders folder when it holds npy files; a sealed record may keep a few npy files, never the full set."""
    looked = []
    for snapshot in snapshots:
        sealed = Path(records_root) / "runs" / study / snapshot / f"{run['run_id']}__buffers"
        candidate = sealed / "directory" / "outputs" / renders
        looked.append(str(candidate))
        if (sealed / "seal.json").is_file() and candidate.is_dir():
            return candidate
    own = Path(run["root"]) / "outputs" / renders
    looked.append(str(own))
    if own.is_dir() and next(own.rglob("*.npy"), None) is not None:
        return own
    raise FileNotFoundError(f"no render buffers for {run['run_id']}: looked in {looked}; seal them as a directory snapshot named {run['run_id']}__buffers and name its folder in DT_FAULT_PACK_BUFFER_RECORDS")


def visual_label(sample: dict[str, Any]) -> dict[str, Any]:
    """The pack label of one matched pair, taken only from the pair's own measurement: below resolution outranks every other state, occluded is kept, only a visible pair is an observable positive, and a marginal pair is neither an image-only positive nor an image-only negative."""
    detection = sample["detectability"]
    status = detection.get("status")
    if status not in VISUAL_STATES:
        raise ValueError(f"pair {sample.get('id')} carries unknown visibility status {status!r}")
    footprint, threshold = detection.get("projected_footprint_px"), detection.get("resolvable_threshold_px")
    if footprint is None or threshold is None:
        raise ValueError(f"pair {sample.get('id')} carries no projected footprint or resolvable threshold")
    if float(footprint) < float(threshold) and status not in ("below_resolution", "out_of_frame"):
        raise ValueError(f"pair {sample.get('id')} projects {footprint:.3g} px under the {threshold} px threshold but is labelled {status}; below resolution must win")
    if status == "visible" and not (int(detection.get("contrast_pixels") or 0) > 0 and int(detection.get("damage_pixels") or 0) > 0):
        raise ValueError(f"pair {sample.get('id')} is labelled visible without damage and contrast pixels")
    purpose = sample.get("purpose")
    declared = DECLARED.get(purpose)
    return {"status": status, "label": f"damaged_{status}", "observable_positive": status == "visible", "image_only_eligible": status != "marginal", "declared_state": declared,
            "as_declared": None if declared is None else status == declared}


def budget_report(registry: dict[str, Any], achieved: dict[str, dict[str, dict[str, int]]]) -> dict[str, Any]:
    """The frozen budget of one target beside what its runs achieved per family and band, with every short cell named."""
    budget = registry["sample_budget"]
    if budget.get("status") != "frozen":
        raise ValueError(f"{registry['target']} sample budget is {budget.get('status')}, not frozen")
    bands = list(registry["severity_bands"])
    pairs = list(budget["visual"]["matched_pairs_per_variant"])
    need = {"visual": int(budget["visual"]["variants_per_cell"]["value"]) * len(pairs), "temporal": int(budget["temporal"]["episodes_per_cell"]["value"])}
    cells, short = [], []
    for group in ("visual", "temporal"):
        for family_id, family in registry["families"][group].items():
            for band in (bands if group == "visual" else list(family["bands"])):
                have = int(achieved.get(group, {}).get(family_id, {}).get(band, 0))
                row = {"group": group, "family": family_id, "severity": band, "frozen": need[group], "achieved": have, "met": have >= need[group]}
                cells.append(row)
                if not row["met"]:
                    short.append(row)
    return {"target": registry["target"], "status": budget["status"], "frozen_by": budget["frozen_by"], "basis": budget["evaluation_minimum_per_cell"],
            "visual_pairs_per_variant": pairs, "cells": cells, "short_cells": short, "all_met": not short}


def temporal_coverage(registry: dict[str, Any], temporal_rows: list[dict[str, Any]]) -> dict[str, Any]:
    """Temporal cells of the frozen budget: faulted episodes per family and band, one healthy control per episode, and matched start indices."""
    budget = registry.get("sample_budget", {})
    cells = []
    temporal_need = int(budget["temporal"]["episodes_per_cell"]["value"])
    temporal_horizon = float(budget["temporal"]["horizon_s"]["value"])
    expected_temporal = set(registry["families"]["temporal"])
    healthy_by_target: Counter[int] = Counter()
    healthy_rows: dict[int, dict[str, Any]] = {}
    faulted_rows: list[dict[str, Any]] = []
    faulted_cells: dict[tuple[str, str], set[int]] = {}
    seen_faults: set[tuple[str, str, int]] = set()
    for row in temporal_rows:
        if row.get("target") != registry["target"]:
            continue
        try:
            episode_start = float(row["start_et"])
            episode_end = float(row["end_et"])
        except (KeyError, TypeError, ValueError) as exc:
            raise ValueError(f"temporal episode {row.get('unit_id')} has invalid start/end epochs") from exc
        if not all(math.isfinite(value) for value in (episode_start, episode_end)) or episode_end - episode_start < temporal_horizon - 1e-6:
            raise ValueError(f"temporal episode {row.get('unit_id')} does not cover the frozen {temporal_horizon}-second horizon")
        if row.get("kind") == "healthy":
            if row.get("start_index") is None:
                raise ValueError(f"healthy temporal control {row.get('unit_id')} has no start index")
            healthy_by_target[row.get("episode")] += 1
            healthy_rows[row.get("episode")] = row
        elif row.get("kind") == "faulted":
            key = (row.get("family"), row.get("severity"))
            try:
                episode = int(row["episode"])
            except (KeyError, TypeError, ValueError) as exc:
                raise ValueError(f"faulted temporal row has no valid episode: {row.get('unit_id')}") from exc
            if key[0] not in expected_temporal:
                raise ValueError(f"unexpected temporal family {key[0]!r}")
            if key[1] not in registry["families"]["temporal"][key[0]]["bands"]:
                raise ValueError(f"unexpected severity {key[1]!r} for {key[0]}")
            if row.get("start_index") is None:
                raise ValueError(f"faulted temporal episode {row.get('unit_id')} has no start index")
            if not row.get("record") or not row.get("inertial_parquet") or not row.get("state_parquet") or not row.get("command"):
                raise ValueError(f"faulted temporal row {row.get('unit_id')} is missing truth, streams, or command")
            cell_episode = (key[0], key[1], episode)
            if cell_episode in seen_faults:
                raise ValueError(f"duplicate faulted temporal episode {cell_episode}")
            seen_faults.add(cell_episode)
            faulted_rows.append(row)
            faulted_cells.setdefault(key, set()).add(episode)
        else:
            raise ValueError(f"temporal row has unknown kind {row.get('kind')!r}")

    for family_id, family in registry["families"]["temporal"].items():
        for severity in family["bands"]:
            episodes = faulted_cells.get((family_id, severity), set())
            missing_controls = sorted(episode for episode in episodes if healthy_by_target[episode] != 1)
            cells.append({"group": "temporal", "family": family_id, "severity": severity, "frozen": temporal_need,
                          "achieved": len(episodes), "met": len(episodes) >= temporal_need,
                          "healthy_controls": len(episodes) - len(missing_controls), "missing_controls": missing_controls})

    short = [row for row in cells if not row["met"]]
    missing_control_cells = [row for row in cells if row["missing_controls"]]
    pair_mismatches = []
    for row in faulted_rows:
        control = healthy_rows.get(row.get("episode"))
        if healthy_by_target[row.get("episode")] == 1 and control is not None and control.get("start_index") != row.get("start_index"):
            pair_mismatches.append({"unit_id": row.get("unit_id"), "episode": row.get("episode"),
                                    "faulted_start_index": row.get("start_index"), "healthy_start_index": control.get("start_index")})
    return {"cells": cells, "short_cells": short, "cells_missing_healthy_controls": missing_control_cells, "counterfactual_pair_mismatches": pair_mismatches,
            "all_met": not short and not missing_control_cells and not pair_mismatches}


def core_coverage_report(
    registry: dict[str, Any], visual_handoffs: dict[str, dict[str, Any]], temporal_rows: list[dict[str, Any]],
) -> dict[str, Any]:
    """Fail closed unless the v2 registry's complete visual and temporal core is present."""
    budget = registry.get("sample_budget", {})
    if budget.get("status") != "frozen":
        raise ValueError("the core pack requires a frozen sample budget")
    bands = list(registry.get("severity_bands", {}))
    if set(visual_handoffs) != set(bands):
        raise ValueError(f"visual attempts must cover exactly {bands}; received {sorted(visual_handoffs)}")
    if registry.get("no_fault", {}).get("truth", {}).get("fault_present") is not False:
        raise ValueError("the registry must declare an explicit no_fault state")

    required_purposes = tuple(budget["visual"]["matched_pairs_per_variant"])
    visual_need = int(budget["visual"]["variants_per_cell"]["value"]) * len(required_purposes)
    cells = []
    for severity, handoff in visual_handoffs.items():
        if handoff.get("schema") != "g1_12s_group2_handoff_v2":
            raise ValueError(f"{severity} visual handoff has an unsupported schema")
        if handoff.get("target") != registry["target"] or handoff.get("severity") != severity:
            raise ValueError(f"{severity} visual handoff target/severity does not match the registry")
        samples = list(handoff.get("samples", {}).values())
        expected_families = set(registry["families"]["visual"])
        observed_families = {row.get("family") for row in samples}
        if observed_families != expected_families:
            raise ValueError(f"{severity} handoff families differ from the registry: {sorted(observed_families)}")
        if handoff.get("missing_controls"):
            raise ValueError(f"{severity} handoff reports missing controls: {handoff['missing_controls']}")
        for family_id in registry["families"]["visual"]:
            family_samples = [row for row in samples if row.get("family") == family_id]
            for purpose in required_purposes:
                matches = [row for row in family_samples if row.get("purpose") == purpose]
                if len(matches) != 1:
                    raise ValueError(f"{family_id}/{severity} needs one {purpose} pair, found {len(matches)}")
                sample = matches[0]
                if sample.get("physical_damage_present") is not True:
                    raise ValueError(f"{sample.get('id')} does not declare physical damage")
                if not sample.get("healthy_view") or not sample.get("damaged_view") or not sample.get("truth_record"):
                    raise ValueError(f"{sample.get('id')} is missing its matched views or truth record")
                label = visual_label(sample)
                if purpose in ("occlusion_control", "below_resolution") and label["as_declared"] is not True:
                    raise ValueError(f"{sample.get('id')} is labelled {label['status']}, not the declared {purpose} state")
            count = sum(sum(row.get("family") == family_id and row.get("purpose") == purpose for row in samples)
                        for purpose in required_purposes)
            cells.append({"group": "visual", "family": family_id, "severity": severity, "frozen": visual_need,
                          "achieved": count, "met": count >= visual_need})

    temporal = temporal_coverage(registry, temporal_rows)
    cells += temporal["cells"]
    short = [row for row in cells if not row["met"]]
    missing_control_cells, pair_mismatches = temporal["cells_missing_healthy_controls"], temporal["counterfactual_pair_mismatches"]
    return {"target": registry["target"], "registry_status": registry.get("status"),
            "status": "complete" if not short and not missing_control_cells and not pair_mismatches else "incomplete",
            "explicit_no_fault": True, "visual_pairs_per_variant": list(required_purposes), "cells": cells,
            "short_cells": short, "cells_missing_healthy_controls": missing_control_cells, "counterfactual_pair_mismatches": pair_mismatches,
            "visual_handoffs": {severity: {"samples": len(handoff["samples"]), "missing_controls": handoff.get("missing_controls", [])}
                                for severity, handoff in visual_handoffs.items()},
            "all_met": not short and not missing_control_cells and not pair_mismatches}


def visual_core_coverage(registry: dict[str, Any], handoff: dict[str, Any]) -> dict[str, Any]:
    """Visual cells of a registry v3 core: every filled cell carries all matched purposes with its controls labelled as declared, and every visual family is filled or named as a gap."""
    if handoff.get("schema") != "g1_24_core_visual_handoff_v3" or handoff.get("target") != registry["target"]:
        raise ValueError(f"unsupported visual handoff {handoff.get('schema')} for {handoff.get('target')}")
    if handoff.get("truth_is_supervision_only") is not True:
        raise ValueError("the visual handoff must keep truth supervision-only")
    purposes = tuple(registry["sample_budget"]["visual"]["matched_pairs_per_variant"])
    declared = {"occlusion_control": {"damaged_occluded"}, "below_resolution": {"damaged_below_resolution", "damaged_detected_unresolved"}}
    samples = list(handoff.get("samples", {}).values())
    cells, problems = [], []
    for family, cell in sorted({(row["family"], row["cell"]) for row in samples}):
        rows = [row for row in samples if row["family"] == family and row["cell"] == cell]
        for purpose in purposes:
            matches = [row for row in rows if row.get("purpose") == purpose]
            if len(matches) != 1:
                problems.append(f"{family}/{cell} needs one {purpose} pair, found {len(matches)}")
                continue
            row = matches[0]
            if row.get("physical_damage_present") is not True or not row.get("healthy_view") or not row.get("damaged_view") or not row.get("truth_record"):
                problems.append(f"{family}/{cell}/{purpose} is missing damage, matched views or truth")
            if purpose in declared and row.get("label") not in declared[purpose]:
                problems.append(f"{family}/{cell}/{purpose} is labelled {row.get('label')}, not {sorted(declared[purpose])}")
        cells.append({"group": "visual", "family": family, "severity": cell, "frozen": len(purposes), "achieved": sum(row.get("purpose") in purposes for row in rows),
                      "met": all(any(row.get("purpose") == p for row in rows) for p in purposes)})
    gaps = handoff.get("gaps", [])
    for family in registry["families"]["visual"]:
        if not any(c["family"] == family for c in cells) and not any(g.get("family") == family and g.get("reason") for g in gaps):
            problems.append(f"visual family {family} has neither a filled cell nor a named gap")
    return {"cells": cells, "gaps": gaps, "problems": problems, "all_met": not problems and all(c["met"] for c in cells)}


def validate_temporal_command(registry: dict[str, Any], command: dict[str, Any]) -> dict[str, Any]:
    """Verify a generated temporal command against its registered causal parameter and timing bands."""
    family_id = command.get("family")
    family = registry.get("families", {}).get("temporal", {}).get(family_id)
    if family is None:
        raise ValueError(f"unknown temporal command family {family_id!r}")
    severity = command.get("severity")
    bands = family.get("bands", {})
    if severity not in bands:
        raise ValueError(f"unknown temporal severity {severity!r} for {family_id}")
    if command.get("kind") != family.get("kind") or command.get("channel") != family.get("channel"):
        raise ValueError(f"{family_id}/{severity} command kind or channel disagrees with the registry")
    if command.get("truth_access") != registry.get("truth_access", {}).get("register_field"):
        raise ValueError(f"{family_id}/{severity} command does not identify the registered supervision-only truth field")

    parameter = family["parameter"]["name"]
    try:
        value = float(command[parameter])
        horizon = float(command["horizon_s"])
        onset = float(command["onset_s"])
        duration = float(command["duration_s"])
        lower, upper = float(bands[severity]["min"]), float(bands[severity]["max"])
    except (KeyError, TypeError, ValueError) as exc:
        raise ValueError(f"{family_id}/{severity} command omits a numeric parameter or timing field") from exc
    if not all(math.isfinite(number) for number in (value, horizon, onset, duration, lower, upper)):
        raise ValueError(f"{family_id}/{severity} command contains a non-finite value")
    if not lower <= value <= upper:
        raise ValueError(f"{family_id}/{severity} parameter {parameter}={value} is outside [{lower}, {upper}]")
    if horizon <= 0 or onset < 0 or duration <= 0 or onset + duration > horizon:
        raise ValueError(f"{family_id}/{severity} command window is outside its positive horizon")
    for name, actual, fraction in (("onset", onset, family["onset"]), ("duration", duration, family["duration"])):
        lower_time = float(fraction["min_fraction"]) * horizon
        upper_time = float(fraction["max_fraction"]) * horizon
        if not lower_time - 1e-9 <= actual <= upper_time + 1e-9:
            raise ValueError(f"{family_id}/{severity} {name} {actual} s is outside [{lower_time}, {upper_time}] s")

    if family_id == "attitude_estimate_bias":
        axis = command.get("axis")
        mode = command.get("mode")
        if mode not in {"bias", "dropout"} or not isinstance(axis, list) or len(axis) != 3:
            raise ValueError(f"{family_id}/{severity} command has invalid mode or rotation axis")
        try:
            norm = math.sqrt(sum(float(component) ** 2 for component in axis))
        except (TypeError, ValueError) as exc:
            raise ValueError(f"{family_id}/{severity} command has a non-numeric rotation axis") from exc
        if not math.isfinite(norm) or not math.isclose(norm, 1.0, rel_tol=0.0, abs_tol=1e-6):
            raise ValueError(f"{family_id}/{severity} rotation axis is not a unit vector")

    return {"family": family_id, "severity": severity, "parameter": parameter, "value": value,
            "band_min": lower, "band_max": upper, "onset_s": onset, "duration_s": duration,
            "horizon_s": horizon, "channel": family["channel"], "causal_check": "parameter_and_window_within_registered_bounds"}


def private_paths(text: str) -> list[str]:
    """Every private scratch or home path named in a text, the paths a publication refuses."""
    return sorted(set(PRIVATE.findall(text)))
