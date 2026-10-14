"""U3 stable adapter contract: pinned adapter API, minimal inspection report schema and integration receipt.

The adapter is `group2_adapter.py`, the boundary where a Group 2 perception prediction becomes a Group 3 policy
observation. This module pins its public surface to ADAPTER_API_VERSION, defines the minimal per-episode report a
consumer receives, and writes or re-checks a receipt for one round trip through both. Contract guide:
`U3_ADAPTER_CONTRACT.md` beside this file.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import importlib
import inspect
import json
import math
from pathlib import Path
import subprocess
import sys
from typing import Any

import numpy as np

from autonomous.environment import definitions
from autonomous.environment.definitions import FreeFlyerConfig, TargetRelativeState
from autonomous.evaluation.recorder import EPISODE_CSV_COLUMNS, EPISODE_METRICS_SCHEMA_VERSION
from interface.group2 import group2_adapter, group2_reader


# ========================================================================================================
# VERSIONS: ADAPTER API, REPORT SCHEMA AND RECEIPT
# ========================================================================================================
# A change to anything in adapter_api_surface() needs a new ADAPTER_API_VERSION and a new pin in API_PIN_PATH.
ADAPTER_API_VERSION = "group3-perception-adapter-api-v1"
REPORT_SCHEMA_VERSION = "group3-inspection-report-v1"
RECEIPT_SCHEMA_VERSION = "group3-u3-integration-receipt-v1"

API_PIN_PATH = Path(__file__).with_name("u3_adapter_api.json")
REPORT_SCHEMA_PATH = Path(__file__).with_name("u3_report_schema.json")

# Adapter entry points and constants a consumer may rely on, by module attribute path.
ADAPTER_CALLABLES = (
    ("interface.group2.group2_adapter", "PerceptionStateEstimate.from_mapping"),
    ("interface.group2.group2_adapter", "PerceptionStateEstimate.to_policy_observation"),
    ("interface.group2.group2_adapter", "prediction_to_policy_observation"),
    ("interface.group2.group2_adapter", "predict_frame_states"),
    ("interface.group2.group2_adapter", "copy_inspector_state"),
    ("interface.group2.group2_adapter", "serialize_inspector_state"),
    ("interface.group2.group2_reader", "Group2FrameBundle.model_input"),
)
ADAPTER_CONSTANTS = (
    ("interface.group2.group2_adapter", "PERCEPTION_STATE_SCHEMA_VERSION"),
    ("interface.group2.group2_adapter", "STATE_COMPONENT_SIZES"),
    ("interface.group2.group2_reader", "SUPPORTED_RENDERERS"),
    ("autonomous.environment.definitions", "OBSERVATION_VERSION"),
    ("autonomous.environment.definitions", "OBSERVATION_SIZE"),
    ("autonomous.environment.definitions", "ACTION_SIZE"),
)
OBSERVATION_LAYOUT_NAMES = (
    "OBS_POSITION", "OBS_QUATERNION", "OBS_LINEAR_VELOCITY", "OBS_ANGULAR_VELOCITY", "OBS_STANDOFF_ERROR",
    "OBS_COVERAGE", "OBS_SPEED", "OBS_RANGE", "OBS_ABORT_REQUESTED",
)

# The prediction record the adapter accepts: (field, type, unit or fixed value).
PREDICTION_FIELDS = (
    ("schema_version", "str", group2_adapter.PERCEPTION_STATE_SCHEMA_VERSION),
    ("coordinate_frame", "str", "target"),
    ("units", "str", "m-rad-s"),
    ("quaternion_order", "str", "xyzw"),
    ("frame_id", "int", "non-negative"),
    ("renderer", "str", "realtime | pathtraced"),
    ("confidence", "float", "0..1"),
    ("position_target_m", "float[3]", "m"),
    ("quaternion_target_xyzw", "float[4]", "unit quaternion"),
    ("linear_velocity_target_mps", "float[3]", "m/s"),
    ("angular_velocity_target_radps", "float[3]", "rad/s"),
)


# ========================================================================================================
# REPORT SCHEMA: THE FIELDS A CONSUMER MUST RECEIVE PER EPISODE
# ========================================================================================================
# (field, type, unit, meaning). Header fields come from the caller; episode fields from episodes.csv by name.
REPORT_HEADER_FIELDS = (
    ("report_schema", "str", "", "REPORT_SCHEMA_VERSION of this record"),
    ("adapter_api_version", "str", "", "ADAPTER_API_VERSION the producing code was pinned to"),
    ("observation_version", "str", "", "policy observation contract the flight used"),
    ("episode_schema", "str", "", "episodes.csv schema the episode fields were read from"),
    ("scene", "str", "", "scene identity the flight resolved (for example jwst, simple)"),
    ("policy", "str", "", "policy that flew the episode (for example scripted, bc, ppo)"),
    ("render_condition", "str", "", "rendering condition of the run (for example rasterized, path_traced, none)"),
)
REPORT_EPISODE_FIELDS = (
    ("episode_id", "int", "", "episode index within the run"),
    ("seed", "int", "", "episode seed"),
    ("steps", "int", "step", "control steps flown"),
    ("duration_s", "float", "s", "simulated episode duration"),
    ("episode_status", "str", "", "recorder status (completed, interrupted, ...)"),
    ("termination_reason", "str", "", "why the episode ended"),
    ("task_success", "bool", "", "mission success flag"),
    ("final_coverage", "float", "fraction 0..1", "inspected surface fraction at the end"),
    ("time_to_coverage_target_s", "float|nan", "s", "time to reach the coverage target; nan if never reached"),
    ("min_range_m", "float", "m", "closest approach to the target origin"),
    ("standoff_mae_m", "float", "m", "mean absolute standoff error"),
    ("max_speed_mps", "float", "m/s", "peak linear speed"),
    ("max_angular_speed_radps", "float", "rad/s", "peak angular speed"),
    ("path_length_m", "float", "m", "flown path length"),
    ("translation_effort_ns", "float", "N*s", "translation impulse (effort, not propellant mass)"),
    ("abort_injected", "bool", "", "an abort was injected this episode"),
    ("abort_success", "bool", "", "the injected abort completed; false when none was injected"),
    ("abort_response_time_s", "float|nan", "s", "abort response time; nan when no abort was injected"),
    ("keepout_violation_count", "int", "count", "steps inside the keep-out zone"),
    ("corridor_violation_count", "int", "count", "steps outside the approach corridor"),
    ("velocity_violation_count", "int", "count", "steps above the velocity limit"),
    ("collision_count", "int", "count", "collisions detected"),
    ("safety_failed", "bool", "", "any safety failure in the episode"),
)


def report_schema() -> dict[str, Any]:
    """Return the report schema document; REPORT_SCHEMA_PATH holds the same content as JSON."""
    def rows(fields):
        return [{"name": n, "type": t, "unit": u, "meaning": m} for n, t, u, m in fields]

    return {
        "schema": REPORT_SCHEMA_VERSION,
        "adapter_api_version": ADAPTER_API_VERSION,
        "source_episode_schema": EPISODE_METRICS_SCHEMA_VERSION,
        "header_fields": rows(REPORT_HEADER_FIELDS),
        "episode_fields": rows(REPORT_EPISODE_FIELDS),
    }


# ========================================================================================================
# API SURFACE AND FINGERPRINT
# ========================================================================================================
def _resolve(module_name: str, path: str) -> Any:
    """Import a module and follow a dotted attribute path inside it."""
    value = importlib.import_module(module_name)
    for part in path.split("."):
        value = getattr(value, part)
    return value


def _constant_text(value: Any) -> str:
    """Render a constant deterministically (sets are sorted)."""
    if isinstance(value, (set, frozenset)):
        return repr(sorted(value))
    return repr(value)


def adapter_api_surface() -> dict[str, str]:
    """Return {qualified name: signature or value} for every pinned adapter entry point and constant."""
    surface = {}
    for module_name, path in ADAPTER_CALLABLES:
        surface[f"{module_name}.{path}"] = str(inspect.signature(_resolve(module_name, path)))
    for module_name, path in ADAPTER_CONSTANTS:
        surface[f"{module_name}.{path}"] = _constant_text(_resolve(module_name, path))
    for name in OBSERVATION_LAYOUT_NAMES:
        surface[f"autonomous.environment.definitions.{name}"] = _constant_text(getattr(definitions, name))
    surface["u3_contract.PREDICTION_FIELDS"] = _constant_text(PREDICTION_FIELDS)
    return surface


def adapter_api_sha256(surface: dict[str, str] | None = None) -> str:
    """Hash the API surface as sorted canonical JSON."""
    surface = adapter_api_surface() if surface is None else surface
    text = json.dumps(surface, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def read_api_pins(path: Path = API_PIN_PATH) -> dict[str, Any]:
    """Read the version -> {sha256, surface} pin table."""
    return json.loads(path.read_text(encoding="utf-8"))


def api_drift(path: Path = API_PIN_PATH) -> list[str]:
    """Return the surface entries that differ from the pin of ADAPTER_API_VERSION; empty means compatible."""
    pins = read_api_pins(path)
    if ADAPTER_API_VERSION not in pins:
        return [f"no pin for {ADAPTER_API_VERSION} in {path.name}"]
    pinned, current = pins[ADAPTER_API_VERSION]["surface"], adapter_api_surface()
    return [
        f"{name}: pinned {pinned.get(name)!r}, now {current.get(name)!r}"
        for name in sorted(set(pinned) | set(current)) if pinned.get(name) != current.get(name)
    ]


# ========================================================================================================
# REPORT: BUILD FROM AN EPISODES.CSV ROW AND VALIDATE
# ========================================================================================================
def _parse(text: str, kind: str) -> Any:
    """Parse one episodes.csv cell to the report type; raise ValueError on a bad cell."""
    if kind == "str":
        return str(text)
    if kind == "int":
        return int(text)
    if kind == "bool":
        if text not in ("True", "False"):
            raise ValueError(f"expected True or False, got {text!r}")
        return text == "True"
    value = float(text)
    if kind == "float" and not math.isfinite(value):
        raise ValueError(f"expected a finite number, got {text!r}")
    return value


def build_report(episode_row: dict[str, str], *, scene: str, policy: str, render_condition: str) -> dict[str, Any]:
    """Return one report record from an episodes.csv row and the run identity."""
    record: dict[str, Any] = {
        "report_schema": REPORT_SCHEMA_VERSION, "adapter_api_version": ADAPTER_API_VERSION,
        "observation_version": definitions.OBSERVATION_VERSION, "episode_schema": EPISODE_METRICS_SCHEMA_VERSION,
        "scene": scene, "policy": policy, "render_condition": render_condition,
    }
    for name, kind, _, _ in REPORT_EPISODE_FIELDS:
        if name not in episode_row:
            raise ValueError(f"episode row is missing {name}")
        try:
            record[name] = _parse(episode_row[name], kind)
        except ValueError as error:
            raise ValueError(f"{name}: {error}") from error
    return record


def validate_report(record: dict[str, Any]) -> list[str]:
    """Return problems with a report record; empty means it conforms to REPORT_SCHEMA_VERSION."""
    problems = []
    expected = [n for n, *_ in REPORT_HEADER_FIELDS] + [n for n, *_ in REPORT_EPISODE_FIELDS]
    if list(record) != expected:
        problems.append("fields differ from the schema (names or order)")
    if record.get("report_schema") != REPORT_SCHEMA_VERSION:
        problems.append(f"report_schema is not {REPORT_SCHEMA_VERSION}")
    for name, kind, _, _ in REPORT_HEADER_FIELDS + REPORT_EPISODE_FIELDS:
        value = record.get(name)
        if kind == "str":
            ok = isinstance(value, str) and (value != "" or name == "termination_reason")
        elif kind == "int":
            ok = isinstance(value, int) and not isinstance(value, bool)
        elif kind == "bool":
            ok = isinstance(value, bool)
        elif kind == "float":
            ok = isinstance(value, float) and math.isfinite(value)
        else:
            ok = isinstance(value, float)
        if not ok:
            problems.append(f"{name} is not a valid {kind}: {value!r}")
    if isinstance(record.get("final_coverage"), float) and not 0.0 <= record["final_coverage"] <= 1.0:
        problems.append("final_coverage is outside 0..1")
    return problems


# ========================================================================================================
# INTEGRATION RECEIPT: ONE ROUND TRIP THROUGH THE ADAPTER AND THE REPORT
# ========================================================================================================
# Reference state for the round trip: on the standoff sphere of the default config, slow drift, small turn rate.
RECEIPT_STATE = {
    "position_m": [35.0, 0.0, 0.0], "quaternion_xyzw": [0.0, 0.0, 0.0, 1.0],
    "linear_velocity_mps": [0.0, 0.05, 0.0], "angular_velocity_radps": [0.0, 0.0, 0.01],
}
RECEIPT_COVERAGE = 0.5


def _prediction(renderer: str, frame_id: int) -> dict[str, Any]:
    """Return a Group 2 style prediction record for RECEIPT_STATE."""
    return {
        "schema_version": group2_adapter.PERCEPTION_STATE_SCHEMA_VERSION, "coordinate_frame": "target",
        "units": "m-rad-s", "quaternion_order": "xyzw", "frame_id": frame_id, "renderer": renderer,
        "confidence": 1.0,
        "position_target_m": RECEIPT_STATE["position_m"],
        "quaternion_target_xyzw": RECEIPT_STATE["quaternion_xyzw"],
        "linear_velocity_target_mps": RECEIPT_STATE["linear_velocity_mps"],
        "angular_velocity_target_radps": RECEIPT_STATE["angular_velocity_radps"],
    }


def round_trip(episode_row: dict[str, str], *, scene: str, policy: str, render_condition: str) -> dict[str, Any]:
    """Run predictions for both renderers through the adapter and one episode row through the report.

    Every value in the result is deterministic for the same code and inputs, so a receipt can be re-checked.
    """
    cfg = FreeFlyerConfig()
    reference = TargetRelativeState(**{k: np.asarray([v], dtype=np.float64) for k, v in RECEIPT_STATE.items()})
    expected_observation = reference.to_policy_observation(
        coverage_fraction=RECEIPT_COVERAGE, abort_requested=False, cfg=cfg,
    )
    checks: dict[str, bool] = {}
    observations = {}
    for frame_id, renderer in enumerate(sorted(group2_reader.SUPPORTED_RENDERERS)):
        prediction = _prediction(renderer, frame_id)
        observation = group2_adapter.prediction_to_policy_observation(
            prediction, coverage_fraction=RECEIPT_COVERAGE, abort_requested=False, cfg=cfg,
        )
        estimate = group2_adapter.PerceptionStateEstimate.from_mapping(prediction)
        serialized = group2_adapter.serialize_inspector_state(estimate.state)
        checks[f"{renderer}_observation_shape"] = observation.shape == (1, definitions.OBSERVATION_SIZE)
        checks[f"{renderer}_observation_matches_core"] = bool(np.allclose(observation, expected_observation))
        checks[f"{renderer}_identity_kept"] = (estimate.frame_id, estimate.renderer) == (frame_id, renderer)
        checks[f"{renderer}_state_round_trip"] = all(
            np.allclose(serialized[k], RECEIPT_STATE[k], atol=1e-6) for k in RECEIPT_STATE
        )
        observations[renderer] = [round(float(x), 9) for x in observation[0]]

    report = build_report(episode_row, scene=scene, policy=policy, render_condition=render_condition)
    problems = validate_report(report)
    checks["report_conforms"] = not problems
    checks["api_matches_pin"] = not api_drift()
    return {
        "adapter_api_version": ADAPTER_API_VERSION, "adapter_api_sha256": adapter_api_sha256(),
        "report_schema": REPORT_SCHEMA_VERSION, "observation_version": definitions.OBSERVATION_VERSION,
        "perception_schema": group2_adapter.PERCEPTION_STATE_SCHEMA_VERSION,
        "input_state": RECEIPT_STATE, "coverage_fraction": RECEIPT_COVERAGE,
        "observations": observations, "report": _json_safe(report), "report_problems": problems,
        "checks": checks, "passed": all(checks.values()),
    }


def _json_safe(record: dict[str, Any]) -> dict[str, Any]:
    """Write nan as the string "nan" so the receipt stays strict JSON."""
    return {k: ("nan" if isinstance(v, float) and math.isnan(v) else v) for k, v in record.items()}


def _read_episode_row(path: Path, episode_id: str | None) -> dict[str, str]:
    """Read one row of an episodes.csv (the first, or the one with episode_id)."""
    with path.open(newline="", encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream))
    for row in rows:
        if episode_id is None or row.get("episode_id") == episode_id:
            return row
    raise ValueError(f"{path}: no episode row {episode_id or ''}".strip())


def _git_revision() -> str:
    """Return the checkout's HEAD commit, or an empty string outside git."""
    try:
        return subprocess.run(
            ["git", "rev-parse", "HEAD"], cwd=Path(__file__).parent, capture_output=True, text=True, check=True,
        ).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return ""


def write_receipt(out: Path, episodes_csv: Path, *, episode_id: str | None, scene: str, policy: str,
                  render_condition: str) -> dict[str, Any]:
    """Run the round trip and write receipt.json and report_schema.json into out."""
    row = _read_episode_row(episodes_csv, episode_id)
    result = round_trip(row, scene=scene, policy=policy, render_condition=render_condition)
    receipt = {
        "receipt_schema": RECEIPT_SCHEMA_VERSION,
        "source_revision": _git_revision(),
        "inputs": {
            "episodes_csv": str(episodes_csv), "episodes_csv_sha256": hashlib.sha256(episodes_csv.read_bytes()).hexdigest(),
            "episode_id": row["episode_id"], "scene": scene, "policy": policy, "render_condition": render_condition,
        },
        "round_trip": result,
        "regenerate": (
            f"python -m interface.group2.u3_contract receipt --episodes-csv {episodes_csv} --episode-id {row['episode_id']}"
            f" --scene {scene} --policy {policy} --render-condition {render_condition} --out {out}"
        ),
    }
    out.mkdir(parents=True, exist_ok=True)
    (out / "receipt.json").write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
    (out / "report_schema.json").write_text(json.dumps(report_schema(), indent=2) + "\n", encoding="utf-8")
    return receipt


def check_receipt(path: Path) -> list[str]:
    """Re-run a receipt's round trip from its recorded inputs; return differences (empty means it holds)."""
    receipt = json.loads(path.read_text(encoding="utf-8"))
    if receipt.get("receipt_schema") != RECEIPT_SCHEMA_VERSION:
        return [f"receipt_schema is not {RECEIPT_SCHEMA_VERSION}"]
    inputs = receipt["inputs"]
    episodes_csv = Path(inputs["episodes_csv"])
    problems = []
    if hashlib.sha256(episodes_csv.read_bytes()).hexdigest() != inputs["episodes_csv_sha256"]:
        problems.append("episodes.csv changed since the receipt was written")
    row = _read_episode_row(episodes_csv, inputs["episode_id"])
    again = round_trip(row, scene=inputs["scene"], policy=inputs["policy"], render_condition=inputs["render_condition"])
    recorded = receipt["round_trip"]
    problems += [f"{key} differs" for key in sorted(set(again) | set(recorded)) if again.get(key) != recorded.get(key)]
    if not recorded.get("passed"):
        problems.append("the recorded round trip did not pass")
    return problems


# ========================================================================================================
# COMMAND LINE
# ========================================================================================================
def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    rec = sub.add_parser("receipt", help="write receipt.json and report_schema.json for one round trip")
    rec.add_argument("--episodes-csv", required=True, type=Path, help="episodes.csv of a recorded flight")
    rec.add_argument("--episode-id", default=None)
    rec.add_argument("--scene", required=True)
    rec.add_argument("--policy", required=True)
    rec.add_argument("--render-condition", required=True)
    rec.add_argument("--out", required=True, type=Path)
    chk = sub.add_parser("check", help="re-run a receipt and compare")
    chk.add_argument("receipt", type=Path)
    sub.add_parser("api", help="print the adapter API surface, its hash and drift against the pin")
    args = parser.parse_args(argv)

    if args.command == "receipt":
        receipt = write_receipt(args.out, args.episodes_csv, episode_id=args.episode_id, scene=args.scene,
                                policy=args.policy, render_condition=args.render_condition)
        result = receipt["round_trip"]
        for name, ok in result["checks"].items():
            print(f"{'PASS' if ok else 'FAIL'}  {name}")
        print(f"receipt written to {args.out / 'receipt.json'}")
        return 0 if result["passed"] else 1
    if args.command == "check":
        problems = check_receipt(args.receipt)
        print("\n".join(problems) if problems else "receipt holds")
        return 1 if problems else 0
    surface = adapter_api_surface()
    print(json.dumps({"version": ADAPTER_API_VERSION, "sha256": adapter_api_sha256(surface), "surface": surface},
                     indent=2))
    drift = api_drift() if API_PIN_PATH.exists() else ["no pin file"]
    print("\n".join(drift) if drift else "matches pin", file=sys.stderr)
    return 1 if drift else 0


if __name__ == "__main__":
    sys.exit(main())
