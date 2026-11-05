"""Validate the approved G2-16 observation and temporal interface."""
import argparse
import json
import math
import os
from pathlib import Path

import jsonschema
try:
    from referencing import Registry, Resource
except ImportError:
    Registry = Resource = None

INTERFACE = Path(__file__).resolve().parents[2] / "interface"
READINESS = {
    "interface_status": "approved",
    "producer_status": "fixture_only",
    "receiver_status": "pending",
    "operational_status": "not_ready",
    "operational_ready": False,
}


def load_json(path):
    """Load one JSON document."""
    return json.loads(Path(path).read_text())


def check_finite_numbers(value, path="$"):
    """Reject NaN and infinity in direct mappings as well as Python-decoded JSON."""
    if isinstance(value, dict):
        for key, child in value.items():
            check_finite_numbers(child, f"{path}.{key}")
    elif isinstance(value, list):
        for index, child in enumerate(value):
            check_finite_numbers(child, f"{path}[{index}]")
    elif isinstance(value, float) and not math.isfinite(value):
        raise ValueError(f"Nonfinite number at {path}")


def validate_camera_reference(camera, pose, reference):
    """Check camera identities against caller-pinned calibration, not physical accuracy."""
    if camera["calibration_id"] != reference["version"]:
        raise ValueError("Camera calibration_id does not match the supplied sensor reference")
    bindings = [item for item in reference["camera_bindings"] if item["camera_id"] == camera["camera_id"]]
    if len(bindings) != 1:
        raise ValueError("Camera identity must resolve to exactly one calibration binding")
    binding = bindings[0]
    mounts = [item for item in reference["spec"]["camera"]["mounts"] if item["name"] == binding["mount_name"]]
    if len(mounts) != 1:
        raise ValueError("Calibration binding must resolve to exactly one published camera mount")
    if pose["camera_frame"] != binding["camera_frame"]:
        raise ValueError("Pose camera_frame does not match the calibrated camera identity")


def schema_validator(schema_name):
    """Build a validator with local interface references."""
    schema_path = INTERFACE / schema_name
    schema = load_json(schema_path)
    jsonschema.Draft7Validator.check_schema(schema)
    if Registry is not None:
        registry = Registry()
        for resource_name in ("temporal_contract_v1.schema.json", "observation_contract_v1.json"):
            resource_schema = load_json(INTERFACE / resource_name)
            resource = Resource.from_contents(resource_schema)
            registry = registry.with_resource(resource_schema["$id"], resource)
        return jsonschema.Draft7Validator(schema, registry=registry)
    store = {}
    for resource_name in ("temporal_contract_v1.schema.json", "observation_contract_v1.json"):
        resource_schema = load_json(INTERFACE / resource_name)
        store[resource_schema["$id"]] = resource_schema
    resolver = jsonschema.RefResolver.from_schema(schema, store=store)
    return jsonschema.Draft7Validator(schema, resolver=resolver)


def ns(stamp):
    """Convert a normalized timestamp to integer nanoseconds."""
    return stamp["sec"] * 1_000_000_000 + stamp["nanosec"]


def forbidden_keys():
    """Load forbidden sensor-conditioned inputs from the privilege register."""
    register = load_json(INTERFACE / "field_privilege_register_v2.json")
    return set(register["privilege_policy"]["never_implicitly_policy_input"])


def find_forbidden(value, keys, path="$"):
    """Return forbidden keys found anywhere in a packet."""
    found = []
    if isinstance(value, dict):
        for key, child in value.items():
            child_path = f"{path}.{key}"
            if key in keys:
                found.append(child_path)
            found.extend(find_forbidden(child, keys, child_path))
    elif isinstance(value, list):
        for index, child in enumerate(value):
            found.extend(find_forbidden(child, keys, f"{path}[{index}]"))
    return found


def bounded_tolerance(name, default):
    """Allow finite nonnegative tolerances to tighten the documented bound."""
    value = float(os.getenv(name, str(default)))
    if not math.isfinite(value) or value < 0:
        raise ValueError(f"{name} must be finite and nonnegative; detected={value}")
    return min(value, default)


def check_covariance(values, size, label):
    """Check finite, positive-variance, symmetric, positive-semidefinite covariance."""
    if any(not math.isfinite(value) for value in values):
        raise ValueError(f"{label} must contain finite values")
    diagonal = [values[index * size + index] for index in range(size)]
    if any(value <= 0 for value in diagonal):
        raise ValueError(f"{label} requires strictly positive marginal variances")
    tolerance = bounded_tolerance("G2_16_COV_TOL", 1e-9)
    # Normalize mixed translation and rotation units before numerical checks.
    matrix = [[values[row * size + column] / math.sqrt(diagonal[row]) / math.sqrt(diagonal[column])
               for column in range(size)] for row in range(size)]
    if any(not math.isfinite(value) for row in matrix for value in row):
        raise ValueError(f"{label} normalization must remain finite")
    for row in range(size):
        for column in range(row + 1, size):
            if abs(matrix[row][column] - matrix[column][row]) > tolerance:
                raise ValueError(f"{label} is not symmetric")
            average = (matrix[row][column] + matrix[column][row]) / 2
            matrix[row][column] = matrix[column][row] = average
    # Diagonal pivoting permits singular PSD matrices without fabricating noise.
    while matrix:
        pivot = max(range(len(matrix)), key=lambda index: matrix[index][index])
        matrix[0], matrix[pivot] = matrix[pivot], matrix[0]
        for row in matrix:
            row[0], row[pivot] = row[pivot], row[0]
        if any(matrix[index][index] < -tolerance for index in range(len(matrix))):
            raise ValueError(f"{label} must be positive semidefinite")
        leading = matrix[0][0]
        if leading <= tolerance:
            if any(abs(value) > tolerance for row in matrix for value in row):
                raise ValueError(f"{label} must be positive semidefinite")
            break
        matrix = [[matrix[row][column] - matrix[row][0] * matrix[0][column] / leading
                   for column in range(1, len(matrix))] for row in range(1, len(matrix))]


def validate_temporal(record):
    """Validate temporal structure, causality, latency, and availability."""
    check_finite_numbers(record)
    schema_validator("temporal_contract_v1.schema.json").validate(record)
    decision = ns(record["decision_time"])
    status = record["fault_status"]
    events = record["fault_event_ids"]
    if status == "not_emitted" and events is not None:
        raise ValueError("Fault events must be null when fault status is not_emitted")
    if status == "none_known" and events != []:
        raise ValueError("Fault events must be empty when no faults are known")
    if status == "events_known" and not events:
        raise ValueError("Known fault events require at least one event reference")
    channel = record["channels"]["camera_rgb"]
    available = channel["availability"] == "available"
    timed = ("acquisition_time", "arrival_time", "estimate_time", "delivery_latency_ns", "inference_latency_ns", "max_age_ns")
    if available:
        if channel["valid"] is not True or any(channel[key] is None for key in timed):
            raise ValueError("An available RGB channel requires valid timing and age fields")
        acquired = ns(channel["acquisition_time"])
        arrived = ns(channel["arrival_time"])
        estimated = ns(channel["estimate_time"])
        if not acquired <= arrived <= estimated <= decision:
            raise ValueError("Causality requires acquisition <= arrival <= estimate <= decision")
        if channel["delivery_latency_ns"] != arrived - acquired:
            raise ValueError("Delivery latency does not match arrival minus acquisition")
        if channel["inference_latency_ns"] != estimated - arrived:
            raise ValueError("Inference latency does not match estimate minus arrival")
        schema_limit = load_json(INTERFACE / "temporal_contract_v1.schema.json")["definitions"]["channel_timing"]["properties"]["max_age_ns"]["maximum"]
        receiver_limit = int(os.getenv("G2_16_RECEIVER_MAX_AGE_NS", str(schema_limit)))
        if not 0 <= receiver_limit <= schema_limit:
            raise ValueError(f"Receiver age limit must be within schema bound; detected={receiver_limit}, maximum={schema_limit}")
        if decision - acquired > min(channel["max_age_ns"], receiver_limit):
            raise ValueError("Observation is stale at the decision boundary")
    else:
        if channel["valid"] is not False or any(channel[key] is not None for key in timed):
            raise ValueError("Unavailable RGB channels require valid=false and null timing fields")
    return {"status": "pass", "contract": "temporal_contract_v1", "interface_valid": True, **READINESS}


def validate_packet(packet, *, sensor_reference=None):
    """Validate one sensor-conditioned observation and estimate packet."""
    check_finite_numbers(packet)
    schema_validator("observation_contract_v1.json").validate(packet)
    inference_payload = {
        "camera_observation": packet["camera_observation"],
        "pose_estimate": packet["pose_estimate"],
        "damage_estimates": packet["damage_estimates"],
    }
    forbidden = find_forbidden(inference_payload, forbidden_keys())
    if forbidden:
        raise ValueError(f"Forbidden inference fields found: {', '.join(forbidden)}")
    validate_temporal(packet["temporal"])
    channel = packet["temporal"]["channels"]["camera_rgb"]
    camera = packet["camera_observation"]
    pose = packet["pose_estimate"]
    if sensor_reference is not None:
        validate_camera_reference(camera, pose, sensor_reference)
    if pose["source_image_id"] != camera["image_id"]:
        raise ValueError("Pose estimate source image does not match camera observation")
    if channel["availability"] == "available":
        if camera["capture_time"] != channel["acquisition_time"] or camera["image_asset_ref"] is None:
            raise ValueError("Available image payload disagrees with temporal acquisition")
    elif camera["capture_time"] is not None or camera["image_asset_ref"] is not None:
        raise ValueError("Unavailable image cannot carry an asset or capture timestamp")
    valid_pose = pose["valid"]
    if channel["availability"] != "available" and (valid_pose or packet["damage_estimates"]):
        raise ValueError("Image-derived pose and damage require an available source observation")
    if valid_pose != (pose["status"] in ("valid", "low_confidence")):
        raise ValueError("Pose validity and status disagree")
    if valid_pose:
        if pose["position_m"] is None or pose["orientation_xyzw"] is None:
            raise ValueError("Valid pose requires position and orientation")
        # The environment may tighten this bound but never loosen it.
        tolerance = bounded_tolerance("G2_16_QUAT_NORM_TOL", 1e-6)
        norm = math.sqrt(sum(value * value for value in pose["orientation_xyzw"]))
        if not math.isclose(norm, 1.0, rel_tol=0.0, abs_tol=tolerance):
            raise ValueError(f"Quaternion norm {norm} exceeds configured tolerance {tolerance}")
    elif pose["position_m"] is not None or pose["orientation_xyzw"] is not None:
        raise ValueError("Invalid or unavailable pose cannot carry pose values")
    if pose["confidence_definition"] == "not_available" and pose["confidence"] is not None:
        raise ValueError("Unavailable confidence must be null")
    if pose["confidence_definition"] != "not_available" and pose["confidence"] is None:
        raise ValueError("A declared confidence interpretation requires a confidence value")
    if pose["uncertainty_status"] == "available" and pose["pose_covariance"] is None:
        raise ValueError("Available uncertainty requires pose covariance")
    if pose["pose_covariance"] is not None:
        check_covariance(pose["pose_covariance"], 6, "Pose covariance")
    if pose["uncertainty_status"] != "available" and pose["pose_covariance"] is not None:
        raise ValueError("Unavailable or invalid uncertainty cannot carry covariance")
    for damage in packet["damage_estimates"]:
        if damage["source_image_id"] != camera["image_id"]:
            raise ValueError("Damage estimate source image does not match camera observation")
        x_min, y_min, x_max, y_max = damage["bbox_xyxy_px"]
        if not all(math.isfinite(value) for value in damage["bbox_xyxy_px"]) or x_min >= x_max or y_min >= y_max:
            raise ValueError("Damage bounding box requires finite, ordered xyxy corners")
        location_available = damage["location_3d_status"] == "available"
        location_values = (damage["location_3d_m"], damage["location_frame"], damage["location_covariance"])
        if location_available and any(value is None for value in location_values):
            raise ValueError("Available 3D damage location requires position, frame, and covariance")
        if location_available and not damage["location_frame"].strip():
            raise ValueError("Available 3D damage location requires a nonblank reference frame")
        if not location_available and damage["affected_area_m2"] is not None:
            raise ValueError("Unavailable 3D damage location cannot carry a physical affected area")
        if not location_available and any(value is not None for value in location_values):
            raise ValueError("Unavailable 3D damage location cannot carry 3D values")
        if damage["location_covariance"] is not None:
            check_covariance(damage["location_covariance"], 3, "Damage location covariance")
    return {"status": "pass", "contract": "observation_contract_v1", "interface_valid": True,
            "calibration_identity_checked": sensor_reference is not None, **READINESS}


def validate_sequence(packets, *, sensor_reference=None):
    """Validate one camera/model stream with contiguous decision steps and causal image reuse."""
    if not isinstance(packets, list) or not packets:
        raise ValueError("Sequence must be a nonempty JSON array")
    # Require evidence of ordering rather than only packet validity.
    if len(packets) < 2:
        raise ValueError("Sequence must hold at least two packets to exercise ordering rules")
    for packet in packets:
        validate_packet(packet, sensor_reference=sensor_reference)
    seen = set()
    images = {}
    estimates = {}
    previous = None
    last_acquisition = None
    first_camera = packets[0]["camera_observation"]
    first_pose = packets[0]["pose_estimate"]
    stream_identity = (first_camera["camera_id"], first_camera["calibration_id"], first_pose["camera_frame"],
                       first_pose["model_id"], first_pose["model_revision"])
    for packet in packets:
        temporal = packet["temporal"]
        camera = packet["camera_observation"]
        pose = packet["pose_estimate"]
        current_stream = (camera["camera_id"], camera["calibration_id"], pose["camera_frame"],
                          pose["model_id"], pose["model_revision"])
        if current_stream != stream_identity:
            raise ValueError("Camera, calibration, optical frame and model must remain stable within a sequence")
        identity = (temporal["episode_id"], temporal["step_index"])
        if identity in seen:
            raise ValueError("Episode and step identity must be unique")
        seen.add(identity)
        if previous is not None:
            for key in ("clock", "episode_id", "scenario_family_id"):
                if temporal[key] != previous[key]:
                    raise ValueError("Clock, episode, and scenario identity must remain stable")
            if temporal["step_index"] != previous["step_index"] + 1:
                raise ValueError("Step index must increase contiguously")
            if ns(temporal["decision_time"]) <= ns(previous["decision_time"]):
                raise ValueError("Decision time must increase")
        channel = temporal["channels"]["camera_rgb"]
        if channel["availability"] == "available":
            acquired = ns(channel["acquisition_time"])
            if last_acquisition is not None and acquired < last_acquisition:
                raise ValueError("Camera acquisition time regressed")
            image_identity = (camera["image_asset_ref"], acquired, ns(channel["arrival_time"]))
            if camera["image_id"] in images and images[camera["image_id"]] != image_identity:
                raise ValueError("Repeated image_id cannot change its asset or acquisition/arrival time")
            images[camera["image_id"]] = image_identity
            # Reuse is allowed within the age limit, but must not masquerade as new inference.
            if pose["valid"]:
                estimate_identity = (pose, ns(channel["estimate_time"]))
                if pose["estimate_id"] in estimates and estimates[pose["estimate_id"]] != estimate_identity:
                    raise ValueError("Repeated estimate_id cannot change its pose or estimate time")
                estimates[pose["estimate_id"]] = estimate_identity
            last_acquisition = acquired
        previous = temporal
    return {"status": "pass", "contract": "observation_contract_v1", "packets": len(packets),
            "interface_valid": True, "calibration_identity_checked": sensor_reference is not None, **READINESS}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("kind", choices=("packet", "temporal", "sequence"))
    parser.add_argument("input", type=Path)
    parser.add_argument("--sensor-reference", type=Path,
                        help="Receiver-pinned reference with camera bindings; checks calibration identity")
    args = parser.parse_args()
    if args.kind == "temporal" and args.sensor_reference is not None:
        parser.error("--sensor-reference applies to packet or sequence validation")
    try:
        value = load_json(args.input)
        reference = load_json(args.sensor_reference) if args.sensor_reference else None
        if args.kind == "temporal":
            result = validate_temporal(value)
        else:
            validate = {"packet": validate_packet, "sequence": validate_sequence}[args.kind]
            result = validate(value, sensor_reference=reference)
    except (OSError, ValueError, KeyError, TypeError, jsonschema.ValidationError) as exc:
        print(json.dumps({"status": "fail", "reason": str(exc), "interface_valid": False, **READINESS}))
        raise SystemExit(1)
    print(json.dumps(result))


if __name__ == "__main__":
    main()
