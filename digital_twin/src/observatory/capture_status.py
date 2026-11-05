"""Keep modeled pointing eligibility distinct from point-in-time mounted camera checks."""

import copy
import time

from .common import utc


def check_identity(runtime):
    encounter = getattr(runtime, "encounter", None)
    packet = getattr(encounter, "packet", None) or {}
    receipt = getattr(encounter, "receipt", None) or {}
    return {
        "session": getattr(runtime, "session", None),
        "stage": getattr(runtime, "stage_path", None),
        "inspector_branch": packet.get("branch"),
        "inspector_environment_branch": packet.get("environment_branch"),
        "world_branch": runtime.snapshot.get("branch"),
        "engineering": copy.deepcopy(receipt.get("engineering")),
    }


def record_camera_check(runtime, camera_path, outcome, error=None):
    """Retain the last actual check without changing physical state or repairing USD."""
    encounter = getattr(runtime, "encounter", None)
    receipt = getattr(encounter, "receipt", None) or {}
    path = str(camera_path)
    if path not in receipt.get("cameras", ()):
        return
    if outcome not in ("passed", "failed", "unavailable"):
        raise ValueError("unknown mounted camera check outcome")
    packet = getattr(encounter, "packet", None) or {}
    record = {
        "camera_path": path,
        "outcome": outcome,
        "checked_utc": utc(),
        "identity": check_identity(runtime),
        "world_et": runtime.snapshot.get("et"),
        "inspector_et": packet.get("et"),
        "inspector_step_id": packet.get("step_id"),
        "error": {"type": type(error).__name__, "message": str(error)} if error else None,
    }
    checks = getattr(runtime, "mounted_camera_checks", None)
    if checks is None:
        checks = {}
        runtime.mounted_camera_checks = checks
    previous = checks.get(path, {})
    entry = {
        "last_attempt": record,
        "last_attempt_monotonic": time.monotonic(),
        "last_integrity_check": previous.get("last_integrity_check"),
        "last_integrity_monotonic": previous.get("last_integrity_monotonic"),
    }
    if outcome != "unavailable":
        entry.update(last_integrity_check=copy.deepcopy(record), last_integrity_monotonic=entry["last_attempt_monotonic"])
    checks[path] = entry
    activity = getattr(runtime, "activity", None)
    before = previous.get("last_attempt") or {}
    if activity is not None and {k: v for k, v in before.items() if k != "checked_utc"} != {k: v for k, v in record.items() if k != "checked_utc"}:
        activity.emit(
            "capture.camera_check",
            **copy.deepcopy(record),
            qualification="point-in-time source/mount/optics check; independent of modeled pointing eligibility and detector acceptance",
        )


def camera_check_status(runtime):
    """Describe prior checks without implying that the current stage is continuously audited."""
    encounter = getattr(runtime, "encounter", None)
    packet = getattr(encounter, "packet", None) or {}
    receipt = getattr(encounter, "receipt", None) or {}
    checks = getattr(runtime, "mounted_camera_checks", {})
    safety = packet.get("safety", {})
    identity = check_identity(runtime)
    now = time.monotonic()
    cameras = {}
    for path in dict.fromkeys([*receipt.get("cameras", ()), *checks]):
        entry = checks.get(path, {})
        check = entry.get("last_integrity_check")
        attempt = entry.get("last_attempt")
        identity_matches = bool(check and check["identity"] == identity and path in receipt.get("cameras", ()))
        state_matches = bool(
            identity_matches
            and check["world_et"] == runtime.snapshot.get("et") == packet.get("et")
            and packet.get("environment_branch") == runtime.snapshot.get("branch")
            and check["inspector_et"] == packet.get("et")
            and check["inspector_step_id"] == packet.get("step_id")
        )
        cameras[path] = {
            "status": "not_checked" if check is None else "historical" if not identity_matches else "last_check_" + check["outcome"],
            "same_physical_state": state_matches,
            "identity_matches": identity_matches,
            "age_s": max(0.0, now - entry["last_integrity_monotonic"]) if check else None,
            "last_integrity_check": copy.deepcopy(check),
            "last_attempt": copy.deepcopy(attempt),
        }
    return {
        "schema": "observatory-camera-check-status-v1",
        "pointing_geometry": {
            "eligible": safety.get("camera_valid"),
            "sun_exclusion_satisfied": safety.get("camera_sun_safe"),
            "target_center_in_frame": safety.get("camera_target_center_in_frame"),
            "model": "solver body +Y boresight eligibility only; no native mount, optics, exposure or detector validation",
        },
        "cameras": cameras,
        "continuously_monitored": False,
        "qualification": "Last actual source, mount and authored optics check only; a matching epoch is not proof that USD stayed unchanged. Capture rechecks before acceptance. Native projection/depth and detector acceptance are separate gates.",
    }
