"""Validate source-bound runtime measurements without certifying scientific accuracy."""

import hashlib
import json
import math
import statistics
from datetime import UTC, datetime
from pathlib import Path

from .common import sha256

IDENTITY_FIELDS = (
    "runtime_image_sha256",
    "source_runtime_sha256",
    "scene_sha256",
    "dependencies_sha256",
    "configuration_sha256",
    "performance_protocol_sha256",
    "gpu_uuid",
    "shards",
    "allocated_cpus",
    "memory_limit_mib",
    "gpu_budget_mib",
    "allowed_cpu_ids",
    "resolution",
    "renderer",
    "render_quality",
)
PROTOCOL_FIELDS = (
    "min_ladder_points",
    "min_elapsed_s",
    "min_frame_advances",
    "min_samples",
    "min_render_fps",
    "min_gpu_utilization_percent",
    "min_vram_headroom_fraction",
    "min_ram_headroom_fraction",
    "plateau_relative_gain",
    "max_sample_gap_s",
    "max_evidence_age_s",
)
CORRECTNESS_FIELDS = ("ready", "stage_matches", "session_matches", "physical_state_unchanged", "render_settings_unchanged", "affinity_applied")
BOTTLENECKS = ("client_starved", "launch_bound_eager", "memory_bound", "io_bound", "cpu_bound")
PRESENTATION_SETTINGS = ("/app/runLoops/present", "/app/runLoops/main/syncToPresent", "/app/runLoops/rendering_0/syncToPresent")


def _canonical(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)


def _digest(value):
    return hashlib.sha256(_canonical(value).encode()).hexdigest()


def _number(value, name, minimum=0):
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value < minimum:
        raise ValueError(f"{name} must be finite and at least {minimum}: {value}")
    return value


def _integer(value, name, minimum=0):
    if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
        raise ValueError(f"{name} must be an integer of at least {minimum}: {value}")
    return value


def _sha(value, name):
    if not isinstance(value, str) or len(value) != hashlib.sha256().digest_size * 2 or any(c not in "0123456789abcdef" for c in value):
        raise ValueError(f"{name} must be a SHA256 digest")
    return value


def workload_identity(components):
    """Bind all runtime inputs while allowing documented additional identity fields."""
    missing = set(IDENTITY_FIELDS) - components.keys()
    if missing:
        raise ValueError(f"performance workload lacks identity fields: {sorted(missing)}")
    components = json.loads(_canonical(components))
    for key in IDENTITY_FIELDS:
        if key.endswith("_sha256"):
            _sha(components[key], key)
    for key in ("shards", "allocated_cpus"):
        _integer(components[key], key, 1)
    for key in ("memory_limit_mib", "gpu_budget_mib"):
        if _number(components[key], key) <= 0:
            raise ValueError(f"{key} must be positive")
    allowed = components["allowed_cpu_ids"]
    if not isinstance(allowed, list) or len(set(allowed)) != len(allowed) or len(allowed) < components["allocated_cpus"]:
        raise ValueError("allowed CPU identity must contain the complete unique allocation")
    for cpu in allowed:
        _integer(cpu, "allowed CPU")
    dimensions = components["resolution"]
    if not isinstance(dimensions, list) or len(dimensions) != 2:
        raise ValueError("resolution must contain width and height")
    for value in dimensions:
        _integer(value, "resolution dimension", 1)
    if not components["gpu_uuid"] or not components["renderer"] or not isinstance(components["render_quality"], dict) or not components["render_quality"]:
        raise ValueError("GPU, renderer and measured render-quality identity are required")
    return {"schema": "observatory-workload-v1", "components": components, "sha256": _digest(components)}


def _protocol_values(protocol):
    values = {}
    for key in PROTOCOL_FIELDS:
        field = protocol.get(key, {})
        source = field.get("source", "")
        if source not in ("protocol", "measured", "derived") and not source.startswith("prior_probe:"):
            raise ValueError(f"performance protocol {key} lacks an accepted source")
        if not field.get("evidence"):
            raise ValueError(f"performance protocol {key} lacks evidence")
        values[key] = _number(field.get("value"), key)
    for key in ("min_ladder_points", "min_frame_advances", "min_samples"):
        _integer(values[key], key, 1)
    if values["min_ladder_points"] < 3 or values["min_samples"] < 2:
        raise ValueError("performance protocol requires three distinct points and at least two samples")
    for key in ("min_elapsed_s", "min_render_fps", "max_sample_gap_s", "max_evidence_age_s"):
        if values[key] <= 0:
            raise ValueError(f"performance protocol {key} must be positive")
    for key in ("min_vram_headroom_fraction", "min_ram_headroom_fraction", "plateau_relative_gain"):
        if not 0 < values[key] < 1:
            raise ValueError(f"performance protocol {key} must be between zero and one")
    if values["min_gpu_utilization_percent"] > 100:
        raise ValueError("GPU utilization floor exceeds percent range")
    if "min_cpu_busy_fraction" in protocol:
        field = protocol["min_cpu_busy_fraction"]
        source = field.get("source", "")
        if (source not in ("protocol", "measured", "derived") and not source.startswith("prior_probe:")) or not field.get("evidence"):
            raise ValueError("performance protocol min_cpu_busy_fraction lacks an accepted source and evidence")
        values["min_cpu_busy_fraction"] = _number(field.get("value"), "min_cpu_busy_fraction")
        if not 0 < values["min_cpu_busy_fraction"] <= 1:
            raise ValueError("min_cpu_busy_fraction must be greater than zero and at most one")
    return values


def _stamp(value):
    try:
        result = datetime.fromisoformat(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"invalid performance timestamp: {value}") from exc
    if result.tzinfo is None:
        raise ValueError("performance timestamps must include their timezone")
    return result


def _presentation_evidence(bottleneck, workload, fps, protocol, observed):
    proof = bottleneck.get("evidence")
    if (
        bottleneck.get("attribution") != "presentation_rate_limit"
        or not isinstance(proof, dict)
        or proof.get("schema") != "observatory-present-cap-evidence-v1"
    ):
        raise ValueError("client-starved attribution requires measured native presentation evidence")
    quality = workload["components"]["render_quality"]
    if any(name not in quality for name in PRESENTATION_SETTINGS):
        raise ValueError("presentation pacing is not bound in the runtime workload")
    settings = {name: quality[name] for name in PRESENTATION_SETTINGS}
    if proof.get("settings") != settings or observed != settings or proof.get("workload_sha256") != workload["sha256"]:
        raise ValueError("presentation attribution differs from the identified native settings")
    present = settings["/app/runLoops/present"]
    if not isinstance(present, dict) or present.get("rateLimitEnabled") is not True or any(settings[name] is not True for name in PRESENTATION_SETTINGS[1:]):
        raise ValueError("presentation attribution requires an enabled cap and synchronized native loops")
    cap = _number(present.get("rateLimitFrequency"), "native presentation cap")
    if cap <= 0 or proof.get("cap_hz") != cap:
        raise ValueError("presentation attribution does not report its positive native rate limit")
    relative = abs(fps - cap) / cap
    if proof.get("measured_render_fps") != fps or proof.get("relative_difference") != relative:
        raise ValueError("presentation attribution differs from the measured native frame progression")
    if relative > protocol["plateau_relative_gain"]:
        raise ValueError("native frame progression is too far below the presentation limit to establish that bottleneck")


def measured_cpu_bottleneck(point, workload, protocol):
    """Derive CPU saturation only from timestamped counters for the owned native processes."""
    parameters = _protocol_values(protocol)
    floor = parameters.get("min_cpu_busy_fraction")
    samples = point.get("samples", [])
    required = ("cpu_counter_observed_unix_s", "cpu_clock_ticks_per_second", "cpu_counter_scope", "process_cpu_s", "main_thread_cpu_s")
    if floor is None or len(samples) < parameters["min_samples"] or any(any(key not in sample for key in required) for sample in samples):
        return None
    identity = point.get("native_identity", {})
    main = _integer(identity.get("pid"), "native main process PID", 1)
    worker = identity.get("physics_worker", {}).get("pid")
    owners = sorted({main, *([_integer(worker, "physics worker PID", 1)] if worker is not None else [])})
    if identity.get("session") != point.get("session") or point.get("workload_sha256") != workload["sha256"]:
        raise ValueError("CPU counters lack the identified workload and native session")
    expected = {"source": "procfs", "owned_process_ids": owners, "main_process_id": main, "main_thread_id": main}
    count = _integer(point.get("knobs", {}).get("effective_cpu_count"), "effective CPU count", 1)
    ticks = None
    times = []
    process = []
    thread = []
    start = _stamp(point["started_utc"]).timestamp()
    end = _stamp(point["completed_utc"]).timestamp()
    for sample in samples:
        scope = sample["cpu_counter_scope"]
        if not isinstance(scope, dict) or {**scope, "owned_process_ids": sorted(scope.get("owned_process_ids", []))} != expected:
            raise ValueError("CPU counter scope does not identify exactly the owned processes and native main thread")
        tick = _integer(sample["cpu_clock_ticks_per_second"], "CPU clock ticks per second", 1)
        if ticks is not None and tick != ticks:
            raise ValueError("CPU counter clock resolution changed during measurement")
        ticks = tick
        stamp = _number(sample["cpu_counter_observed_unix_s"], "CPU counter observation timestamp")
        if not start <= stamp <= end:
            raise ValueError("CPU counter observation is outside its collection interval")
        times.append(stamp)
        process.append(_number(sample["process_cpu_s"], "owned process CPU seconds"))
        thread.append(_number(sample["main_thread_cpu_s"], "main thread CPU seconds"))
    intervals = [b - a for a, b in zip(times, times[1:], strict=False)]
    if any(dt <= 0 or dt > parameters["max_sample_gap_s"] for dt in intervals):
        raise ValueError("CPU observations have non-monotonic timestamps or a measurement gap")
    process_deltas = [b - a for a, b in zip(process, process[1:], strict=False)]
    thread_deltas = [b - a for a, b in zip(thread, thread[1:], strict=False)]
    process_tolerance = 2 * len(owners) / ticks
    thread_tolerance = 2 / ticks
    for dt, total, serial in zip(intervals, process_deltas, thread_deltas, strict=False):
        if total < 0 or serial < 0:
            raise ValueError("CPU counters reset during measurement")
        if total > count * dt + process_tolerance or serial > dt + thread_tolerance or serial > total + process_tolerance:
            raise ValueError("CPU counters exceed their measured process or single-thread capacity")
    elapsed = times[-1] - times[0]
    if elapsed < parameters["min_elapsed_s"]:
        return None
    main_busy = sum(thread_deltas) / elapsed
    allocation_busy = sum(process_deltas) / (elapsed * count)
    attribution = "main_thread_saturation" if main_busy >= floor else "allocation_cpu_saturation" if allocation_busy >= floor else None
    if attribution is None:
        return None
    evidence = {
        "schema": "observatory-cpu-bottleneck-evidence-v1",
        "source": "procfs",
        "workload_sha256": workload["sha256"],
        "session": point["session"],
        "main_process_id": main,
        "owned_process_ids": owners,
        "effective_cpu_count": count,
        "sample_count": len(samples),
        "elapsed_s": elapsed,
        "clock_ticks_per_second": ticks,
        "main_thread_busy_fraction": main_busy,
        "allocation_busy_fraction": allocation_busy,
        "busy_floor": floor,
    }
    return {"kind": "cpu_bound", "attribution": attribution, "evidence": evidence}


def _cpu_evidence(point, workload, protocol):
    measured = measured_cpu_bottleneck(point, workload, protocol)
    if measured is None:
        raise ValueError("CPU bottleneck requires a sourced busy floor and retained saturated owned-process counters")
    if point["bottleneck"] != measured:
        raise ValueError("CPU bottleneck attribution differs from its measured owned-process counters")


def _owned_gpu_activity(point, workload, protocol):
    """Read a conservative activity lower bound from fresh, owned NVML process samples."""
    identity = point.get("native_identity", {})
    owners = {identity.get("pid"), identity.get("physics_worker", {}).get("pid")}
    owners.discard(None)
    timestamps = {}
    values = []
    observed_times = []
    start_us = int(_stamp(point["started_utc"]).timestamp() * 1000000)
    end_us = int(_stamp(point["completed_utc"]).timestamp() * 1000000)
    for sample in point["samples"]:
        evidence = sample.get("owned_gpu_utilization")
        if evidence is None:
            continue
        if (
            not isinstance(evidence, dict)
            or evidence.get("schema") != "observatory-owned-gpu-utilization-v1"
            or evidence.get("source") != "nvmlDeviceGetProcessUtilization"
        ):
            raise ValueError("owned GPU activity requires retained NVML process counters")
        if identity.get("session") != point["session"] or evidence.get("session") != point["session"] or not owners:
            raise ValueError("owned GPU activity lacks a matching native process identity")
        if evidence.get("gpu_uuid") != workload["components"]["gpu_uuid"]:
            raise ValueError("owned GPU activity belongs to a different device")
        sampled_at = _integer(evidence.get("sampled_at_unix_us"), "NVML query timestamp", 1)
        if not start_us <= sampled_at <= end_us:
            raise ValueError("owned GPU activity query is outside its collection interval")
        processes = evidence.get("process_samples")
        if not isinstance(processes, list) or not processes:
            raise ValueError("owned GPU activity has no process samples")
        activity = []
        seen = set()
        for process in processes:
            pid = _integer(process.get("pid"), "NVML process PID", 1)
            stamp = _integer(process.get("timeStamp"), "NVML process timestamp", 1)
            utilization = _number(process.get("smUtil"), "owned process SM utilization")
            if pid not in owners or pid in seen:
                raise ValueError("owned GPU activity contains an unrelated or repeated process")
            if stamp <= timestamps.get(pid, 0) or utilization > 100:
                raise ValueError("owned GPU activity contains stale timestamps or invalid percent counters")
            if not 0 <= (sampled_at - stamp) / 1000000 <= protocol["max_sample_gap_s"]:
                raise ValueError("owned GPU activity counter is stale or newer than its query")
            timestamps[pid] = stamp
            seen.add(pid)
            activity.append(utilization)
        values.append(max(activity))
        observed_times.append(sample["elapsed_s"])
    if len(values) < protocol["min_samples"]:
        return None
    gaps = [
        observed_times[0] - point["samples"][0]["elapsed_s"],
        point["samples"][-1]["elapsed_s"] - observed_times[-1],
        *[b - a for a, b in zip(observed_times, observed_times[1:], strict=False)],
    ]
    return statistics.median(values) if max(gaps) <= protocol["max_sample_gap_s"] else None


def _point(reference, workload, protocol, now, sourced_protocol):
    path = Path(reference["evidence_path"]).resolve()
    if not path.is_file() or sha256(path) != reference.get("sha256"):
        raise ValueError(f"performance evidence is absent or changed: {path}")
    point = json.loads(path.read_text())
    source = point.get("measurement_source")
    if source is not None:
        original = Path(source["evidence_path"]).resolve()
        if original == path or not original.is_file() or sha256(original) != source.get("sha256"):
            raise ValueError(f"original performance measurement is absent or changed: {original}")
        raw = json.loads(original.read_text())
        if {key: value for key, value in point.items() if key not in ("bottleneck", "measurement_source")} != raw:
            raise ValueError(f"attributed performance evidence altered its original measurement: {path}")
    if point.get("schema") != "observatory-performance-point-v1" or point.get("workload_sha256") != workload["sha256"]:
        raise ValueError(f"performance point belongs to a different workload: {path}")
    if not point.get("point_id") or not point.get("session"):
        raise ValueError(f"performance point lacks point or session identity: {path}")
    started = _stamp(point.get("started_utc"))
    completed = _stamp(point.get("completed_utc"))
    if not started < completed <= now or (now - completed).total_seconds() > protocol["max_evidence_age_s"]:
        raise ValueError(f"performance evidence is stale or has invalid time order: {path}")
    knobs = point.get("knobs", {})
    count = _integer(knobs.get("effective_cpu_count"), "effective_cpu_count", 1)
    affinity = knobs.get("affinity", [])
    if len(affinity) != count or len(set(affinity)) != count or not set(affinity).issubset(workload["components"]["allowed_cpu_ids"]):
        raise ValueError(f"performance affinity differs from the allocated CPUs: {path}")
    if count > workload["components"]["allocated_cpus"]:
        raise ValueError(f"performance point exceeds allocated CPU count: {path}")
    samples = point.get("samples", [])
    if len(samples) < protocol["min_samples"]:
        raise ValueError(f"performance point has insufficient actual samples: {path}")
    for sample in samples:
        for key in ("elapsed_s", "gpu_memory_used_mib", "gpu_utilization_percent", "process_rss_mib"):
            _number(sample.get(key), key)
        _integer(sample.get("frame_number"), "frame_number")
        if sample["gpu_utilization_percent"] > 100:
            raise ValueError(f"GPU utilization sample exceeds percent range: {path}")
        if sample["gpu_memory_used_mib"] <= 0 or sample["process_rss_mib"] <= 0:
            raise ValueError(f"performance point lacks measured process memory: {path}")
    intervals = [b["elapsed_s"] - a["elapsed_s"] for a, b in zip(samples, samples[1:], strict=False)]
    advances = [b["frame_number"] - a["frame_number"] for a, b in zip(samples, samples[1:], strict=False)]
    if any(value <= 0 for value in intervals) or any(value < 0 for value in advances):
        raise ValueError(f"performance samples have non-monotonic time or frame counters: {path}")
    elapsed = samples[-1]["elapsed_s"] - samples[0]["elapsed_s"]
    if elapsed > (completed - started).total_seconds() + protocol["max_sample_gap_s"]:
        raise ValueError(f"performance elapsed time exceeds its collection interval: {path}")
    fps = sum(advances) / elapsed
    vram_headroom = 1 - max(row["gpu_memory_used_mib"] for row in samples) / workload["components"]["gpu_budget_mib"]
    ram_headroom = 1 - max(row["process_rss_mib"] for row in samples) / workload["components"]["memory_limit_mib"]
    checks = {key: point.get("correctness", {}).get(key) is True for key in CORRECTNESS_FIELDS}
    checks.update(
        duration=elapsed >= protocol["min_elapsed_s"],
        frame_progress=sum(advances) >= protocol["min_frame_advances"],
        sample_continuity=max(intervals) <= protocol["max_sample_gap_s"],
        render_rate=fps >= protocol["min_render_fps"],
        vram_headroom=vram_headroom >= protocol["min_vram_headroom_fraction"],
        ram_headroom=ram_headroom >= protocol["min_ram_headroom_fraction"],
    )
    result = {
        "point_id": point["point_id"],
        "session": point["session"],
        "knobs": knobs,
        "elapsed_s": elapsed,
        "first_frame_number": samples[0]["frame_number"],
        "last_frame_number": samples[-1]["frame_number"],
        "frame_advances": sum(advances),
        "render_fps": fps,
        "median_gpu_utilization_percent": statistics.median(row["gpu_utilization_percent"] for row in samples),
        "vram_headroom_fraction": vram_headroom,
        "ram_headroom_fraction": ram_headroom,
        "checks": checks,
        "eligible": all(checks.values()),
        "evidence_path": str(path),
        "sha256": reference["sha256"],
        "started_utc": point["started_utc"],
        "completed_utc": point["completed_utc"],
    }
    result["median_owned_gpu_utilization_percent"] = _owned_gpu_activity(point, workload, protocol)
    result["gpu_utilization_attributable"] = result["median_owned_gpu_utilization_percent"] is not None
    if point.get("bottleneck"):
        bottleneck = point["bottleneck"]
        if bottleneck.get("kind") not in BOTTLENECKS or not bottleneck.get("evidence"):
            raise ValueError(f"performance bottleneck lacks measured attribution: {path}")
        if bottleneck["kind"] == "client_starved":
            _presentation_evidence(bottleneck, workload, fps, protocol, point.get("pacing_observations"))
        elif bottleneck["kind"] == "cpu_bound":
            _cpu_evidence(point, workload, sourced_protocol)
        result["bottleneck"] = bottleneck
        result["bottleneck_validated"] = bottleneck["kind"] in ("client_starved", "cpu_bound")
        if not result["bottleneck_validated"]:
            result["bottleneck_validation_reason"] = "This attribution has no verified counter contract and cannot waive the owned-GPU activity floor."
    return result


def evaluate_profile(points, workload, protocol, now=None):
    """Recompute the operating verdict from independent retained measurement points."""
    if workload != workload_identity(workload.get("components", {})):
        raise ValueError("performance workload digest is invalid")
    parameters = _protocol_values(protocol)
    if workload["components"]["performance_protocol_sha256"] != _digest(protocol):
        raise ValueError("performance protocol differs from the current workload identity")
    now = now or datetime.now(UTC)
    rows = [_point(point, workload, parameters, now, protocol) for point in points]
    if len(rows) < parameters["min_ladder_points"]:
        raise ValueError("performance ladder has fewer than the required distinct points")
    for key in ("point_id", "sha256", "evidence_path"):
        if len({row[key] for row in rows}) != len(rows):
            raise ValueError(f"performance ladder duplicates {key}")
    if len({row["session"] for row in rows}) != 1:
        raise ValueError("performance ladder mixes native sessions")
    if len({row["knobs"]["effective_cpu_count"] for row in rows}) != len(rows):
        raise ValueError("performance ladder repeats the same operating point")
    chronological = sorted(rows, key=lambda row: _stamp(row["started_utc"]))
    if any(_stamp(a["completed_utc"]) > _stamp(b["started_utc"]) for a, b in zip(chronological, chronological[1:], strict=False)):
        raise ValueError("performance ladder evidence intervals overlap")
    if any(a["last_frame_number"] > b["first_frame_number"] for a, b in zip(chronological, chronological[1:], strict=False)):
        raise ValueError("performance ladder reuses or resets native frame counters")
    rows.sort(key=lambda row: row["knobs"]["effective_cpu_count"])
    previous, last = rows[-2:]
    denominator = max(previous["render_fps"], last["render_fps"])
    flat = (
        previous["eligible"]
        and last["eligible"]
        and denominator > 0
        and abs(last["render_fps"] - previous["render_fps"]) / denominator <= parameters["plateau_relative_gain"]
    )
    valid_outputs = [row for row in rows if row["eligible"]]
    best_valid_fps = max((row["render_fps"] for row in valid_outputs), default=0.0)
    plateau_supported = all(
        row.get("bottleneck_validated", False)
        or row["gpu_utilization_attributable"]
        and row["median_owned_gpu_utilization_percent"] >= parameters["min_gpu_utilization_percent"]
        for row in (previous, last)
    )
    # the operating point is the fastest correctness- and resource-valid point; device activity never promotes a slower point over a faster one (the v2 rule once selected 17.8 fps over 55.7 fps because only the saturated point met the activity floor)
    for row in rows:
        utilization = row["gpu_utilization_attributable"] and row["median_owned_gpu_utilization_percent"] >= parameters["min_gpu_utilization_percent"]
        attribution = row.get("bottleneck")
        waiver = flat and plateau_supported and row.get("bottleneck_validated", False)
        if waiver and attribution["kind"] == "client_starved":
            cap = attribution["evidence"]["cap_hz"]
            waiver = abs(row["render_fps"] - cap) / cap <= parameters["plateau_relative_gain"]
        row["utilization_or_measured_plateau"] = utilization or waiver
        row["checks"]["throughput_nonregression"] = best_valid_fps > 0 and row["render_fps"] >= best_valid_fps * (1 - parameters["plateau_relative_gain"])
        row["eligible"] = all(row["checks"].values())
    eligible = [row for row in rows if row["eligible"]]
    selected = None
    if eligible:
        best = max(row["render_fps"] for row in eligible)
        selected = next(row for row in eligible if row["render_fps"] >= best * (1 - parameters["plateau_relative_gain"]))
    # the activity floor is a verdict on the chosen point: a fast point that idles the device is an under-utilization finding to name, not a reason to run slower
    under_utilization = None
    if selected is not None and not selected["utilization_or_measured_plateau"]:
        under_utilization = {
            "candidate": {"point_id": selected["point_id"], **selected["knobs"]},
            "render_fps": selected["render_fps"],
            "median_owned_gpu_utilization_percent": selected["median_owned_gpu_utilization_percent"],
            "floor_percent": parameters["min_gpu_utilization_percent"],
            "bottleneck": selected.get("bottleneck"),
            "ladder_flat": flat,
            "rule": "the operating point keeps the best valid throughput; the missed activity floor with no validated bottleneck on a flat ladder is recorded as an under-utilization incident and the verdict is NO_GO until the bottleneck is named",
        }
    verdict = {
        "schema": "observatory-performance-verdict-v3",
        "verdict": "GO" if selected is not None and under_utilization is None else "NO_GO",
        "workload": workload,
        "protocol": protocol,
        "ladder": rows,
        "plateau": flat,
        "operating_point": {"point_id": selected["point_id"], **selected["knobs"]} if selected is not None and under_utilization is None else None,
        "under_utilization": under_utilization,
        "fidelity_preserved": bool(selected),
        "acceptance_scope": "measured native runtime readiness and performance only",
        "science_acceptance": "pending",
        "limitations": [
            "CPU-affinity ladder retains the existing Kit thread pool and one persistent renderer; a CPU waiver requires owned timestamped saturation counters at each low-utilization plateau point.",
            "A runtime performance verdict does not establish physical, radiometric, mission or full-tour acceptance.",
        ],
    }
    verdict["best_valid_render_fps"] = best_valid_fps
    verdict["selection_rule"] = (
        "Select the best correctness/resource-valid delivered throughput within the protocol plateau tolerance; the owned-device activity floor is judged on the selected point only and can fail the verdict, never swap in a slower point."
    )
    verdict["limitations"].append(
        "Whole-device GPU activity includes co-tenants and is diagnostic; owned NVML SM activity uses the maximum process percentage as a conservative lower bound, never their sum."
    )
    verdict["sha256"] = _digest(verdict)
    return verdict


def validate_profile(verdict, workload, now=None):
    """Reject stale, mismatched or hand-labeled GO receipts before session promotion."""
    if verdict.get("schema") != "observatory-performance-verdict-v3" or verdict.get("verdict") != "GO":
        raise ValueError("performance verdict is absent, legacy or not GO")
    if verdict.get("workload") != workload:
        raise ValueError("performance verdict does not match the complete runtime workload")
    references = [{"evidence_path": row["evidence_path"], "sha256": row["sha256"]} for row in verdict.get("ladder", [])]
    recalculated = evaluate_profile(references, workload, verdict.get("protocol", {}), now)
    if recalculated != verdict:
        raise ValueError("performance verdict differs from its measured evidence")
    if recalculated["verdict"] != "GO":
        raise ValueError("performance evidence does not pass the current operating protocol")
    return recalculated["operating_point"]
