"""Per-chapter film measurement: an in-session sampler rides a film run and the offline half aggregates it by chapter against the take that ran with the recorder attached."""

import json
import statistics
from pathlib import Path

from observatory.common import knob

SCHEMA = "observatory-film-measurement-v1"
SAMPLE_SCHEMA = "observatory-film-measure-sample-v1"

# runs inside the Kit process through simulation.execute_script; __OUT__ and __GPU__ are substituted before dispatch
SAMPLER_SOURCE = r"""
import json, os, time, threading
import omni.kit.app
from observatory.runtime import Runtime

OUT = "__OUT__"
GPU = "__GPU__"
INTERVAL_S = __INTERVAL__
r = Runtime.active_instance
pids = [os.getpid()] + ([r.physics.process.pid] if getattr(r.physics, "process", None) else [])
try:
    import pynvml
    pynvml.nvmlInit()
    handle = pynvml.nvmlDeviceGetHandleByUUID(GPU.encode("ascii"))
    counter_error = None
except Exception as exc:
    handle = None
    counter_error = f"{type(exc).__name__}: {exc}"
state = {"frames": 0, "last": time.perf_counter(), "walls": [], "stamps": {}, "sub": None, "stop": False}
stream = open(OUT, "a")

def owned_gpu():
    if handle is None:
        return None, f"unavailable: {counter_error}", None
    try:
        raw = pynvml.nvmlDeviceGetProcessUtilization(handle, 0)
    except Exception as exc:
        return None, f"unavailable: {type(exc).__name__}: {exc}", None
    latest = {}
    for sample in raw:
        if sample.pid in pids and sample.timeStamp > state["stamps"].get(sample.pid, 0) and (sample.pid not in latest or sample.timeStamp > latest[sample.pid].timeStamp):
            latest[sample.pid] = sample
    state["stamps"].update({s.pid: s.timeStamp for s in latest.values()})
    fresh = [{name: int(getattr(s, name)) for name in ("pid", "timeStamp", "smUtil", "memUtil")} for s in latest.values()]
    memory = pynvml.nvmlDeviceGetMemoryInfo(handle)
    device = pynvml.nvmlDeviceGetUtilizationRates(handle)
    return ({"schema": "observatory-owned-gpu-utilization-v1", "source": "nvmlDeviceGetProcessUtilization", "session": r.session, "gpu_uuid": GPU, "sampled_at_unix_us": int(time.time() * 1e6), "process_samples": fresh} if fresh else None), ("fresh" if fresh else "no new owned-process sample"), {"device_sm_percent": int(device.gpu), "memory_used_mib": memory.used / 2**20, "memory_total_mib": memory.total / 2**20}

def rss_mib():
    total = 0.0
    for pid in pids:
        try:
            fields = open(f"/proc/{pid}/stat").read().rsplit(")", 1)[1].split()
            total += int(fields[21]) * os.sysconf("SC_PAGE_SIZE") / 2**20
        except OSError:
            pass
    return total

def tick(event):
    if state["stop"]:
        state["sub"] = None
        stream.close()
        return
    state["frames"] += 1
    if getattr(r, "latest_phase_wall_s", None):
        state["walls"].append(dict(r.latest_phase_wall_s))
    now = time.perf_counter()
    if now - state["last"] < INTERVAL_S:
        return
    elapsed = now - state["last"]
    owned, status, device = owned_gpu()
    film = r.film
    chapter = None
    if film is not None and isinstance(getattr(film, "index", None), int) and 0 <= film.index < len(film.chapters):
        chapter = film.chapters[film.index]["id"]
    walls = state["walls"]
    phase = {}
    for name in ("scene", "terrain", "sky", "annotations"):
        values = sorted(w.get(name, 0.0) for w in walls) if walls else []
        phase[name] = {"median_ms": values[len(values) // 2] * 1e3, "p95_ms": values[int(len(values) * 0.95) - 1 if len(values) > 1 else 0] * 1e3} if values else None
    row = {
        "schema": "observatory-film-measure-sample-v1",
        "utc": time.strftime("%Y-%m-%dT%H:%M:%S", time.gmtime()) + f".{int((time.time() % 1) * 1e6):06d}+00:00",
        "session": r.session,
        "chapter": chapter,
        "et": float(r.et),
        "playing": bool(r.playing),
        "rate_s_s": float(r.rate),
        "frames": state["frames"],
        "elapsed_s": elapsed,
        "fps": state["frames"] / elapsed,
        "view_fps": float(r.view.fps),
        "phase_wall_ms": phase,
        "phase_samples": len(walls),
        "owned_gpu_utilization": owned,
        "owned_gpu_counter_status": status,
        "device": device,
        "process_rss_mib": rss_mib(),
        "focus": r.focus,
        "preset": getattr(r, "preset", None),
        "exposure_mode": getattr(r, "exposure_mode", None),
    }
    stream.write(json.dumps(row) + "\n")
    stream.flush()
    state["frames"] = 0
    state["walls"] = []
    state["last"] = now

state["sub"] = omni.kit.app.get_app().get_update_event_stream().create_subscription_to_pop(tick, name="observatory film measure")
r.film_measure_stop = lambda: state.__setitem__("stop", True)
print("film measure sampler armed out=" + OUT + " pids=" + json.dumps(pids) + " nvml=" + ("ready" if handle is not None else counter_error), flush=True)
"""

STOP_SOURCE = r"""
from observatory.runtime import Runtime
r = Runtime.active_instance
stop = getattr(r, "film_measure_stop", None)
if stop is not None:
    stop()
    del r.film_measure_stop
print("film measure sampler stopped", flush=True)
"""


def sampler_source(output, gpu_uuid, interval_s=None):
    """The in-session sampler with its output path, device and cadence substituted."""
    interval = float(knob("OBS_FILM_MEASURE_INTERVAL_S", 1.0) if interval_s is None else interval_s)
    return SAMPLER_SOURCE.replace("__OUT__", str(output)).replace("__GPU__", str(gpu_uuid)).replace("__INTERVAL__", repr(interval))


def read_samples(path):
    rows = []
    for line in Path(path).read_text().splitlines():
        if line.strip():
            rows.append(json.loads(line))
    return rows


def _percentile(values, fraction):
    if not values:
        return None
    ordered = sorted(values)
    index = min(len(ordered) - 1, max(0, int(round(fraction * (len(ordered) - 1)))))
    return float(ordered[index])


def owned_sm(sample):
    """Conservative owned SM activity of one sample: the largest fresh owned-process percentage, never the sum."""
    evidence = sample.get("owned_gpu_utilization")
    if not evidence:
        return None
    return max(float(p["smUtil"]) for p in evidence["process_samples"])


def chapter_windows(timeline):
    """Chapter ids with their UTC start and end stamps from a film run's chapters.json timeline rows."""
    windows = []
    for row in timeline:
        start = row.get("utc_start")
        end = row.get("utc_end")
        if start and end:
            windows.append({"id": row["id"], "start": start, "end": end})
    return windows


def assign_chapter(sample, windows):
    if sample.get("chapter"):
        return sample["chapter"]
    stamp = sample["utc"]
    for window in windows:
        if window["start"] <= stamp <= window["end"]:
            return window["id"]
    return None


def aggregate(samples, windows, floor_fps):
    """Per-chapter statistics of one measurement pass: fps, owned SM, device SM, VRAM, RSS and phase walls, each against the floor."""
    by_chapter = {}
    for sample in samples:
        chapter = assign_chapter(sample, windows)
        if chapter is None:
            continue
        by_chapter.setdefault(chapter, []).append(sample)
    result = {}
    for chapter, rows in by_chapter.items():
        fps = [float(row["fps"]) for row in rows]
        sm = [value for value in (owned_sm(row) for row in rows) if value is not None]
        device = [row["device"]["device_sm_percent"] for row in rows if row.get("device")]
        vram = [row["device"]["memory_used_mib"] for row in rows if row.get("device")]
        phases = {}
        for name in ("scene", "terrain", "sky", "annotations"):
            medians = [row["phase_wall_ms"][name]["median_ms"] for row in rows if row.get("phase_wall_ms", {}).get(name)]
            p95s = [row["phase_wall_ms"][name]["p95_ms"] for row in rows if row.get("phase_wall_ms", {}).get(name)]
            phases[name] = {"median_ms": statistics.median(medians) if medians else None, "p95_ms": max(p95s) if p95s else None}
        result[chapter] = {
            "samples": len(rows),
            "fps": {"min": min(fps), "median": statistics.median(fps), "p95": _percentile(fps, 0.95), "mean": statistics.fmean(fps)},
            "owned_sm_percent": {"median": statistics.median(sm) if sm else None, "p95": _percentile(sm, 0.95), "samples": len(sm)},
            "device_sm_percent": {"median": statistics.median(device) if device else None},
            "vram_used_mib": {"peak": max(vram) if vram else None},
            "process_rss_mib": {"peak": max(float(row["process_rss_mib"]) for row in rows)},
            "phase_wall_ms": phases,
            "playing_always": all(bool(row["playing"]) for row in rows),
            "meets_floor": {"median": statistics.median(fps) >= floor_fps, "min": min(fps) >= floor_fps, "floor_fps": floor_fps},
        }
    return result


def acknowledgement_latencies(activity_rows, run_id):
    """Action acknowledgement latency for the film's own dispatches: accepted stamp minus started stamp, in seconds."""
    from datetime import datetime

    started = {}
    latencies = []
    for row in activity_rows:
        if row.get("event") not in ("action.started", "action.accepted") or row.get("source") != "film":
            continue
        operation = row.get("operation")
        if not operation:
            continue
        stamp = datetime.fromisoformat(row["utc"].replace("Z", "+00:00"))
        if row["event"] == "action.started":
            started[operation] = stamp
        elif row["event"] == "action.accepted" and operation in started:
            latencies.append((stamp - started.pop(operation)).total_seconds())
    return {
        "count": len(latencies),
        "median_s": statistics.median(latencies) if latencies else None,
        "p95_s": _percentile(latencies, 0.95),
        "max_s": max(latencies) if latencies else None,
    }


def compare(detached, attached, floor_fps):
    """Chapter by chapter, the recorder's cost: attached fps against detached fps, and whether each pass meets the floor."""
    chapters = sorted(set(detached) | set(attached))
    rows = {}
    for chapter in chapters:
        d = detached.get(chapter)
        a = attached.get(chapter)
        rows[chapter] = {
            "detached_median_fps": d["fps"]["median"] if d else None,
            "attached_median_fps": a["fps"]["median"] if a else None,
            "recorder_cost_fps": (d["fps"]["median"] - a["fps"]["median"]) if d and a else None,
            "recorder_cost_fraction": (1 - a["fps"]["median"] / d["fps"]["median"]) if d and a and d["fps"]["median"] else None,
            "detached_meets_floor": d["meets_floor"]["median"] if d else None,
            "attached_meets_floor": a["meets_floor"]["median"] if a else None,
            "detached_min_fps": d["fps"]["min"] if d else None,
            "attached_min_fps": a["fps"]["min"] if a else None,
        }
    failing = [c for c, row in rows.items() if row["attached_meets_floor"] is False or row["detached_meets_floor"] is False]
    return {"chapters": rows, "floor_fps": floor_fps, "chapters_below_floor": failing, "verdict": "GO" if not failing and rows else "NO_GO"}
