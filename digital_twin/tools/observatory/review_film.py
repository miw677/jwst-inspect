"""Review a recorded film for freezes, flicker, unplanned cuts, cadence, per-chapter frame rate, Console errors and paused transport; write review.json and contact sheets."""

import argparse
import json
import statistics
import subprocess
import sys
from datetime import datetime
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
from observatory.common import atomic_json, knob, sha256, utc

SCHEMA = "observatory-film-review-v1"


def parse_utc(value):
    return datetime.fromisoformat(value.replace("Z", "+00:00"))


def probe(movie):
    data = json.loads(subprocess.check_output(["ffprobe", "-v", "error", "-show_streams", "-show_format", "-of", "json", str(movie)], text=True))
    stream = next(s for s in data["streams"] if s["codec_type"] == "video")
    num, den = stream["r_frame_rate"].split("/")
    return {
        "width": int(stream["width"]),
        "height": int(stream["height"]),
        "fps": float(num) / float(den),
        "duration_s": float(data["format"]["duration"]),
        "frames": int(stream.get("nb_frames", 0) or 0),
    }


def decode_gray(movie, width):
    """Stream the film as small grayscale frames so per-frame differences are cheap to compute."""
    info = probe(movie)
    scale = width / info["width"]
    height = int(round(info["height"] * scale / 2) * 2)
    command = ["ffmpeg", "-v", "error", "-i", str(movie), "-vf", f"scale={width}:{height},format=gray", "-f", "rawvideo", "-pix_fmt", "gray", "pipe:1"]
    process = subprocess.Popen(command, stdout=subprocess.PIPE)
    size = width * height
    try:
        while True:
            block = process.stdout.read(size)
            if len(block) < size:
                break
            yield np.frombuffer(block, dtype=np.uint8).reshape(height, width)
    finally:
        process.stdout.close()
        process.wait()
    return


def region_box(layout, geometry, scale, shape):
    """Viewport rectangle in downscaled frame pixels from the layout receipt and the recorded window geometry, or the whole frame."""
    if not layout or not geometry:
        return (0, 0, shape[1], shape[0])
    viewport = layout.get("windows", {}).get("viewport")
    if not viewport:
        return (0, 0, shape[1], shape[0])
    x0 = int((geometry["x"] + viewport["x"]) * scale)
    y0 = int((geometry["y"] + viewport["y"]) * scale)
    x1 = int((geometry["x"] + viewport["x"] + viewport["width"]) * scale)
    y1 = int((geometry["y"] + viewport["y"] + viewport["height"]) * scale)
    return (max(0, x0), max(0, y0), min(shape[1], x1), min(shape[0], y1))


def motion_series(movie, layout, geometry, width):
    """Per-frame mean absolute difference for the whole frame and the viewport, plus the fraction of viewport pixels that changed (HUD band excluded)."""
    frames = decode_gray(movie, width)
    previous = None
    whole = []
    view = []
    changed = []
    box = None
    scene = None
    scale = None
    level = knob("OBS_FILM_REVIEW_CHANGE_LEVEL", 8)
    stall_fraction = knob("OBS_FILM_REVIEW_FREEZE_CHANGED_FRACTION", 2e-4)
    # motion is judged over the lit pixels of the scene band, not the whole band: a zoomed-out view is mostly black sky, and the same camera motion moves the same lines whether the viewport fills a panel or the whole display
    lit_fraction = knob("OBS_FILM_REVIEW_FREEZE_LIT_FRACTION", 0.01)
    # a stall is measured against the last frame that visibly differed, so slow real motion accumulates and a frozen view does not
    reference = None
    stalled = []
    returned = []
    before = None
    for frame in frames:
        if scale is None:
            scale = width / probe(movie)["width"]
            box = region_box(layout, geometry, scale, frame.shape)
            # the viewport HUD (frame rate, resolution, memory) changes every frame; the scene band below it is what must move
            band = int((box[3] - box[1]) * knob("OBS_FILM_REVIEW_HUD_BAND_FRACTION", 0.12))
            scene = (box[0], box[1] + band, box[2], box[3])
            if not (box[3] > box[1] and box[2] > box[0]):
                scene = (0, 0, frame.shape[1], frame.shape[0])
        current = frame.astype(np.int16)
        inner_now = current[scene[1] : scene[3], scene[0] : scene[2]]
        if previous is not None:
            delta = np.abs(current - previous)
            whole.append(float(delta.mean()))
            region = delta[box[1] : box[3], box[0] : box[2]] if box[3] > box[1] and box[2] > box[0] else delta
            view.append(float(region.mean()))
            inner = delta[scene[1] : scene[3], scene[0] : scene[2]]
            changed.append(float(np.mean(inner > level)) if inner.size else float(np.mean(region > level)))
            # an isolated spike returns to where it came from: the frame after resembles the frame before
            returned.append(float(np.abs(current - before)[box[1] : box[3], box[0] : box[2]].mean()) if before is not None else None)
            moved = np.abs(inner_now - reference) > level
            since_reference = float(np.mean(moved)) if inner_now.size else 0.0
            lit = int(np.count_nonzero((inner_now > level) | (reference > level)))
            since_reference_lit = float(np.count_nonzero(moved)) / lit if lit else 0.0
            if since_reference > stall_fraction or since_reference_lit > lit_fraction:
                reference = inner_now
                stalled.append(False)
            else:
                stalled.append(True)
        else:
            reference = inner_now
        before = previous
        previous = current
    return {"whole": whole, "viewport": view, "changed": changed, "stalled": stalled, "returned": returned, "box": box, "scene_box": scene, "scale": scale}


def stall_runs(stalled, fps, minimum_s):
    """Contiguous stretches during which the scene band never departed from its reference frame for at least minimum_s seconds."""
    return runs_below([0.0 if flag else 1.0 for flag in stalled], 0.5, fps, minimum_s)


def runs_below(values, threshold, fps, minimum_s):
    """Contiguous stretches where the value stays under the threshold for at least minimum_s seconds."""
    runs = []
    start = None
    for index, value in enumerate(values):
        if value < threshold:
            if start is None:
                start = index
        elif start is not None:
            if (index - start) / fps >= minimum_s:
                runs.append({"start_s": start / fps, "end_s": index / fps, "duration_s": (index - start) / fps})
            start = None
    if start is not None and (len(values) - start) / fps >= minimum_s:
        runs.append({"start_s": start / fps, "end_s": len(values) / fps, "duration_s": (len(values) - start) / fps})
    return runs


def spikes(values, factor, floor, returned=None, return_fraction=0.5):
    """Isolated flicker: a frame difference above the threshold whose following frame returns close to the frame before it; sustained motion is not flicker."""
    median = statistics.median(values) if values else 0.0
    threshold = max(median * factor, floor)
    rows = []
    for index, value in enumerate(values):
        if value <= threshold:
            continue
        back = returned[index + 1] if returned is not None and index + 1 < len(returned) else None
        if returned is not None and (back is None or back > value * return_fraction):
            continue
        rows.append({"frame": index + 1, "mad": value, "threshold": threshold, "returned_mad": back})
    return rows, median, threshold


TRANSITION_ACTIONS = ("seek", "reseed", "mission", "encounter")
PLANNED_CUT_ACTIONS = ("exposure", "sky", "frame", "curtain", *TRANSITION_ACTIONS)


def split_planned_cuts(cuts, toggles, fps, window_s, lead_s=0.0):
    """A cut that lands within the window after a scripted exposure, sky or frame toggle is the toggle showing on screen; the lead absorbs the clock skew between the activity stamp and the capture's frame index; every other cut is unplanned."""
    planned, unplanned = [], []
    for cut in cuts:
        at = cut["frame"] / fps
        toggle = next((row for row in toggles if -lead_s <= at - row["film_s"] <= window_s), None)
        if toggle is None:
            unplanned.append(cut)
        else:
            planned.append({**cut, "film_s": at, "toggle": toggle})
    return unplanned, planned


def scene_cuts(values, threshold, returned, return_fraction=0.5, quiet_fraction=0.25):
    """A cut: one frame difference above the threshold between quiet neighbours whose following frame does not return to the earlier image; fast continuous motion has loud neighbours and a flash returns."""
    rows = []
    for index, value in enumerate(values):
        if value <= threshold:
            continue
        before = values[index - 1] if index else 0.0
        after = values[index + 1] if index + 1 < len(values) else 0.0
        back = returned[index + 1] if index + 1 < len(returned) else None
        if before > threshold * quiet_fraction or after > threshold * quiet_fraction:
            continue
        if back is not None and back <= value * return_fraction:
            continue
        rows.append({"frame": index + 1, "mad": value, "threshold": threshold, "returned_mad": back})
    return rows


def transition_pause(sample, chapters):
    """Recognize an actions-phase pause in a scripted epoch or owner transition that resumes play."""
    film = sample["state"].get("film") or {}
    chapter = next((row for row in chapters if row["id"] == film.get("chapter_id")), None)
    if film.get("phase") != "actions" or chapter is None:
        return False
    actions = [name for name, _ in chapter["actions"]]
    return any(name in TRANSITION_ACTIONS and "play" in actions[index + 1:] for index, name in enumerate(actions))


def encounter_completion_pause(sample, declarations, chapters, clock_slack_s):
    """Recognize only the measured boundary of a fully completed scripted survey and retreat."""
    state = sample["state"]
    film = state.get("film") or {}
    if film.get("phase") not in ("waiting", "dwelling"):
        return False
    declaration = next((row for row in declarations if row["id"] == film.get("chapter_id")), {})
    if declaration.get("until") != {"kind": "encounter_packet", "key": "status", "equals": "complete"}:
        return False
    chapter = next((row for row in chapters if row["id"] == film.get("chapter_id")), {})
    completion = chapter.get("encounter_completion") or {}
    packet = (state.get("encounter") or {}).get("packet") or {}
    evidence = packet.get("evidence") or {}
    try:
        counts = [completion["survey_pass"], completion["survey_passes"], evidence["survey_pass"], evidence["survey_passes"]]
        angles = [completion["actual_survey_angle_rad"], completion["required_survey_angle_rad"], completion["angle_tolerance_rad"], evidence["actual_survey_angle_rad"]]
        if not np.isfinite([*counts, *angles]).all() or not completion["survey_pass"] >= completion["survey_passes"] > 0:
            return False
        if counts[:2] != counts[2:] or not angles[1] > angles[2] >= 0 or angles[0] < angles[1] - angles[2] or angles[3] != angles[0]:
            return False
        return bool(
            chapter.get("outcome") == "completed"
            and completion.get("status") == packet.get("status") == "complete"
            and completion.get("phase") == packet.get("phase") == "retreat"
            and not completion.get("reason") and completion.get("abort_events") == 0
            and not packet.get("reason") and not any(row.get("event") == "abort" for row in packet.get("events", []))
            and completion["epoch_tdb_s"] == packet["et"] == state["et"]
            and abs(sample["recording_elapsed_s"] - chapter["film_end_s"]) <= clock_slack_s
        )
    except (KeyError, TypeError, ValueError):
        return False


def playback_review(samples, first_dwell, playback, chapters=()):
    """Check declared chapter rates, allowing only their scripted rate changes during the actions phase."""
    if not playback:
        return {"declared_rate_s_per_s": None, "samples": 0, "off_rate_samples": [], "problems": ["film script declares no playback rate"]}
    rate = float(playback["rate_s_per_s"])
    chapter_rates = {}
    expected = rate
    for chapter in chapters:
        transitions = {expected}
        for action, params in chapter["actions"]:
            if action == "rate":
                expected = float(params["value"])
                transitions.add(expected)
        chapter_rates[chapter["id"]] = {"dwell": expected, "actions": transitions}
    rows = [s for s in samples if first_dwell is not None and s["recording_elapsed_s"] >= first_dwell and s["state"].get("rate_s_s") is not None]
    off = []
    for sample in rows:
        film = sample["state"].get("film") or {}
        chapter = chapter_rates.get(film.get("chapter_id"))
        allowed = chapter["actions"] if chapter and film.get("phase") == "actions" else {chapter["dwell"] if chapter else rate}
        if not any(abs(float(sample["state"]["rate_s_s"]) - value) <= 1e-9 for value in allowed):
            off.append(round(sample["recording_elapsed_s"], 2))
    problems = []
    if not rows:
        problems.append("no state sample reported the transport rate during the film")
    if off:
        problems.append(f"{len(off)} state samples ran off their declared chapter playback rate")
    return {"declared_rate_s_per_s": rate, "chapter_rates_s_per_s": {key: value["dwell"] for key, value in chapter_rates.items()}, "label": playback.get("label"), "samples": len(rows), "off_rate_samples": off[:50], "problems": problems}


def sky_review(timeline, script=None):
    """Check the observed sky against every chapter declared by the selected film script."""
    rows = [row for row in timeline if row.get("sky")]
    problems = []
    if not rows:
        problems.append("no chapter recorded its sky state; the sky rule was not exercised")
        return {"chapters": [], "roles": {}, "problems": problems}
    roles = {}
    for row in rows:
        roles[row["sky"]["role"]] = roles.get(row["sky"]["role"], 0) + 1
        if row["sky"]["observed"] != row["sky"]["expected"]:
            problems.append(f"chapter {row['id']} ended under {row['sky']['observed']} against the script's {row['sky']['expected']}")
    if not script or not script.get("sky_states"):
        problems.append("no declared script sky states; the sky contract cannot be verified")
    else:
        expected = script["sky_states"]
        if [row["id"] for row in rows] != [row["id"] for row in expected]:
            problems.append("recorded sky chapters do not match the declared script order and count")
        for declaration in expected:
            wanted = {"camera": declaration["camera"], "enhanced_sky": declaration["enhanced_sky"]}
            for row in (row for row in rows if row["id"] == declaration["id"]):
                if row["sky"]["role"] != declaration["role"] or row["sky"]["expected"] != wanted:
                    problems.append(f"chapter {row['id']} sky receipt differs from the declared script")
    return {"chapters": [{"id": row["id"], **row["sky"]} for row in rows], "roles": roles, "problems": problems}


def chapter_windows(timeline, recording_start):
    """Chapter start and end as film seconds relative to the recording start."""
    rows = []
    for row in timeline:
        if "utc_start" not in row:
            continue
        start = (parse_utc(row["utc_start"]) - recording_start).total_seconds()
        end = (parse_utc(row["utc_end"]) - recording_start).total_seconds() if row.get("utc_end") else None
        rows.append({**row, "film_start_s": start, "film_end_s": end})
    return rows


def fps_per_chapter(samples, chapters, floor):
    result = []
    for chapter in chapters:
        values = []
        for sample in samples:
            t = sample["recording_elapsed_s"]
            if t >= chapter["film_start_s"] and (chapter["film_end_s"] is None or t <= chapter["film_end_s"]):
                fps = sample["state"].get("diagnostics", {}).get("render", {}).get("fps")
                if fps is not None:
                    values.append(float(fps))
        ordered = sorted(values)
        row = {"chapter": chapter["id"], "title": chapter["title"], "samples": len(values)}
        if values:
            # the floor is a rate, judged on a low percentile of the chapter's one-hertz samples and not on the single sample that catches an origin jump or an asset switch-in; the minimum is still reported
            percentile = float(knob("OBS_FILM_FPS_FLOOR_PERCENTILE", 10.0))
            floor_value = ordered[min(len(ordered) - 1, int(round(percentile / 100.0 * (len(ordered) - 1))))]
            row.update(
                min=ordered[0],
                floor_percentile=percentile,
                floor_value=floor_value,
                median=statistics.median(values),
                p95=ordered[min(len(ordered) - 1, int(round(0.95 * (len(ordered) - 1))))],
                max=ordered[-1],
                meets_floor=floor_value >= floor,
            )
        else:
            row.update(meets_floor=False)
        result.append(row)
    return result


def contact_sheets(movie, out, chapters, step_s, columns, rows, tile_width):
    """Frames every step_s and at every chapter boundary, tiled with time and chapter labels."""
    info = probe(movie)
    times = sorted(
        {round(t, 2) for t in np.arange(0.0, info["duration_s"], step_s)} | {round(c["film_start_s"], 2) for c in chapters if c["film_start_s"] >= 0}
    )
    tile_height = int(round(tile_width * info["height"] / info["width"]))
    font = ImageFont.load_default()
    sheets = []
    per_sheet = columns * rows
    for sheet_index in range(0, len(times), per_sheet):
        batch = times[sheet_index : sheet_index + per_sheet]
        sheet = Image.new("RGB", (columns * tile_width, rows * (tile_height + 16)), (18, 18, 18))
        draw = ImageDraw.Draw(sheet)
        for position, t in enumerate(batch):
            raw = subprocess.run(
                [
                    "ffmpeg",
                    "-v",
                    "error",
                    "-ss",
                    f"{t:.3f}",
                    "-i",
                    str(movie),
                    "-frames:v",
                    "1",
                    "-vf",
                    f"scale={tile_width}:{tile_height}",
                    "-f",
                    "image2pipe",
                    "-vcodec",
                    "png",
                    "pipe:1",
                ],
                stdout=subprocess.PIPE,
                check=True,
            ).stdout
            if not raw:
                continue
            from io import BytesIO

            tile = Image.open(BytesIO(raw)).convert("RGB")
            x = (position % columns) * tile_width
            y = (position // columns) * (tile_height + 16)
            sheet.paste(tile, (x, y + 16))
            chapter = next((c["id"] for c in chapters if c["film_start_s"] <= t and (c["film_end_s"] is None or t < c["film_end_s"])), "")
            draw.text((x + 4, y + 2), f"t={t:7.2f}s  {chapter}", fill=(118, 185, 0), font=font)
        path = out / f"sheet_{sheet_index // per_sheet:02d}.png"
        sheet.save(path)
        sheets.append({"path": str(path), "times_s": batch, "sha256": sha256(path)})
        print(f"Film review contact sheet {path} frames={len(batch)}", flush=True)
    return sheets


def read_activity(activity_path, chapters, recording_start):
    """Cancellations, failures and the scripted toggles (exposure, sky, frame, curtain) inside the film's span, with each toggle's time on the recording clock."""
    cancelled, failed_actions, toggles, captures = [], [], [], []
    if activity_path and Path(activity_path).exists() and chapters:
        start = chapters[0]["utc_start"]
        end = chapters[-1].get("utc_end") or utc()
        with Path(activity_path).open() as stream:
            for line in stream:
                try:
                    row = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if start <= row.get("utc", "") <= end:
                    if row.get("event") == "action.cancelled":
                        cancelled.append(row)
                    if row.get("event") == "action.failed":
                        failed_actions.append(row)
                    if row.get("event") == "action.completed" and row.get("action") in PLANNED_CUT_ACTIONS:
                        toggles.append({"action": row["action"], "film_s": (parse_utc(row["utc"]) - recording_start).total_seconds(), "utc": row["utc"]})
                    if row.get("action") == "capture" or row.get("event") in ("capture.completed", "capture.camera_bound", "transport.hold.acquired", "transport.hold.released"):
                        captures.append(row)
    return cancelled, failed_actions, toggles, captures


def capture_review(events, recording_start, script):
    """Allow only bounded holds and camera cuts from completed film captures with verified retained files."""
    intervals, toggles, problems, observed = [], [], [], []
    declared = [(chapter["id"], params.get("camera_path")) for chapter in (script or {}).get("chapters", []) for name, params in chapter["actions"] if name == "capture"]
    for start in (row for row in events if row.get("event") == "action.started" and row.get("action") == "capture" and row.get("source") == "film"):
        operation = start["operation"]
        film = start.get("before", {}).get("film") or {}
        camera = start.get("params", {}).get("camera_path")
        observed.append((film.get("chapter_id"), camera))
        try:
            if not script or film.get("id") != script.get("film") or observed[-1] not in declared:
                raise ValueError("capture does not belong to a declared action in this film")
            terminal = [row for row in events if row.get("operation") == operation and row.get("event") in ("action.completed", "action.failed", "action.cancelled")]
            if len(terminal) != 1 or terminal[0]["event"] != "action.completed" or terminal[0].get("status") != "success":
                raise ValueError("capture operation did not complete successfully")
            end = terminal[0]
            within = [row for row in events if start["utc"] <= row["utc"] <= end["utc"]]
            manifest_path = Path(end["result"]["manifest"])
            completed = [row for row in within if row.get("event") == "capture.completed" and row.get("manifest") == str(manifest_path)]
            holds = [row for row in within if row.get("event") == "transport.hold.acquired" and row.get("owner") == "scientific_capture"]
            if len(completed) != 1 or len(holds) != 1:
                raise ValueError("capture has no unique completed payload and acquired hold")
            held = holds[0]
            released = [row for row in within if row.get("event") == "transport.hold.released" and row.get("token") == held["token"] and row.get("owner") == "scientific_capture"]
            if len(released) != 1 or not held["utc"] <= completed[0]["utc"] <= released[0]["utc"]:
                raise ValueError("capture hold was not released after successful persistence")
            manifest = json.loads(manifest_path.read_text())
            if not manifest.get("status", "").startswith("captured;") or not manifest.get("files"):
                raise ValueError("capture manifest contains no successful scientific payload")
            paths = set()
            for item in manifest["files"]:
                path = Path(item["path"]).resolve()
                if not path.is_relative_to(manifest_path.parent.resolve()) or path in paths or path.stat().st_size != item["bytes"] or sha256(path) != item["sha256"]:
                    raise ValueError(f"capture output missing, repeated or changed: {path}")
                paths.add(path)
            state_path = manifest_path.parent / "state.json"
            if state_path.resolve() not in paths:
                raise ValueError("capture metadata is not bound by its file manifest")
            state = json.loads(state_path.read_text())
            if state["identity"]["session"] != script["session"] or camera is not None and state["camera"]["path"] != camera:
                raise ValueError("capture belongs to another native session or camera")
            required = ("rgb", "distance_to_camera", "semantic_segmentation", "instance_segmentation", "CameraParams")
            if any(not any(f"annotators_{name}_" in path.name for path in paths) for name in required):
                raise ValueError("capture lacks required scientific channels")
            if camera and state["snapshot"]["et"] != state["camera"]["composite_epoch"]["et"]:
                raise ValueError("capture camera and physics epochs disagree")
            bound = [row for row in within if row.get("event") == "capture.camera_bound" and row.get("camera") == camera and held["utc"] <= row["utc"] <= completed[0]["utc"]]
            if camera and len(bound) != 1:
                raise ValueError("capture has no unique mounted-camera binding")
            evidence = {"operation": operation, "chapter": film["chapter_id"], "manifest": str(manifest_path), "manifest_sha256": sha256(manifest_path), "hold_token": held["token"]}
            intervals.append({**evidence, "start_s": (parse_utc(held["utc"]) - recording_start).total_seconds(), "end_s": (parse_utc(released[0]["utc"]) - recording_start).total_seconds()})
            for row, name in [(row, "capture.camera_bound") for row in bound] + ([(released[0], "capture.camera_restored")] if camera else []):
                toggles.append({**evidence, "action": name, "film_s": (parse_utc(row["utc"]) - recording_start).total_seconds(), "utc": row["utc"], "timestamp_basis": row["event"]})
        except (OSError, ValueError, KeyError, TypeError) as error:
            problems.append(f"capture {operation} has no verified hold exemption: {error}")
    if observed != declared:
        problems.append("recorded capture actions do not match the declared script order and count")
    return {"intervals": intervals, "toggles": toggles, "problems": problems}


def split_capture_holds(runs, intervals, minimum_s, clock_slack_s=0.0):
    """Subtract verified capture holds while retaining any unexplained portions of a longer freeze."""
    unexplained, held = [], []
    for run in runs:
        portions = [(run["start_s"], run["end_s"])]
        for interval in intervals:
            remaining = []
            for start, end in portions:
                left, right = max(start, interval["start_s"] - clock_slack_s), min(end, interval["end_s"] + clock_slack_s)
                if right <= left:
                    remaining.append((start, end))
                    continue
                held.append({"start_s": left, "end_s": right, "duration_s": right - left, "capture": interval})
                remaining.extend([(start, left), (right, end)])
            portions = remaining
        unexplained.extend({**run, "start_s": start, "end_s": end, "duration_s": end - start} for start, end in portions if end - start >= minimum_s)
    return unexplained, held


def review(film_dir, film_run_dir, activity_path, layout_path, output=None):
    film_dir = Path(film_dir)
    movie = film_dir / "isaac.mp4"
    recording = json.loads((film_dir / "recording.json").read_text())
    if not movie.is_file():
        raise FileNotFoundError(f"no finished film at {movie}; recording status={recording.get('status')} failure={recording.get('failure')}")
    samples = [json.loads(line) for line in (film_dir / "state_samples.jsonl").read_text().splitlines() if line.strip()]
    alerts = (
        [json.loads(line) for line in (film_dir / "console_alerts.jsonl").read_text().splitlines() if line.strip()]
        if (film_dir / "console_alerts.jsonl").exists()
        else []
    )
    recording_start = parse_utc(recording["utc"])
    timeline = [json.loads(line) for line in (Path(film_run_dir) / "timeline.jsonl").read_text().splitlines() if line.strip()]
    film_result = json.loads((Path(film_run_dir) / "result.json").read_text()) if (Path(film_run_dir) / "result.json").exists() else {"status": "missing"}
    script = json.loads((Path(film_run_dir) / "chapters.json").read_text()) if (Path(film_run_dir) / "chapters.json").exists() else None
    chapters = chapter_windows(timeline, recording_start)
    cancelled, failed_actions, toggles, capture_events = read_activity(activity_path, chapters, recording_start)
    captures = capture_review(capture_events, recording_start, script)
    toggles.extend(captures["toggles"])
    curtain_events = [row for row in toggles if row["action"] == "curtain"]
    layout = json.loads(Path(layout_path).read_text()) if layout_path and Path(layout_path).exists() else None
    info = probe(movie)
    out = Path(output) if output else film_dir / "review"
    out.mkdir(parents=True, exist_ok=True)
    print(
        f"Film review start movie={movie} duration_s={info['duration_s']:.1f} fps={info['fps']:.2f} chapters={len(chapters)} samples={len(samples)}", flush=True
    )
    motion = motion_series(movie, layout, recording.get("window"), knob("OBS_FILM_REVIEW_WIDTH_PX", 640))
    freeze_s = knob("OBS_FILM_REVIEW_FREEZE_S", 0.5)
    freeze_changed = knob("OBS_FILM_REVIEW_FREEZE_CHANGED_FRACTION", 2e-4)
    stalls = stall_runs(motion["stalled"], info["fps"], freeze_s)
    # the recorder's lead before the first chapter and its tail after the last are static by design and are reported, not counted
    lead_s = float(chapters[0]["film_start_s"]) if chapters else 0.0
    film_end_s = next((row["film_end_s"] for row in reversed(chapters) if row.get("film_end_s") is not None), None)
    # a stall that straddles a film edge counts only for the part inside the film; the static lead and tail are the recorder's, not the film's
    freezes = []
    lead_tail = []
    curtains = []
    curtain_window_s = float(knob("OBS_FILM_REVIEW_CURTAIN_WINDOW_S", 1.0))
    curtain_lead_s = float(knob("OBS_FILM_REVIEW_TOGGLE_LEAD_S", 0.25))
    stalls, capture_holds = split_capture_holds(stalls, captures["intervals"], freeze_s, curtain_lead_s)
    for run in stalls:
        start = max(run["start_s"], lead_s)
        end = min(run["end_s"], film_end_s) if film_end_s is not None else run["end_s"]
        if end - start < freeze_s:
            lead_tail.append(run)
            continue
        # the film's planned curtain holds the viewport black for a few frames while the camera moves underneath; a stall that starts inside a curtain window is the curtain, not a freeze
        curtain = next((row for row in curtain_events if -curtain_lead_s <= start - row["film_s"] <= curtain_window_s), None)
        if curtain is not None:
            curtains.append({**run, "start_s": start, "end_s": end, "duration_s": end - start, "curtain": curtain})
        else:
            freezes.append({**run, "start_s": start, "end_s": end, "duration_s": end - start})
    flicker, median_mad, flicker_threshold = spikes(
        motion["viewport"],
        knob("OBS_FILM_REVIEW_FLICKER_FACTOR", 12.0),
        knob("OBS_FILM_REVIEW_FLICKER_FLOOR_MAD", 12.0),
        motion["returned"],
        knob("OBS_FILM_REVIEW_FLICKER_RETURN_FRACTION", 0.5),
    )
    # a spike whose next frame returns to the earlier image is a flash and is already in flicker; a cut is a jump that stays; the film blends every camera move, so the only planned cuts are the scripted exposure, sky and frame toggles
    cut_threshold = knob("OBS_FILM_REVIEW_CUT_MAD", 40.0)
    cuts = scene_cuts(
        motion["viewport"],
        cut_threshold,
        motion["returned"],
        knob("OBS_FILM_REVIEW_FLICKER_RETURN_FRACTION", 0.5),
        knob("OBS_FILM_REVIEW_CUT_QUIET_FRACTION", 0.25),
    )
    floor = knob("OBS_FILM_FPS_FLOOR", 30.0)
    chapter_fps = fps_per_chapter(samples, chapters, floor)
    first_dwell = None
    for row in timeline:
        if row.get("utc_start"):
            first_dwell = (parse_utc(row["utc_start"]) - recording_start).total_seconds() + knob("OBS_FILM_REVIEW_PLAY_GRACE_S", 3.0)
            break
    paused = [
        s["recording_elapsed_s"]
        for s in samples
        if first_dwell is not None and s["recording_elapsed_s"] >= first_dwell and not s["state"].get("playing", False)
        and not transition_pause(s, script.get("chapters", []) if script else [])
        and not encounter_completion_pause(s, script.get("chapters", []) if script else [], chapters, curtain_lead_s)
    ]
    transition_pauses = [s["recording_elapsed_s"] for s in samples if not s["state"].get("playing", False) and transition_pause(s, script.get("chapters", []) if script else [])]
    completion_pauses = [s["recording_elapsed_s"] for s in samples if not s["state"].get("playing", False) and encounter_completion_pause(s, script.get("chapters", []) if script else [], chapters, curtain_lead_s)]
    cuts, planned_cuts = split_planned_cuts(
        cuts, toggles, info["fps"], knob("OBS_FILM_REVIEW_TOGGLE_WINDOW_S", 1.0), knob("OBS_FILM_REVIEW_TOGGLE_LEAD_S", 0.25)
    )
    console_errors = recording.get("console_during", {}).get("error", 0) + sum(1 for a in alerts if a.get("severity") == "error")
    cadence = recording.get("cadence", {})
    sheets = contact_sheets(
        movie,
        out,
        chapters,
        knob("OBS_FILM_REVIEW_SHEET_STEP_S", 2.0),
        knob("OBS_FILM_REVIEW_SHEET_COLUMNS", 4),
        knob("OBS_FILM_REVIEW_SHEET_ROWS", 3),
        knob("OBS_FILM_REVIEW_TILE_WIDTH_PX", 480),
    )
    problems = []
    if recording.get("status") != "recorded":
        problems.append(f"recording status {recording.get('status')}: {recording.get('failure')}")
    if recording.get("capture_mode") != "display":
        problems.append(f"capture mode {recording.get('capture_mode')} is not the full display")
    if film_result.get("status") != "completed":
        problems.append(f"film run status {film_result.get('status')}: {film_result.get('error') or film_result.get('reason')}")
    if freezes:
        problems.append(
            f"{len(freezes)} freeze(s) longer than {freeze_s} s in the viewport scene band; first at {freezes[0]['start_s']:.2f} s for {freezes[0]['duration_s']:.2f} s"
        )
    if flicker:
        problems.append(
            f"{len(flicker)} flicker spike(s) above {flicker_threshold:.1f} MAD; first at frame {flicker[0]['frame']} ({flicker[0]['frame'] / info['fps']:.2f} s)"
        )
    if cuts:
        problems.append(f"{len(cuts)} unplanned cut(s) above {cut_threshold} MAD")
    if console_errors:
        problems.append(f"{console_errors} Console error(s) during the film")
    if cancelled:
        problems.append(f"{len(cancelled)} action.cancelled event(s) during the film")
    if failed_actions:
        problems.append(f"{len(failed_actions)} action.failed event(s) during the film")
    if paused:
        problems.append(f"transport not playing in {len(paused)} state sample(s); first at {paused[0]:.1f} s")
    low = [row for row in chapter_fps if not row.get("meets_floor")]
    cotenant_samples = [s["recording_elapsed_s"] for s in samples if s.get("gpu_cotenants")]
    cotenant_names = sorted({f"{row['user']}:{row['name']}" for s in samples for row in s.get("gpu_cotenants", [])})
    if low:
        shared = f"; the card had other tenants in {len(cotenant_samples)} of {len(samples)} samples ({', '.join(cotenant_names)})" if cotenant_samples else ""
        finding = (
            "rendered fps under the floor in chapters: "
            + ", ".join(f"{row['chapter']} (p{row.get('floor_percentile', 0):.0f} {row.get('floor_value')}, min {row.get('min')})" for row in low)
            + shared
        )
        # the floor is reported per chapter and gates the verdict only when OBS_FILM_FPS_GATING is set (default off): a path-traced chapter renders under 30 fps by design
        if int(knob("OBS_FILM_FPS_GATING", 0)):
            problems.append(finding)
        else:
            print(f"fps floor finding reported, not gating (OBS_FILM_FPS_GATING=0): {finding}", flush=True)
    if (
        cadence
        and cadence.get("dup_fraction") is not None
        and (cadence["dup_fraction"] > cadence["max_dup_fraction"] or cadence["drop_fraction"] > cadence["max_drop_fraction"])
    ):
        problems.append(f"capture cadence dup={cadence['dup_fraction']:.4f} drop={cadence['drop_fraction']:.4f} above the floors")
    problems.extend(captures["problems"])
    sky = sky_review(timeline, script)
    problems.extend(sky["problems"])
    playback = playback_review(samples, first_dwell, script.get("playback") if script else None, script.get("chapters", []) if script else [])
    problems.extend(playback["problems"])
    if layout is None:
        problems.append("no layout receipt; the Console, Content and Director contract was not verified")
    elif layout.get("status") != "applied":
        problems.append(f"layout receipt status {layout.get('status')}")
    elif layout.get("mode", "application") == "graphics" and not layout.get("hide_ui", {}).get("detected"):
        problems.append("graphics cut recorded without Kit hide-UI")
    result = {
        "schema": SCHEMA,
        "utc": utc(),
        "movie": {"path": str(movie), "sha256": recording.get("sha256"), **info},
        "recording": {
            key: recording.get(key) for key in ("status", "failure", "capture_mode", "display", "cadence", "rendered_fps", "console_during", "state_samples")
        },
        "film_run": {"directory": str(film_run_dir), "status": film_result.get("status"), "chapters": len(chapters)},
        "chapters": chapters,
        "fps_per_chapter": chapter_fps,
        "fps_floor": floor,
        "card_tenancy": {
            "samples_with_cotenants": len(cotenant_samples),
            "samples": len(samples),
            "cotenants": cotenant_names,
            "first_s": cotenant_samples[0] if cotenant_samples else None,
        },
        "motion": {
            "viewport_box_px": motion["box"],
            "analysis_scale": motion["scale"],
            "median_viewport_mad": median_mad,
            "scene_box_px": motion["scene_box"],
            "median_changed_fraction": statistics.median(motion["changed"]) if motion["changed"] else None,
            "freeze_threshold_changed_fraction": freeze_changed,
            "freeze_minimum_s": freeze_s,
            "curtains": curtains,
            "scientific_capture_holds": capture_holds,
            "capture_clock_slack_s": curtain_lead_s,
            "freeze_rule": "scene band never departs from its last visibly different frame; slow continuous motion accumulates and is not a freeze",
            "lead_tail_static": lead_tail,
            "lead_s": lead_s,
            "film_end_s": film_end_s,
            "freezes": freezes,
            "flicker_threshold_mad": flicker_threshold,
            "flicker": flicker[: knob("OBS_FILM_REVIEW_MAX_LISTED", 50)],
            "cut_threshold_mad": cut_threshold,
            "cuts": cuts[: knob("OBS_FILM_REVIEW_MAX_LISTED", 50)],
            "planned_cuts": planned_cuts[: knob("OBS_FILM_REVIEW_MAX_LISTED", 50)],
            "toggles": toggles,
            "frames_analyzed": len(motion["viewport"]),
        },
        "console_errors": console_errors,
        "console_alerts": len(alerts),
        "cancelled_actions": len(cancelled),
        "failed_actions": len(failed_actions),
        "paused_samples": len(paused),
        "scripted_transition_paused_samples": transition_pauses,
        "verified_encounter_completion_paused_samples": completion_pauses,
        "layout": {
            "path": str(layout_path) if layout_path else None,
            "status": layout.get("status") if layout else None,
            "mode": layout.get("mode", "application") if layout else None,
        },
        "sky": sky,
        "scientific_captures": captures,
        "playback": playback,
        "contact_sheets": sheets,
        "visual_review": {"status": "pending", "notes": "the operator inspects every contact sheet and records findings here"},
        "problems": problems,
        "status": "passed" if not problems else "failed",
    }
    np.save(out / "viewport_mad.npy", np.asarray(motion["viewport"], dtype=np.float32))
    np.save(out / "viewport_changed_fraction.npy", np.asarray(motion["changed"], dtype=np.float32))
    atomic_json(out / "review.json", result)
    print(
        f"Film review finished status={result['status']} problems={len(problems)} freezes={len(freezes)} flicker={len(flicker)} console_errors={console_errors} cancelled={len(cancelled)} paused={len(paused)} sheets={len(sheets)} review={out / 'review.json'}",
        flush=True,
    )
    for problem in problems:
        print(f"Film review problem: {problem}", flush=True)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--film", type=Path, required=True, help="recorder output directory holding isaac.mp4 and recording.json")
    parser.add_argument("--film-run", type=Path, required=True, help="runtime film directory holding timeline.jsonl and result.json")
    parser.add_argument("--activity", type=Path, help="runtime activity.jsonl for cancellation and failure counts")
    parser.add_argument("--layout", type=Path, help="film_layout.json receipt from the session")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    result = review(args.film, args.film_run, args.activity, args.layout, args.output)
    raise SystemExit(0 if result["status"] == "passed" else 1)
