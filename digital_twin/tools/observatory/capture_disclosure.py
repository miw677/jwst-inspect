#!/usr/bin/env python3
"""Headless capture of the VERITAS transfer disclosure on a live session: plays a film script and, at the chapters named, reads the on-screen labels (overlay legend, telemetry with the film chapter, Director mission panel) and captures the application swapchain, each capture with a sidecar."""

import argparse
import hashlib
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

PACKAGE = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PACKAGE / "tools/observatory"))
sys.path.insert(0, str(PACKAGE / "src"))

from control import SessionClient, call  # noqa: E402

from observatory.common import knob  # noqa: E402
from observatory.presentation import VERITAS_TRANSFER_DISCLOSURE  # noqa: E402

READ = r'''
import json
from observatory.runtime import Runtime
r = Runtime.active_instance
def text(name):
    label = getattr(r, name, None)
    return None if label is None else {"text": label.text, "visible": bool(getattr(label, "visible", True))}
film = r.film.state() if getattr(r, "film", None) is not None else None
open(__OUT__, "w").write(json.dumps({"paths_label": text("paths_label"), "telemetry_label": text("telemetry_label"), "mission_label": text("mission_label"), "film": film, "playing": bool(r.playing)}, default=str))
'''


def utc():
    return datetime.now(timezone.utc).isoformat()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--connection", required=True, type=Path)
    parser.add_argument("--out", type=Path, help="evidence folder; default <attempt>/outputs/validation/disclosure_capture/<session>/<UTC stamp>")
    parser.add_argument("--film", default="film_mission_v3")
    parser.add_argument("--chapters", default="ascent,cruise-a", help="film chapter ids to capture at, in order")
    args = parser.parse_args()
    stall_s = knob("OBS_DISCLOSURE_STALL_S", 600.0)
    poll_s = knob("OBS_DISCLOSURE_POLL_S", 2.0)
    settle_s = knob("OBS_DISCLOSURE_SETTLE_S", 8.0)
    connection = json.loads(args.connection.read_text())
    session = connection["session"]
    out = args.out or args.connection.parent / "outputs/validation/disclosure_capture" / session[:8] / datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    out.mkdir(parents=True, exist_ok=True)

    def script(code):
        response = call(args.connection, "simulation.execute_script", {"code": code}, session)
        result = response.get("result", {})
        if response.get("status") != "success" or result.get("status") != "success":
            raise RuntimeError(f"execute_script failed: {json.dumps(response)[:2000]}")
        return result

    def read_state(path):
        script(READ.replace("__OUT__", repr(str(path))))
        return json.loads(path.read_text())

    def capture(name):
        png = out / f"{name}.png"
        if png.exists():
            png.unlink()
        # the swapchain carries every window of the application, so the capture shows the labels as a viewer of the stream sees them
        script(f"import omni.kit.renderer_capture\nomni.kit.renderer_capture.acquire_renderer_capture_interface().capture_next_frame_swapchain({str(png)!r})")
        started = time.monotonic()
        while not png.exists() or png.stat().st_size == 0:
            if time.monotonic() - started > stall_s:
                raise RuntimeError(f"swapchain capture wrote no file within the stall window: {png}")
            time.sleep(poll_s)
        time.sleep(poll_s)
        state = read_state(out / f"{name}.state.json")
        lines = {key: (state[key] or {}).get("text") or "" for key in ("paths_label", "telemetry_label", "mission_label")}
        title = (state.get("film") or {}).get("chapter_title") or ""
        sidecar = {
            "schema": "observatory-disclosure-capture-v1", "utc": utc(), "session": session, "stage": connection["stage"], "film": args.film, "requested_chapter": name,
            "film_chapter_id": (state.get("film") or {}).get("chapter_id"), "film_chapter_title": title, "capture": png.name,
            "capture_sha256": hashlib.sha256(png.read_bytes()).hexdigest(), "capture_bytes": png.stat().st_size, "disclosure": VERITAS_TRANSFER_DISCLOSURE, "labels": state,
            "disclosure_shown": {key: VERITAS_TRANSFER_DISCLOSURE in value for key, value in lines.items()},
            "film_chapter_carries_disclosure": VERITAS_TRANSFER_DISCLOSURE.rstrip(".").split("VERITAS ", 1)[1].lower() in title.lower(),
        }
        (out / f"{name}.sidecar.json").write_text(json.dumps(sidecar, indent=2, default=str))
        print(f"[disclosure capture] {name} chapter={sidecar['film_chapter_id']} shown={sidecar['disclosure_shown']} film_title={sidecar['film_chapter_carries_disclosure']} png={png} sha256={sidecar['capture_sha256'][:12]}", flush=True)
        return sidecar

    print(f"[disclosure start] session={session} film={args.film} chapters={args.chapters} out={out} stall_s={stall_s} poll_s={poll_s} settle_s={settle_s}", flush=True)
    with SessionClient(args.connection, session) as client:
        print(f"[disclosure] paths -> {json.dumps(client.action('paths', {'visible': True}))[:300]}", flush=True)
        print(f"[disclosure] film -> {json.dumps(client.action('film', {'running': True, 'script': args.film}))[:300]}", flush=True)
    results, wanted = [], args.chapters.split(",")
    last_key, changed = None, time.monotonic()
    while wanted:
        film = read_state(out / "poll.json").get("film") or {}
        if not film:
            raise RuntimeError("the film stopped before every requested chapter was captured; read the session log for the failed film action")
        # accepted playback, not wall time, is progress
        key = (film.get("chapter_id"), film.get("phase"), json.dumps(film.get("playback"), sort_keys=True, default=str))
        if key != last_key:
            last_key, changed = key, time.monotonic()
            print(f"[disclosure poll] {utc()} chapter={film.get('chapter')} id={film.get('chapter_id')} phase={film.get('phase')}", flush=True)
        if time.monotonic() - changed > stall_s:
            raise RuntimeError(f"film made no progress for {stall_s} s: {film}")
        if film.get("chapter_id") == wanted[0]:
            time.sleep(settle_s)
            results.append(capture(wanted.pop(0)))
        time.sleep(poll_s)
    with SessionClient(args.connection, session) as client:
        print(f"[disclosure] film stop -> {json.dumps(client.action('film', {'running': False}))[:300]}", flush=True)
    summary = {"utc": utc(), "session": session, "film": args.film, "captures": results,
               "every_label_shows_disclosure": all(all(c["disclosure_shown"].values()) for c in results),
               "every_chapter_carries_disclosure": all(c["film_chapter_carries_disclosure"] for c in results)}
    (out / "summary.json").write_text(json.dumps(summary, indent=2, default=str))
    print(f"[disclosure done] captures={len(results)} labels={summary['every_label_shows_disclosure']} chapters={summary['every_chapter_carries_disclosure']} out={out}", flush=True)
    return 0 if summary["every_label_shows_disclosure"] and summary["every_chapter_carries_disclosure"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
