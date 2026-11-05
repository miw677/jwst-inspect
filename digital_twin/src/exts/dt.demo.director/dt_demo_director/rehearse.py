"""Rehearsal scripts: deterministic sequences of stage opens, presets, transport, and seeks that the proof clips record and the operator can replay from one command."""
from __future__ import annotations

import asyncio
import contextlib
import os
import time
from pathlib import Path

import carb
import omni.kit.app


def knob(name: str, default: str) -> str:
    return os.environ.get(name, default)


FLIGHT_STAGE_ROOT = Path(knob("DT_FLIGHT_STAGE_ROOT", "/data/shared/assets/digital_twin/flight_stages/versions/v6"))
SCALE = float(knob("DT_DEMO_REHEARSE_SCALE", "1.0"))
DEFAULT_EPOCH = knob("DT_DEMO_EPOCH_TDB", "2026-09-10 00:00:00")


def _open(path: Path) -> dict:
    from jwst_inspect_mcp_tools import extension as tools
    return tools.h_open_stage({"path": str(path)})


def scripts(d) -> dict[str, list]:
    """Each step is (label, callable, hold seconds); callables run on the main thread between frames."""
    data = d.data_dir

    def replay(craft: str) -> list:
        low = craft.lower()
        return [
            ("open overview", lambda: _open(data / f"overview_{low}.usda"), 1.0),
            ("overview exposure", lambda: d.set_exposure("overview"), 0.2),
            ("solar overview", lambda: d.set_preset("solar_overview"), 4.0),
            ("orbit oblique", lambda: d.set_preset("orbit_oblique"), 1.0),
            ("play 6 days per second", lambda: d.transport("play", rate_key="6d_per_s"), 8.0),
            ("pause", lambda: d.transport("pause"), 1.0),
            ("orbit top", lambda: d.set_preset("orbit_top"), 3.0),
            ("orbit side", lambda: d.set_preset("orbit_side"), 3.0),
            ("seek configured epoch", lambda: d.seek(epoch_tdb=DEFAULT_EPOCH), 2.0),
            ("open flight stage", lambda: _open(FLIGHT_STAGE_ROOT / f"flight_stage_{low}.usda"), 1.0),
            ("seek configured epoch", lambda: d.seek(epoch_tdb=DEFAULT_EPOCH), 1.0),
            ("presentation view", lambda: d.set_viewport_options(grid=False, gizmos=False), 0.5),
            ("sunward exposure", lambda: d.set_exposure("sunward"), 0.2),
            ("sunward three quarter", lambda: d.set_preset("sunward_three_quarter"), 4.0),
            ("play 1 day per second", lambda: d.transport("play", rate_key="1d_per_s"), 4.0),
            ("shield edge", lambda: d.set_preset("shield_edge"), 4.0),
            ("dark side exposure", lambda: d.set_exposure("dark_side"), 0.2),
            ("optics three quarter", lambda: d.set_preset("optics_three_quarter"), 4.0),
            ("sunward exposure", lambda: d.set_exposure("sunward"), 0.2),
            ("reverse", lambda: d.transport("reverse"), 3.0),
            ("pause", lambda: d.transport("pause"), 1.0),
            ("orbital follow", lambda: d.set_preset("orbital_follow"), 3.0),
            ("step forward", lambda: d.transport("step_forward"), 1.0),
        ]

    def epoch(craft: str) -> list:
        low = craft.lower()
        return [
            ("open overview", lambda: _open(data / f"overview_{low}.usda"), 1.0),
            ("overview exposure", lambda: d.set_exposure("overview"), 0.2),
            ("solar overview", lambda: d.set_preset("solar_overview"), 3.0),
            ("orbit oblique", lambda: d.set_preset("orbit_oblique"), 3.0),
            ("seek configured epoch", lambda: d.seek(epoch_tdb=DEFAULT_EPOCH), 1.0),
            ("open epoch stage", lambda: _open(FLIGHT_STAGE_ROOT / f"flight_stage_{low}_epoch.usda"), 1.0),
            ("presentation view", lambda: d.set_viewport_options(grid=False, gizmos=False), 0.5),
            ("sunward exposure", lambda: d.set_exposure("sunward"), 0.2),
            ("sunward three quarter", lambda: d.set_preset("sunward_three_quarter"), 4.0),
            ("shield edge", lambda: d.set_preset("shield_edge"), 4.0),
            ("dark side exposure", lambda: d.set_exposure("dark_side"), 0.2),
            ("optics three quarter", lambda: d.set_preset("optics_three_quarter"), 4.0),
            ("sunward exposure", lambda: d.set_exposure("sunward"), 0.2),
            ("body inspection", lambda: d.set_preset("body_inspection"), 6.0),
            ("pilot arm", lambda: __import__("dt_demo_director.pilot", fromlist=["command"]).command(d, {"action": "arm"}), 2.0),
            ("pilot slew 0.02 deg/s about the boresight", lambda: __import__("dt_demo_director.pilot", fromlist=["command"]).command(d, {"action": "attitude", "delta_w_deg_s": [0.0, 0.0, 0.02]}), 12.0),
            ("pilot hold attitude", lambda: __import__("dt_demo_director.pilot", fromlist=["command"]).command(d, {"action": "attitude", "delta_w_deg_s": [0.0, 0.0, 0.0]}), 4.0),
            ("pilot burn 20 N sunward for 1 s", lambda: __import__("dt_demo_director.pilot", fromlist=["command"]).command(d, {"action": "thrust", "frame": "body", "direction": [1.0, 0.0, 0.0], "newtons": 20.0, "seconds": 1.0}), 14.0),
            ("pilot history", lambda: __import__("dt_demo_director.pilot", fromlist=["command"]).command(d, {"action": "history"}), 3.0),
            ("pilot restore", lambda: __import__("dt_demo_director.pilot", fromlist=["command"]).command(d, {"action": "restore"}), 2.0),
            ("pilot release", lambda: __import__("dt_demo_director.pilot", fromlist=["command"]).command(d, {"action": "release"}), 1.0),
            ("sunward three quarter", lambda: d.set_preset("sunward_three_quarter"), 2.0),
        ]

    def dual() -> list:
        return [
            ("open dual overview", lambda: _open(data / "overview_dual.usda"), 1.0),
            ("overview exposure", lambda: d.set_exposure("overview"), 0.2),
            ("solar overview", lambda: d.set_preset("solar_overview"), 4.0),
            ("orbit oblique", lambda: d.set_preset("orbit_oblique"), 1.0),
            ("play 6 days per second", lambda: d.transport("play", rate_key="6d_per_s"), 8.0),
            ("pause", lambda: d.transport("pause"), 1.0),
            ("orbit top", lambda: d.set_preset("orbit_top"), 3.0),
            ("seek configured epoch", lambda: d.seek(epoch_tdb=DEFAULT_EPOCH), 2.0),
            ("open JWST flight stage", lambda: _open(FLIGHT_STAGE_ROOT / "flight_stage_jwst.usda"), 1.0),
            ("seek configured epoch", lambda: d.seek(epoch_tdb=DEFAULT_EPOCH), 1.0),
            ("presentation view", lambda: d.set_viewport_options(grid=False, gizmos=False), 0.5),
            ("sunward exposure", lambda: d.set_exposure("sunward"), 0.2),
            ("JWST sunward", lambda: d.set_preset("sunward_three_quarter"), 4.0),
            ("JWST shield edge", lambda: d.set_preset("shield_edge"), 3.0),
            ("open Roman flight stage", lambda: _open(FLIGHT_STAGE_ROOT / "flight_stage_roman.usda"), 1.0),
            ("seek configured epoch", lambda: d.seek(epoch_tdb=DEFAULT_EPOCH), 1.0),
            ("Roman sunward", lambda: d.set_preset("sunward_three_quarter"), 4.0),
            ("dark side exposure", lambda: d.set_exposure("dark_side"), 0.2),
            ("Roman optics", lambda: d.set_preset("optics_three_quarter"), 3.0),
            ("open dual overview", lambda: _open(data / "overview_dual.usda"), 1.0),
            ("overview exposure", lambda: d.set_exposure("overview"), 0.2),
            ("seek configured epoch", lambda: d.seek(epoch_tdb=DEFAULT_EPOCH), 1.0),
            ("orbit oblique", lambda: d.set_preset("orbit_oblique"), 1.0),
            ("play 15 days per second", lambda: d.transport("play", rate_key="15d_per_s"), 5.0),
            ("pause", lambda: d.transport("pause"), 1.0),
        ]

    return {"replay_jwst": replay("JWST"), "replay_roman": replay("Roman"), "epoch_jwst": epoch("JWST"), "epoch_roman": epoch("Roman"), "dual": dual()}


async def _run(d, name: str, steps: list) -> None:
    app = omni.kit.app.get_app()
    d.rehearsal = {"script": name, "phase": "running", "step": 0, "steps": len(steps), "log": [], "started": time.time()}
    try:
        for index, (label, action, hold_s) in enumerate(steps):
            t0 = time.time()
            result = action()
            d.rehearsal.update({"step": index + 1, "current": label})
            d.rehearsal["log"].append({"step": index + 1, "label": label, "ok": True, "elapsed_ms": int((time.time() - t0) * 1000), "result": str(result)[:160]})
            carb.log_warn(f"[dt.demo.director] rehearse {name} step {index + 1}/{len(steps)} {label}")
            deadline = time.time() + hold_s * SCALE
            while time.time() < deadline:
                await app.next_update_async()
        d.rehearsal["phase"] = "done"
    except Exception as exc:
        d.rehearsal["phase"] = "failed"
        d.rehearsal["error"] = f"{type(exc).__name__}: {exc}"
        d.last_error = d.rehearsal["error"]
        carb.log_error(f"[dt.demo.director] rehearse {name} failed: {exc}")
    finally:
        d.rehearsal["ended"] = time.time()
        with contextlib.suppress(Exception):
            d.transport("pause")


def truescale_scripts(d) -> dict[str, list]:
    """True-scale scenes (2026-09-16): one physical stage per demo, every camera change a continuous flight."""
    data = d.data_dir

    def fly(preset: str, seconds: float, hold: float) -> tuple:
        return (f"fly to {preset.replace('_', ' ')} ({seconds:.0f} s)", lambda: d.set_preset(preset, seconds), seconds + hold)

    def show(craft: str, epoch: str, *, first_open: str) -> list:
        # Sun-Earth scale, the Earth-L2 system, the orbit from two angles, a ten-second dive onto the spacecraft, the three
        # attitude views with their exposures, an inspection orbit, and the pull-back that puts it all in context again
        return [
            (f"open {first_open}", lambda: _open(data / first_open), 1.5),
            ("presentation view", lambda: d.set_viewport_options(grid=False, gizmos=False), 0.3),
            (f"focus {craft}", lambda: d.focus_craft(craft), 0.2),
            ("seek epoch", lambda: d.seek(epoch_tdb=epoch), 0.5),
            ("sunward exposure", lambda: d.set_exposure("sunward"), 0.2),
            ("solar overview (cut)", lambda: d.set_preset("solar_overview", 0), 4.0),
            fly("orbit_oblique", 9.0, 3.0),
            ("play 1 mission day per second", lambda: d.transport("play", rate_key="1d_per_s"), 6.0),
            fly("orbit_top", 5.0, 3.0),
            ("play 6 mission days per second", lambda: d.transport("play", rate_key="6d_per_s"), 6.0),
            ("pause", lambda: d.transport("pause"), 0.5),
            fly("orbit_side", 5.0, 2.5),
            ("seek epoch", lambda: d.seek(epoch_tdb=epoch), 0.3),
            fly("sunward_three_quarter", 12.0, 3.0),
            ("play 1 mission hour per second", lambda: d.transport("play", rate_key="1h_per_s"), 4.0),
            fly("shield_edge", 5.0, 4.0),
            ("dark side exposure", lambda: d.set_exposure("dark_side"), 0.2),
            fly("optics_three_quarter", 6.0, 4.0),
            ("sunward exposure", lambda: d.set_exposure("sunward"), 0.2),
            fly("body_inspection", 5.0, 14.0),
            ("pause", lambda: d.transport("pause"), 0.3),
            fly("orbit_oblique", 12.0, 4.0),
        ]

    dual = [
        ("open true-scale dual scene", lambda: _open(data / "truescale_dual.usdc"), 1.5),
        ("presentation view", lambda: d.set_viewport_options(grid=False, gizmos=False), 0.3),
        ("focus JWST", lambda: d.focus_craft("JWST"), 0.2),
        ("seek 2026-10-01", lambda: d.seek(epoch_tdb="2026-10-01 00:00:00"), 0.5),
        ("sunward exposure", lambda: d.set_exposure("sunward"), 0.2),
        ("solar overview (cut)", lambda: d.set_preset("solar_overview", 0), 4.0),
        fly("orbit_oblique", 9.0, 3.0),
        ("play 1 mission day per second", lambda: d.transport("play", rate_key="1d_per_s"), 8.0),
        ("pause", lambda: d.transport("pause"), 0.5),
        fly("orbit_top", 5.0, 3.0),
        fly("sunward_three_quarter", 12.0, 4.0),
        fly("shield_edge", 5.0, 4.0),
        fly("orbit_oblique", 10.0, 2.0),
        ("focus Roman", lambda: d.focus_craft("Roman"), 0.3),
        fly("sunward_three_quarter", 12.0, 4.0),
        ("dark side exposure", lambda: d.set_exposure("dark_side"), 0.2),
        fly("optics_three_quarter", 6.0, 4.0),
        ("sunward exposure", lambda: d.set_exposure("sunward"), 0.2),
        fly("body_inspection", 5.0, 12.0),
        fly("orbit_oblique", 12.0, 4.0),
    ]
    return {
        "truescale_jwst": show("JWST", "2026-09-12 00:00:00", first_open="truescale_jwst.usdc"),
        "truescale_roman": show("Roman", "2026-10-01 00:00:00", first_open="truescale_roman.usdc"),
        "truescale_dual": dual,
    }


def start(d, name: str, params: dict) -> dict:
    """Schedule a script; the reply carries the plan and status is read back through jwst.director.state."""
    global SCALE
    if params.get("scale"):
        SCALE = float(params["scale"])
    table = {**scripts(d), **truescale_scripts(d)}
    if name == "list":
        return {"scripts": {k: [s[0] for s in v] for k, v in table.items()}}
    if name not in table:
        raise ValueError(f"unknown script {name!r}; scripts: {sorted(table)}")
    current = getattr(d, "rehearsal", None)
    if current and current.get("phase") == "running":
        raise RuntimeError(f"rehearsal {current['script']} is still running at step {current['step']}")
    asyncio.ensure_future(_run(d, name, table[name]))
    return {"scheduled": True, "script": name, "steps": [s[0] for s in table[name]], "hold_total_s": sum(s[2] for s in table[name]) * SCALE}
