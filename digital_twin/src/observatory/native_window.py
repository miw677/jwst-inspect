"""Identify and size only the native window owned by a selected Isaac process."""

import json
import os
import re
import subprocess
import time
from pathlib import Path

from .common import knob


def display_environment(launch_record=None):
    """The X environment of a session: the display its launch record names when it has one, else this login's display."""
    environment = dict(os.environ)
    record = (launch_record or {}).get("display") if isinstance(launch_record, dict) else None
    if record and record.get("display") and record.get("xauthority"):
        environment.update(DISPLAY=record["display"], XAUTHORITY=str(record["xauthority"]))
        return environment
    environment.setdefault("DISPLAY", ":0")
    environment.setdefault("XAUTHORITY", f"/run/user/{os.getuid()}/gdm/Xauthority")
    return environment


def session_launch_record(configuration):
    """The launch record of a connected session, or an empty mapping when it has none yet."""
    directory = configuration.get("log_directory") if isinstance(configuration, dict) else None
    if not directory:
        return {}
    path = Path(directory) / "launch.json"
    if not path.is_file():
        return {}
    return json.loads(path.read_text())


def native_window(pid, environment=None, require_mapped=True, identifier=None):
    environment = environment or display_environment()
    if identifier is not None:
        return pinned_native_window(pid, identifier, environment, require_mapped)
    listing = subprocess.check_output(["wmctrl", "-lpG"], env=environment, text=True)
    candidates = []
    for line in listing.splitlines():
        fields = line.split(None, 8)
        if len(fields) == 9 and int(fields[2]) == pid:
            candidates.append(fields)
    if len(candidates) != 1:
        raise RuntimeError(f"expected one native window for PID {pid}; found {len(candidates)}")
    identifier, desktop, owner, x, y, width, height, host, title = candidates[0]
    if "Isaac Sim" not in title:
        raise RuntimeError(f"identified PID owns an unexpected window: {title}")
    properties = subprocess.check_output(["xprop", "-id", identifier, "_NET_WM_PID", "WM_STATE", "_NET_WM_STATE"], env=environment, text=True)
    match = re.search(r"_NET_WM_PID\(CARDINAL\) = (\d+)", properties)
    if match is None or int(match.group(1)) != pid:
        raise RuntimeError("native window PID changed")
    mapped = "Normal" in properties
    if require_mapped and not mapped:
        raise RuntimeError("identified native window is not mapped normally")
    return {
        "id": identifier,
        "pid": pid,
        "title": title,
        "x": int(x),
        "y": int(y),
        "width": int(width),
        "height": int(height),
        "properties": properties,
        "mapped": mapped,
        **full_display_state(properties),
    }


def pinned_native_window(pid, identifier, environment, require_mapped=True):
    """Inspect the selected XID without touching unrelated desktop windows."""
    environment = {**environment, "LC_ALL": "C"}
    properties = subprocess.check_output(["xprop", "-id", identifier, "_NET_WM_PID", "WM_STATE", "_NET_WM_STATE", "_NET_WM_NAME"], env=environment, text=True)
    match = re.search(r"_NET_WM_PID\(CARDINAL\) = (\d+)", properties)
    if match is None or int(match.group(1)) != pid:
        raise RuntimeError("native window PID changed")
    geometry = subprocess.check_output(["xwininfo", "-id", identifier, "-stats"], env=environment, text=True)
    title_match = re.search(r'^xwininfo: Window id: \S+ "(.*)"$', geometry, re.MULTILINE)
    if title_match is None or "Isaac Sim" not in title_match.group(1):
        raise RuntimeError("identified PID owns an unexpected window")
    result = {}
    for key, label in [("x", "Absolute upper-left X"), ("y", "Absolute upper-left Y"), ("width", "Width"), ("height", "Height")]:
        value = re.search(r"^\s*" + re.escape(label) + r":\s*(-?\d+)\s*$", geometry, re.MULTILINE)
        if value is None:
            raise RuntimeError(f"native window geometry lacks {label}")
        result[key] = int(value.group(1))
    if result["width"] <= 0 or result["height"] <= 0:
        raise RuntimeError("native window geometry is empty")
    mapped = "window state: Normal" in properties and "Map State: IsViewable" in geometry
    if require_mapped and not mapped:
        raise RuntimeError("identified native window is not mapped normally")
    return {
        **result,
        "id": identifier,
        "pid": pid,
        "title": title_match.group(1),
        "properties": properties,
        "mapped": mapped,
        **full_display_state(properties),
    }


def full_display_state(properties):
    """The two window-manager states in which the native window covers the display: maximized keeps the desktop bars, fullscreen hides them."""
    maximized = all(value in properties for value in ("_NET_WM_STATE_MAXIMIZED_VERT", "_NET_WM_STATE_MAXIMIZED_HORZ"))
    fullscreen = "_NET_WM_STATE_FULLSCREEN" in properties
    return {"maximized": maximized, "fullscreen": fullscreen, "full_display": maximized or fullscreen}


def maximize_native_window(pid, environment=None, fullscreen=None):
    """Put the native window on the whole display and wait for the window manager to settle; fullscreen when asked or when the window already is."""
    environment = environment or display_environment()
    before = native_window(pid, environment, require_mapped=False)
    fullscreen = before["fullscreen"] if fullscreen is None else bool(fullscreen)
    wanted = "fullscreen" if fullscreen else "maximized"
    if not before["mapped"]:
        subprocess.run(["wmctrl", "-ia", before["id"]], env=environment, check=True)
    if not before[wanted]:
        request = "add,fullscreen" if fullscreen else "add,maximized_vert,maximized_horz"
        subprocess.run(["wmctrl", "-ir", before["id"], "-b", request], env=environment, check=True)
    started = time.perf_counter()
    stable_since = started
    previous = None
    while True:
        after = native_window(pid, environment, require_mapped=False)
        if after["id"] != before["id"]:
            raise RuntimeError("native window changed during maximization")
        signature = tuple(after[key] for key in ("mapped", "maximized", "fullscreen", "x", "y", "width", "height"))
        if signature != previous:
            previous = signature
            stable_since = time.perf_counter()
        if after["mapped"] and after[wanted] and time.perf_counter() - stable_since >= knob("OBS_NATIVE_WINDOW_SETTLE_S", 0.3):
            return {"before": before, "after": after, "mode": wanted, "elapsed_s": time.perf_counter() - started}
        if time.perf_counter() - started > knob("OBS_NATIVE_WINDOW_STALL_S", 10.0):
            raise RuntimeError(f"window manager did not apply the native {wanted} state")
        time.sleep(knob("OBS_NATIVE_WINDOW_POLL_S", 0.1))


def stacking_top(environment=None):
    """The client window the window manager stacks on top of the display, from the root's bottom-to-top stacking list, with its title."""
    environment = {**(environment or display_environment()), "LC_ALL": "C"}
    listing = subprocess.check_output(["xprop", "-root", "_NET_CLIENT_LIST_STACKING"], env=environment, text=True)
    match = re.search(r"# (.*)$", listing.strip())
    if match is None:
        raise RuntimeError("the window manager publishes no _NET_CLIENT_LIST_STACKING; occlusion cannot be judged")
    identifiers = [item.strip() for item in match.group(1).split(",") if item.strip()]
    if not identifiers:
        raise RuntimeError("the window manager stacks no client window")
    top = identifiers[-1]
    name = subprocess.check_output(["xprop", "-id", top, "_NET_WM_NAME"], env=environment, text=True)
    title = re.search(r'= "(.*)"', name)
    return {"id": top, "title": title.group(1) if title else None, "stack_depth": len(identifiers)}


def hold_above(identifier, environment=None, enabled=True):
    """Keep the native window stacked above every other client while a film records, and lift the state again afterwards."""
    environment = environment or display_environment()
    subprocess.run(["wmctrl", "-ir", identifier, "-b", ("add" if enabled else "remove") + ",above"], env=environment, check=True)
    return {"id": identifier, "above": bool(enabled)}


def same_window(a, b):
    """X window ids compare numerically; wmctrl pads them to eight digits and xprop does not."""
    return int(str(a), 16) == int(str(b), 16)
