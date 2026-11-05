"""Map every GPU that can present a native window to the X display that presents on it, and prepare that display for a session."""

import json
import os
import re
import shutil
import subprocess
from pathlib import Path

from .common import atomic_json, knob, utc


def login_display():
    """The desktop display of this login session and the cookie the display manager minted for it."""
    return {
        "display": os.environ.get("DISPLAY", ":0"),
        "xauthority": os.environ.get("XAUTHORITY", f"/run/user/{os.getuid()}/gdm/Xauthority"),
        "source": "login session",
    }


def display_environment(record, base=None):
    """Process environment addressing one display record."""
    environment = dict(base if base is not None else os.environ)
    environment.update(DISPLAY=record["display"], XAUTHORITY=str(record["xauthority"]))
    return environment


def display_answers(record):
    """True when the display accepts a connection with its cookie."""
    socket = Path("/tmp/.X11-unix") / ("X" + record["display"].lstrip(":").split(".")[0])
    if not socket.exists() or not Path(record["xauthority"]).is_file():
        return False
    return subprocess.run(["xdpyinfo"], env=display_environment(record), capture_output=True).returncode == 0


def screen_geometry(record):
    """Screen size and, when a monitor drives it, the active mode and refresh of a display."""
    environment = display_environment(record)
    info = subprocess.check_output(["xdpyinfo"], env=environment, text=True)
    match = re.search(r"dimensions:\s+(\d+)x(\d+)", info)
    if match is None:
        raise RuntimeError(f"xdpyinfo did not report the dimensions of {record['display']}")
    modes = subprocess.check_output(["xrandr"], env=environment, text=True)
    active = re.findall(r"^\s+(\d+)x(\d+)\s+.*?(\d+(?:\.\d+)?)\*", modes, re.MULTILINE)
    # a monitor counts only where its output scans out a region of the screen; one plugged into a port the server never drove shows "connected" with no geometry
    driven = re.findall(r"^(\S+) connected (?:primary )?\d+x\d+\+\d+\+\d+", modes, re.MULTILINE)
    idle = [name for name in re.findall(r"^(\S+) connected", modes, re.MULTILINE) if name not in driven]
    scaled = None
    if record.get("record") and Path(record["record"]).is_file():
        scaled = (json.loads(Path(record["record"]).read_text()).get("monitor") or {}).get("scaled_from")
    return {
        "width": int(match.group(1)),
        "height": int(match.group(2)),
        "monitor_connected": bool(driven),
        "outputs": driven,
        "idle_outputs": idle,
        "mode": f"{active[0][0]}x{active[0][1]}" if active and driven else None,
        "refresh_hz": float(active[0][2]) if active and driven else None,
        "scaled_from": scaled,
    }


def bus_ids_by_uuid():
    rows = subprocess.check_output(["nvidia-smi", "--query-gpu=uuid,pci.bus_id", "--format=csv,noheader"], text=True)
    result = {}
    for row in rows.splitlines():
        fields = [field.strip() for field in row.split(",")]
        if len(fields) == 2:
            result[fields[0]] = fields[1]
    return result


def nvcontrol_gpu(record):
    """The GPU behind a display's X screen as NV-CONTROL reports it, matched to its UUID through the PCI bus id."""
    if shutil.which("nvidia-settings") is None:
        return None
    environment = display_environment(record)
    try:
        bus = subprocess.check_output(["nvidia-settings", "-c", record["display"], "-q", "[gpu:0]/PCIBus", "-t"], env=environment, text=True, stderr=subprocess.DEVNULL)
        device = subprocess.check_output(["nvidia-settings", "-c", record["display"], "-q", "[gpu:0]/PCIDevice", "-t"], env=environment, text=True, stderr=subprocess.DEVNULL)
    except subprocess.CalledProcessError:
        return None
    bus_id = f"{int(bus.strip()):02X}:{int(device.strip()):02X}.0".upper()
    for uuid, pci in bus_ids_by_uuid().items():
        if pci.upper().endswith(bus_id):
            return {"gpu_uuid": uuid, "bus_id": pci, "evidence": f"nvidia-settings -c {record['display']} -q [gpu:0]/PCIBus,PCIDevice"}
    return None


def display_records():
    """Every X display a native window can open on, each bound to the GPU that presents it, with measured evidence."""
    records = []
    pattern = knob("OBS_DISPLAY_RECORDS", "/run/jwst-display-*/display.json")
    for path in sorted(Path("/").glob(pattern.lstrip("/"))):
        try:
            record = json.loads(Path(path).read_text())
        except (OSError, ValueError) as exc:
            records.append({"display": None, "available": False, "record": str(path), "problem": f"{type(exc).__name__}: {exc}"})
            continue
        if record.get("schema") != "jwst-display-x1-v1":
            records.append({"display": record.get("display"), "available": False, "record": str(path), "problem": "unexpected display record schema"})
            continue
        entry = {
            "display": record["display"],
            "xauthority": record["xauthority"],
            "gpu_uuid": record["gpu_uuid"],
            "bus_id": record["bus_id"],
            "source": f"display record {path}",
            "evidence": "jwst-display-x1.service wrote the record after the server accepted connections; the launcher verifies the GPU through NV-CONTROL below",
            "record": str(path),
        }
        entry["available"] = display_answers(entry)
        if entry["available"]:
            entry["geometry"] = screen_geometry(entry)
            control = nvcontrol_gpu(entry)
            if control is not None and control["gpu_uuid"] != entry["gpu_uuid"]:
                entry["available"] = False
                entry["problem"] = f"display record names {entry['gpu_uuid']} but NV-CONTROL reports {control['gpu_uuid']}"
            elif control is not None:
                entry["evidence"] = control["evidence"]
        records.append(entry)
    login = login_display()
    if not any(entry.get("display") == login["display"] for entry in records):
        entry = dict(login)
        entry["available"] = display_answers(entry)
        if entry["available"]:
            entry["geometry"] = screen_geometry(entry)
            control = nvcontrol_gpu(entry)
            if control is None:
                # without NV-CONTROL the login display belongs to the one card that reports a live display and is claimed by no record
                claimed = {row.get("gpu_uuid") for row in records}
                rows = subprocess.check_output(["nvidia-smi", "--query-gpu=uuid,pci.bus_id,display_active", "--format=csv,noheader"], text=True)
                candidates = [
                    [field.strip() for field in row.split(",")] for row in rows.splitlines() if row.strip().endswith("Enabled")
                ]
                candidates = [fields for fields in candidates if fields[0] not in claimed]
                if len(candidates) != 1:
                    entry["available"] = False
                    entry["problem"] = f"nvidia-settings is unavailable and {len(candidates)} unclaimed cards report a live display"
                else:
                    control = {"gpu_uuid": candidates[0][0], "bus_id": candidates[0][1], "evidence": "nvidia-smi display_active, the only unclaimed card"}
            if control is not None:
                entry.update(control)
        records.append(entry)
    return records


def display_for_gpu(records, gpu_uuid):
    """The available display presenting on a GPU, or None when that card drives no X screen."""
    for record in records:
        if record.get("available") and record.get("gpu_uuid") == gpu_uuid:
            return record
    return None


def window_manager(record):
    """The window manager name on a display, or None; Kit windows are maximized and found through it."""
    result = subprocess.run(["wmctrl", "-m"], env=display_environment(record), capture_output=True, text=True)
    if result.returncode != 0:
        return None
    match = re.search(r"^Name:\s*(.+)$", result.stdout, re.MULTILINE)
    return match.group(1).strip() if match else None


def prepare_cookie(root, record):
    """A private copy of the display cookie under the attempt so the container mounts one owner-readable file."""
    login = login_display()
    if record["display"] == login["display"] and str(record["xauthority"]) == str(login["xauthority"]):
        return Path(record["xauthority"])
    directory = Path(root) / "x11"
    directory.mkdir(parents=True, exist_ok=True)
    target = directory / ("Xauthority." + record["display"].lstrip(":").replace(".", "_"))
    temporary = target.with_name(target.name + ".partial")
    temporary.write_bytes(Path(record["xauthority"]).read_bytes())
    temporary.chmod(0o600)
    temporary.replace(target)
    return target


def merged_cookie(root, records):
    """One cookie file holding every display's entry, for a client that must talk to two displays at once."""
    directory = Path(root) / "x11"
    directory.mkdir(parents=True, exist_ok=True)
    target = directory / "Xauthority.bridge"
    temporary = target.with_name(target.name + ".partial")
    temporary.write_bytes(b"")
    temporary.chmod(0o600)
    for record in records:
        subprocess.run(["xauth", "-f", str(temporary), "merge", str(record["xauthority"])], check=True, capture_output=True)
    temporary.replace(target)
    return target


PROC_ROOT = Path("/proc")


def running_bridge(display):
    """PID of an x2x already relaying the pointer to this display, whichever attempt started it."""
    for entry in sorted(PROC_ROOT.glob("[0-9]*")):
        try:
            argv = [part.decode(errors="replace") for part in (entry / "cmdline").read_bytes().split(b"\0") if part]
        except OSError:
            continue
        if argv and Path(argv[0]).name == "x2x" and display in [argv[i + 1] for i, part in enumerate(argv[:-1]) if part == "-to"]:
            return int(entry.name)
    return None


def pointer_bridge(root, source, target):
    """Start x2x so the pointer of the login display crosses onto a second display, unless one already bridges it."""
    directory = Path(root) / "x11"
    directory.mkdir(parents=True, exist_ok=True)
    receipt = directory / f"pointer_bridge_{target['display'].lstrip(':')}.json"
    if knob("OBS_POINTER_BRIDGE", 1) == 0:
        return {"status": "disabled", "knob": "OBS_POINTER_BRIDGE"}
    if shutil.which("x2x") is None:
        return {"status": "unavailable", "reason": "x2x is not installed; drive the window over MCP or install x2x"}
    if receipt.is_file():
        previous = json.loads(receipt.read_text())
        if Path(f"/proc/{previous.get('pid')}").exists():
            try:
                cmdline = Path(f"/proc/{previous['pid']}/cmdline").read_bytes().split(b"\0")
            except OSError:
                cmdline = []
            if cmdline and cmdline[0].endswith(b"x2x"):
                return {**previous, "status": "running"}
    # the receipt lives in one attempt root; a second attempt on the same display found no receipt and started a second bridge, and two bridges relayed stray clicks onto the film window
    existing = running_bridge(target["display"])
    if existing is not None:
        return {"status": "running", "pid": existing, "to": target["display"], "started_by": "another attempt or session"}
    side = knob("OBS_POINTER_BRIDGE_SIDE", "east")
    if side not in ("east", "west", "north", "south"):
        raise ValueError("OBS_POINTER_BRIDGE_SIDE must be east, west, north or south")
    cookie = merged_cookie(root, [source, target])
    environment = dict(os.environ)
    environment.update(DISPLAY=source["display"], XAUTHORITY=str(cookie))
    log = directory / f"x2x_{target['display'].lstrip(':')}.log"
    process = subprocess.Popen(["x2x", f"-{side}", "-to", target["display"]], env=environment, stdout=log.open("a"), stderr=subprocess.STDOUT, start_new_session=True)
    record = {
        "status": "started",
        "pid": process.pid,
        "from": source["display"],
        "to": target["display"],
        "side": side,
        "cookie": str(cookie),
        "log": str(log),
        "utc": utc(),
    }
    atomic_json(receipt, record)
    return record
