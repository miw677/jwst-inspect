"""Verify real MCP stdio discovery, native feedback, reconnection and session pinning."""

import argparse
import asyncio
import csv
import hashlib
import importlib.metadata
import json
import os
import sys
import time
import traceback
import uuid
from datetime import timedelta
from pathlib import Path

from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client

study = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
from control import accept_alert_page, call, load_alert_cursor, response_failed

from observatory.common import atomic_json, knob, sha256, utc


def audit_monitor(connection, directory, output):
    protocol = directory / "protocol.jsonl"
    payload = protocol.read_bytes()
    complete = payload.rfind(b"\n") + 1
    payload = payload[:complete]
    expected = json.loads(connection.read_text())["session"]
    entries = []
    pages = []
    for line in payload.splitlines():
        row = json.loads(line)
        response = row.get("response", {})
        data = response.get("structuredContent")
        if data is None:
            content = next((item["text"] for item in response.get("content", []) if item.get("type") == "text"), None)
            data = json.loads(content) if content else {}
        if not isinstance(data, dict) or data.get("schema") != "observatory-alerts-v1":
            continue
        if data["session"] != expected:
            raise ValueError("monitor audit contains a different native session")
        pages.append(
            {
                "received_utc": row["utc"],
                "log_path": data["log_path"],
                "file_id": data["file_id"],
                "start": data["cursor"]["offset"],
                "end": data["next_cursor"]["offset"],
            }
        )
        entries.extend({**entry, "received_utc": row["utc"], "log_path": data["log_path"], "file_id": data["file_id"]} for entry in data["entries"])
    if not pages:
        raise ValueError("monitor contains no native alert pages")
    groups = []
    for entry in entries:
        if (
            entry["continuation"]
            and groups
            and groups[-1]["severity"] == entry["severity"]
            and groups[-1]["end_offset"] == entry["offset"]
            and groups[-1]["file_id"] == entry["file_id"]
        ):
            groups[-1]["raw"] += entry["raw"]
            groups[-1]["entries"] += 1
            groups[-1]["end_offset"] = entry["end_offset"]
        else:
            groups.append({**entry, "entries": 1})
    code = "import json,omni.ui as ui\nfrom observatory.runtime import Runtime\nr=Runtime.active_instance\nv=ui.Workspace.get_window('Console')._toolbar._log_view\nprint(json.dumps({'session':r.session,'pid':r.identity()['pid'],'errors':v.errors_model.as_int,'warnings':v.warnings_model.as_int,'log_level':v.log_level,'runtime_health':r.state()['runtime_health']}))"
    response = call(connection, "simulation.execute_script", {"code": code})
    atomic_json(output / "console_reply.json", response)
    if response_failed(response):
        raise RuntimeError("native Console counter query failed; preserve its reply")
    console = json.loads(response["result"]["stdout"])
    if console["session"] != expected:
        raise ValueError("Console counters belong to another native session")
    rows = output / "alerts.csv"
    temporary = rows.with_suffix(".partial.csv")
    with temporary.open("w") as stream:
        writer = csv.DictWriter(
            stream, fieldnames=["severity", "received_utc", "log_path", "file_id", "offset", "end_offset", "continuation", "entries", "raw"]
        )
        writer.writeheader()
        writer.writerows(groups)
    temporary.replace(rows)
    result = {
        "schema": "observatory-console-audit-v1",
        "utc": utc(),
        "session": expected,
        "status": "collected; defect dispositions require regression evidence",
        "console": console,
        "monitor": {
            "path": str(protocol),
            "prefix_bytes": len(payload),
            "prefix_sha256": hashlib.sha256(payload).hexdigest(),
            "first_page": pages[0],
            "last_page": pages[-1],
        },
        "counts": {
            severity: {"log_entries": sum(e["severity"] == severity for e in entries), "grouped_messages": sum(e["severity"] == severity for e in groups)}
            for severity in ("warning", "error")
        },
        "alerts": {"path": str(rows), "sha256": sha256(rows)},
        "qualification": "Console counters are the current widget values. Monitor counts cover only the retained interval and include traceback continuation lines. Grouped messages are not a count of independent defects. Nothing was cleared, filtered or acknowledged as repaired.",
    }
    atomic_json(output / "result.json", result)
    print(json.dumps(result, indent=2))


async def validate(connection, output, positive_only=False):
    original = json.loads(connection.read_text())
    rows = []
    identities = []
    source_hashes = {
        "server_sha256": sha256(study / "tools/observatory/mcp_server.py"),
        "native_client_sha256": sha256(study / "tools/observatory/control.py"),
        "client_sha256": sha256(__file__),
    }
    pinned = output / "connection.json"
    atomic_json(pinned, original)
    server = study / "tools/observatory/mcp_server.py"
    expected = {"observatory_state", "observatory_capabilities", "observatory_action", "observatory_command", "observatory_connection", "observatory_reconnect"}

    def retain(kind, request, response, started):
        row = {"utc": utc(), "kind": kind, "request": request, "response": response.model_dump(mode="json"), "elapsed_s": time.perf_counter() - started}
        rows.append(row)
        atomic_json(output / "protocol.json", rows)
        print(f"MCP live check kind={kind} elapsed_s={row['elapsed_s']} output={output}", flush=True)
        return row["response"]

    async def invoke(client, name, arguments):
        started = time.perf_counter()
        response = await client.call_tool(name, arguments)
        row = retain("tools/call", {"name": name, "arguments": arguments}, response, started)
        data = response.structuredContent
        if data is None:
            data = json.loads(next(item.text for item in response.content if item.type == "text"))
        return {**data, "mcp_error": True} if response.isError else data

    for mode in ("initial", "reconnect", "stale"):
        configured = {**original, "session": uuid.uuid4().hex} if mode == "stale" else original
        atomic_json(pinned, configured)
        parameters = StdioServerParameters(command=sys.executable, args=[str(server), "--connection", str(pinned)], env=dict(os.environ), cwd=str(study))
        with (output / (mode + ".stderr.log")).open("w") as errors:
            async with stdio_client(parameters, errlog=errors) as (read, write):
                async with ClientSession(read, write, read_timeout_seconds=timedelta(seconds=knob("OBS_MCP_PROTOCOL_STALL_S", 90.0))) as client:
                    started = time.perf_counter()
                    initialized = await client.initialize()
                    retain("initialize", {"mode": mode}, initialized, started)
                    started = time.perf_counter()
                    listed = await client.list_tools()
                    retain("tools/list", {}, listed, started)
                    if {tool.name for tool in listed.tools} != expected:
                        raise AssertionError("MCP tools do not match the published observatory adapter")
                    if mode == "stale":
                        atomic_json(pinned, original)
                        state = await invoke(client, "observatory_state", {})
                        if not state.get("mcp_error") or state.get("status") != "error" or "stale" not in state.get("message", ""):
                            raise AssertionError("stale MCP server controlled a newly identified session or did not signal MCP failure")
                        expected_identity = identities[0]
                        reconnect = {
                            "expected_session": original["session"],
                            "expected_pid": expected_identity["pid"],
                            "expected_stage": original["stage"],
                            "expected_host": original["host"],
                            "expected_port": original["port"],
                        }
                        refused = await invoke(client, "observatory_reconnect", {**reconnect, "expected_pid": -1})
                        if not refused.get("mcp_error"):
                            raise AssertionError("invalid explicit reconnect was not refused")
                        if not (await invoke(client, "observatory_state", {})).get("mcp_error"):
                            raise AssertionError("failed reconnect changed the pinned identity")
                        rebound = await invoke(client, "observatory_reconnect", reconnect)
                        if rebound.get("mcp_error") or rebound["native_identity"]["pid"] != expected_identity["pid"]:
                            raise AssertionError("explicit native identity verification failed")
                        if (await invoke(client, "observatory_state", {}))["result"]["session"] != original["session"]:
                            raise AssertionError("explicit reconnect did not bind the selected session")
                        continue
                    state = await invoke(client, "observatory_state", {})
                    if state["status"] != "success" or state["result"]["session"] != original["session"]:
                        raise AssertionError("state identity differs from the selected native session")
                    identity = await invoke(client, "observatory_command", {"command": "observatory.identity", "parameters": {}})
                    identity = identity["result"]
                    identities.append(identity)
                    if identity["stage"] != original["stage"] or identity["endpoint"] != {"host": original["host"], "port": original["port"]}:
                        raise AssertionError("native stage or endpoint identity differs")
                    if not Path(identity["first_frame"]).is_file() or sha256(identity["first_frame"]) != identity["first_frame_sha256"]:
                        raise AssertionError("native first-frame evidence is missing or changed")
                    capabilities = await invoke(client, "observatory_capabilities", {})
                    capabilities = capabilities["result"]
                    if capabilities["session"] != identity["session"] or not capabilities["prerequisites"]["ready"]:
                        raise AssertionError("capabilities belong to an unready or different scene")
                    if "flyover" not in capabilities["actions"]:
                        raise AssertionError("surface flyover is absent from capability discovery")
                    if "observatory.forces" not in capabilities["commands"]:
                        raise AssertionError("orbital force inspection is absent from command discovery")
                    if "observatory.alerts" not in capabilities["commands"]:
                        raise AssertionError("native console alerts are absent from command discovery")
                    alerts = await invoke(client, "observatory_command", {"command": "observatory.alerts", "parameters": {}})
                    alerts = alerts.get("result", alerts)
                    if alerts.get("status") != "success" or alerts["session"] != identity["session"] or alerts["pid"] != identity["pid"]:
                        raise AssertionError("console alerts do not belong to the connected native process")
                    if not Path(alerts["log_path"]).is_absolute():
                        raise AssertionError("native console log path is not absolute")
                    force_response = await invoke(client, "observatory_command", {"command": "observatory.forces", "parameters": {}})
                    if force_response.get("status") != "success":
                        raise AssertionError("orbital force command did not return successfully")
                    forces = force_response["result"]
                    for key in ("session", "branch", "et"):
                        if forces[key] != state["result"][key]:
                            raise AssertionError(f"orbital force snapshot differs from native {key}")
                    if not forces["bodies"] or "external orbital solver" not in forces["owner"]:
                        raise AssertionError("force inspection omitted the active spacecraft or owning solver")
                    if "observatory.trajectories" not in capabilities["commands"] or "design_paths" not in capabilities["actions"]:
                        raise AssertionError("separate mission-design discovery is incomplete")
                    trajectory_response = await invoke(client, "observatory_command", {"command": "observatory.trajectories", "parameters": {}})
                    if trajectory_response.get("status") != "success":
                        raise AssertionError("mission-design inspection failed")
                    trajectories = trajectory_response["result"]
                    if trajectories["session"] != identity["session"] or not trajectories["trajectories"]:
                        raise AssertionError("mission-design response is empty or belongs to another session")
                    for trajectory in trajectories["trajectories"]:
                        if not trajectory.get("qualification") or not trajectory.get("uncertainty") or not trajectory.get("coverage"):
                            raise AssertionError("mission-design source qualifications are missing")
                    required = {"target", "running", "longitude", "latitude", "heading_deg", "span_deg", "altitude_m", "duration_s"}
                    if not required <= {row["name"] for row in capabilities["action_parameters"]["flyover"]["parameters"]}:
                        raise AssertionError("flyover parameter discovery is incomplete")
                    if mode == "initial":
                        inspected = await invoke(client, "observatory_action", {"action": "inspect", "arguments": {"tool": "sky"}})
                        action = inspected["result"]
                        if action["status"] != "success" or not action.get("operation"):
                            raise AssertionError("read-only inspector lacks completed action feedback")
                    if mode == "initial" and not positive_only:
                        failed = await invoke(client, "observatory_action", {"action": "inspect", "arguments": {"tool": "validation_invalid_inspector"}})
                        if failed.get("status") != "error" or not failed.get("operation") or not failed.get("traceback"):
                            raise AssertionError("native failure lacks structured action evidence")
                        operation = await invoke(
                            client, "observatory_command", {"command": "observatory.operation", "parameters": {"identifier": failed["operation"]}}
                        )
                        if operation["result"]["operation"]["event"] != "action.failed":
                            raise AssertionError("failed action is absent from director history")
                        invalid = await invoke(client, "observatory_action", {"action": "inspect", "arguments": {"action": "focus"}})
                        if not invalid.get("mcp_error"):
                            raise AssertionError("nested action identifier was not rejected")
                    after = (await invoke(client, "observatory_state", {}))["result"]
                    for name in ("session", "pid", "stage", "focus", "frame", "playing", "et", "branch"):
                        if after[name] != state["result"][name]:
                            raise AssertionError(f"read-only MCP checks changed {name}")
    for name in ("session", "pid", "stage", "source_sha256", "first_frame_sha256"):
        if identities[0][name] != identities[1][name]:
            raise AssertionError(f"MCP reconnect changed native {name}")
    atomic_json(
        output / "result.json",
        {
            "status": "passed",
            "identity": identities[0],
            "sdk_version": importlib.metadata.version("mcp"),
            "server": str(server),
            **source_hashes,
            "protocol": str(output / "protocol.json"),
            "protocol_sha256": sha256(output / "protocol.json"),
            "positive_only": positive_only,
            "negative_feedback_checks": "not requested" if positive_only else "passed",
            "checks": [
                "real stdio initialize and tool schemas",
                "native stage/process/source identity",
                "first rendered frame hash",
                "flyover capability and parameter discovery",
                "snapshot-synchronized orbital force inspection",
                "read-only dispatcher completion",
                "session-bound native console alerts",
                "reconnection to the same scene",
                "stale server remains rejected after connection file replacement",
                "explicit reconnect verifies process stage and endpoint",
                "structured native failures propagate MCP isError",
            ],
            "scope": "native session and MCP protocol validation; visual and scientific acceptance remain separate",
        },
    )


async def monitor(connection, output, cursor_file, max_pages=0):
    protocol = output / "protocol.jsonl"
    pages = 0
    last_report = 0.0
    counts = {"warning": 0, "error": 0}
    summary = {
        "schema": "observatory-mcp-monitor-v1",
        "status": "starting",
        "utc": utc(),
        "session": None,
        "pid": None,
        "pages": pages,
        "counts": counts,
        "cursor": None,
        "log_path": None,
        "protocol": str(protocol),
        "cursor_file": str(cursor_file),
        "last_successful_page_utc": None,
        "last_successful_state_utc": None,
        "connection_active": False,
        "runtime_state_available": False,
        "stage_verified": False,
        "native_application_modified": False,
        "native_liveness": "not verified",
    }
    atomic_json(output / "monitor.json", summary)

    def retain(kind, request, response, started):
        row = {"utc": utc(), "kind": kind, "request": request, "response": response.model_dump(mode="json"), "elapsed_s": time.perf_counter() - started}
        with protocol.open("a") as stream:
            stream.write(json.dumps(row) + "\n")

    async def invoke(client, name, arguments):
        started = time.perf_counter()
        response = await client.call_tool(name, arguments)
        retain("tools/call", {"name": name, "arguments": arguments}, response, started)
        data = response.structuredContent
        if data is None:
            data = json.loads(next(item.text for item in response.content if item.type == "text"))
        if response.isError or response_failed(data):
            raise RuntimeError(f"MCP monitoring command failed: {data}")
        return data

    try:
        original = json.loads(connection.read_text())
        expected = original["session"]
        summary["session"] = expected
        cursor = load_alert_cursor(cursor_file, expected)
        summary["cursor"] = cursor
        summary.update(
            sdk_version=importlib.metadata.version("mcp"),
            server_sha256=sha256(study / "tools/observatory/mcp_server.py"),
            native_client_sha256=sha256(study / "tools/observatory/control.py"),
            client_sha256=sha256(__file__),
        )
        pinned = output / "connection.json"
        atomic_json(pinned, original)
        parameters = StdioServerParameters(
            command=sys.executable, args=[str(study / "tools/observatory/mcp_server.py"), "--connection", str(pinned)], env=dict(os.environ), cwd=str(study)
        )
        print(f"MCP console monitor starting session={expected} cursor_file={cursor_file} protocol={protocol}", flush=True)
        with (output / "server.stderr.log").open("w") as errors:
            async with stdio_client(parameters, errlog=errors) as (read, write):
                async with ClientSession(read, write, read_timeout_seconds=timedelta(seconds=knob("OBS_MCP_PROTOCOL_STALL_S", 90.0))) as client:
                    started = time.perf_counter()
                    initialized = await client.initialize()
                    retain("initialize", {}, initialized, started)
                    started = time.perf_counter()
                    listed = await client.list_tools()
                    retain("tools/list", {}, listed, started)
                    identity = None
                    while True:
                        bootstrap = await invoke(client, "observatory_command", {"command": "observatory.bootstrap_status", "parameters": {}})
                        bootstrap = bootstrap.get("result", bootstrap)
                        pid = bootstrap.get("pid")
                        if bootstrap.get("session") != expected or type(pid) is not int or pid < 1 or summary["pid"] is not None and pid != summary["pid"]:
                            raise RuntimeError("MCP monitor connected to an unexpected bootstrap process or session")
                        if original.get("pid") is not None and pid != original["pid"]:
                            raise RuntimeError("MCP bootstrap process differs from the selected connection")
                        runtime_available = bool(bootstrap.get("runtime_created") and not bootstrap.get("initializing") and not bootstrap.get("failure"))
                        summary.update(
                            pid=pid,
                            connection_active=True,
                            startup_state=bootstrap,
                            runtime_state_available=runtime_available,
                            endpoint={"host": original["host"], "port": original["port"]},
                            expected_stage=original["stage"],
                        )
                        atomic_json(output / "bootstrap.json", bootstrap)
                        if not runtime_available:
                            identity = None
                            summary["stage_verified"] = False
                        newly_available = runtime_available and identity is None
                        if newly_available:
                            identity = (await invoke(client, "observatory_command", {"command": "observatory.identity", "parameters": {}}))["result"]
                            if (
                                identity["session"] != expected
                                or identity["pid"] != pid
                                or identity["stage"] != original["stage"]
                                or identity["endpoint"] != summary["endpoint"]
                            ):
                                raise RuntimeError("MCP monitor connected to an unexpected native identity")
                            atomic_json(output / "identity.json", identity)
                            summary["stage_verified"] = True
                        response = await invoke(client, "observatory_command", {"command": "observatory.alerts", "parameters": {"cursor": cursor}})
                        data = accept_alert_page(response, expected, cursor_file)
                        cursor = data["next_cursor"]
                        pages += 1
                        for severity in counts:
                            counts[severity] += data["counts"][severity]
                        monitor_status = (
                            "monitoring" if runtime_available else "monitoring startup failure" if bootstrap.get("failure") else "monitoring initialization"
                        )
                        summary.update(
                            status=monitor_status,
                            utc=utc(),
                            pages=pages,
                            counts=counts,
                            cursor=cursor,
                            log_path=data["log_path"],
                            last_successful_page_utc=utc(),
                            native_liveness="observed at last successful page; not a continuing guarantee",
                        )
                        atomic_json(output / "monitor.json", summary)
                        now = time.monotonic()
                        if newly_available or data["entries"] or now - last_report >= knob("OBS_ALERT_MONITOR_REPORT_S", 30.0):
                            if runtime_available:
                                state = await invoke(client, "observatory_state", {})
                                if state.get("result", state).get("session") != expected:
                                    raise RuntimeError("MCP monitor received state from an unexpected native session")
                                atomic_json(output / "state.json", state)
                                summary["last_successful_state_utc"] = utc()
                            atomic_json(output / "monitor.json", summary)
                            print(
                                f"MCP console monitor utc={summary['utc']} session={expected} status={monitor_status} pages={pages} counts={counts} cursor={cursor['offset']} output={output}",
                                flush=True,
                            )
                            last_report = now
                        if max_pages and pages >= max_pages:
                            break
                        if not data["has_more"]:
                            await asyncio.sleep(knob("OBS_ALERT_MONITOR_POLL_S", 2.0))
    except BaseException as exc:
        cancelled = isinstance(exc, (asyncio.CancelledError, KeyboardInterrupt)) or bool(asyncio.current_task().cancelling())
        summary.update(
            status="cancelled" if cancelled else "failed", error=f"{type(exc).__name__}: {exc}", error_traceback="".join(traceback.format_exception(exc))
        )
        if cancelled and not isinstance(exc, (asyncio.CancelledError, KeyboardInterrupt)):
            raise asyncio.CancelledError from exc
        raise
    else:
        summary["status"] = "completed requested pages"
    finally:
        summary.update(
            utc=utc(),
            ended_utc=utc(),
            connection_active=False,
            native_liveness="not verified at monitor termination; consult the last successful observation time",
        )
        atomic_json(output / "monitor.json", summary)
        atomic_json(output / "result.json", summary)
        print(
            f"MCP console monitor finished status={summary['status']} session={summary['session']} pages={pages} output={output}; native liveness is not asserted",
            flush=True,
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--connection", required=True, type=Path)
    parser.add_argument("--attempt", required=True, type=Path)
    parser.add_argument("--positive-only", action="store_true", help="verify connection and read-only commands without deliberately emitting action errors")
    parser.add_argument("--watch-alerts", action="store_true", help="keep one initialized MCP SDK session following the actual console and native state")
    parser.add_argument("--cursor-file", type=Path)
    parser.add_argument(
        "--max-pages",
        type=int,
        default=knob("OBS_MCP_MONITOR_MAX_PAGES", 0),
        help="explicit bounded monitoring check; zero keeps the initialized MCP session open",
    )
    parser.add_argument(
        "--audit-monitor", type=Path, help="Audit a retained MCP monitor interval against current native Console counters without changing its cursor"
    )
    args = parser.parse_args()
    if args.audit_monitor and any((args.watch_alerts, args.cursor_file, args.max_pages, args.positive_only)):
        parser.error("--audit-monitor is an independent read-only diagnostic")
    if args.watch_alerts and (args.cursor_file is None or args.max_pages < 0):
        parser.error("--watch-alerts requires --cursor-file and nonnegative --max-pages")
    if not args.watch_alerts and (args.cursor_file or args.max_pages):
        parser.error("monitor cursor and page options require --watch-alerts")
    out = (
        args.attempt / "outputs/validation" / ("console_audit" if args.audit_monitor else "mcp_monitor" if args.watch_alerts else "mcp_live") / uuid.uuid4().hex
    )
    out.mkdir(parents=True)
    try:
        if args.audit_monitor:
            audit_monitor(args.connection, args.audit_monitor, out)
        elif args.watch_alerts:
            asyncio.run(monitor(args.connection, out, args.cursor_file, args.max_pages))
        else:
            asyncio.run(validate(args.connection, out, args.positive_only))
    except KeyboardInterrupt:
        if not args.watch_alerts or not (out / "result.json").exists():
            atomic_json(
                out / "result.json",
                {
                    "status": "operator stopped",
                    "native_liveness": "not verified",
                    "cursor_file": str(args.cursor_file),
                    "protocol": str(out / "protocol.jsonl"),
                },
            )
        print(f"MCP workflow stopped; native liveness is not asserted; evidence={out}", flush=True)
    except Exception as exc:
        if not args.watch_alerts or not (out / "result.json").exists():
            atomic_json(
                out / "result.json",
                {
                    "status": "failed",
                    "error": f"{type(exc).__name__}: {exc}",
                    "protocol": str(out / ("protocol.jsonl" if args.watch_alerts else "protocol.json")),
                },
            )
        raise
    else:
        print(f"Native MCP workflow completed output={out}", flush=True)
