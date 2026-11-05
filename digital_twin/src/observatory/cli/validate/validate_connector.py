"""Exercise the actual native dispatch method and retained transport failure bytes."""

import argparse
import ast
import json
import socket
import threading
import traceback
import uuid
from pathlib import Path

from observatory.layout import package_root

study = package_root()
from control import call

from observatory.common import atomic_json, sha256


def main(root):
    output = root / "outputs/validation/connector" / uuid.uuid4().hex
    output.mkdir(parents=True)
    extension = study.parents[2] / "src/exts/dt.solar.observatory/dt_solar_observatory/extension.py"
    tree = ast.parse(extension.read_text())
    owner = next(node for node in tree.body if isinstance(node, ast.ClassDef) and node.name == "MCPExtension")
    method = next(node for node in owner.body if isinstance(node, ast.FunctionDef) and node.name == "_execute_command")
    method.returns = None
    for arg in method.args.args:
        arg.annotation = None
    scope = {"traceback": traceback}
    exec(compile(ast.Module(body=[method], type_ignores=[]), str(extension), "exec"), scope)

    class Endpoint:
        _execute_command = scope["_execute_command"]

        def _stage_pending(self):
            return False

    endpoint = Endpoint()
    endpoint._registry = {
        "accepted": lambda: {"status": "accepted", "operation": "fixture-operation"},
        "failed": lambda: {"status": "error", "message": "fixture failure", "prerequisite": "fixture dependency"},
    }
    listener = socket.socket()
    listener.bind(("127.0.0.1", 0))
    listener.listen()
    config = output / "connection.json"
    atomic_json(config, {"session": "fixture-session", "host": "127.0.0.1", "port": listener.getsockname()[1], "log_directory": str(output)})

    def serve():
        try:
            for _ in range(3):
                conn, _ = listener.accept()
                with conn:
                    request = json.loads(conn.recv(65536))
                    if request["type"] == "partial":
                        conn.sendall(b'{"status":')
                        continue
                    response = endpoint._execute_command(request)
                    conn.sendall(json.dumps(response).encode())
        finally:
            listener.close()

    thread = threading.Thread(target=serve)
    thread.start()
    accepted = call(config, "accepted")
    failed = call(config, "failed")
    assert accepted["status"] == "success" and accepted["result"]["status"] == "accepted" and accepted["result"]["operation"] == "fixture-operation"
    assert failed["status"] == "error" and failed["prerequisite"] == "fixture dependency"
    try:
        call(config, "partial")
    except ConnectionError:
        pass
    else:
        raise AssertionError("partial response did not raise")
    thread.join()
    ledger = [json.loads(line) for line in (output / "connector.jsonl").read_text().splitlines()]
    assert bytes.fromhex(ledger[-1]["response_bytes_hex"]) == b'{"status":' and ledger[-1]["outcome"].startswith("unknown")
    atomic_json(
        output / "result.json",
        {
            "passed": True,
            "actual_dispatch_source": str(extension),
            "dispatch_sha256": sha256(extension),
            "client_sha256": sha256(study / "tools/observatory/control.py"),
            "checks": [
                "accepted operation survives TCP envelope",
                "structured prerequisites survive errors",
                "partial bytes and unknown outcome retained before rethrow",
            ],
            "ledger_path": str(output / "connector.jsonl"),
        },
    )
    print(f"Connector dispatch and transport checks passed evidence={output / 'result.json'}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--attempt", type=Path, required=True)
    main(parser.parse_args().attempt)
