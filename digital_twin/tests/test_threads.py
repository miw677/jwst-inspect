"""Threads started by dtlib.threads.spawn from short-lived threads keep printing in a real ipykernel, where plain nested threads can reuse a dead thread's id and spin the kernel's parent walk (D-apmc5-725)."""

from __future__ import annotations

import os
import time
from pathlib import Path

import pytest

jupyter_client = pytest.importorskip("jupyter_client.manager")

SRC = Path(__file__).resolve().parents[1] / "src"
ROUNDS = int(os.environ.get("DT_TEST_THREAD_ROUNDS", "400"))
QUIET_S = float(os.environ.get("DT_TEST_THREAD_QUIET_S", "30"))
# the S2R gold search's shape: an executor worker launches a thread that outlives it, so the next worker and the next launch take each other's ids
BODY = """
import threading
from concurrent.futures import ThreadPoolExecutor
from dtlib import threads

children = []

def worker(k):
    release = threading.Event()
    def child():
        print("child line", flush=True)
        release.wait()
    children.append((threads.spawn(child, name=f"child-{k}"), release))
    print(f"worker {k} done", flush=True)

for k in range(ROUNDS):
    with ThreadPoolExecutor(max_workers=1, thread_name_prefix="capture") as pool:
        pool.submit(worker, k).result()
    thread, release = children.pop()
    release.set()
    thread.join()
print(f"ROUNDS DONE {ROUNDS}", flush=True)
"""


def test_spawned_threads_outliving_their_starters_keep_printing_in_a_real_kernel() -> None:
    env = {**os.environ, "PYTHONPATH": os.pathsep.join(filter(None, [str(SRC), os.environ.get("PYTHONPATH", "")]))}
    manager, client = jupyter_client.start_new_kernel(kernel_name="python3", env=env)
    try:
        msg_id = client.execute(f"ROUNDS = {ROUNDS}\n" + BODY)
        done, errors, last = False, [], time.monotonic()
        while time.monotonic() - last < QUIET_S:
            try:
                msg = client.get_iopub_msg(timeout=1.0)
            except Exception:
                continue
            if msg["parent_header"].get("msg_id") != msg_id:
                continue
            last = time.monotonic()
            content = msg["content"]
            done = done or f"ROUNDS DONE {ROUNDS}" in content.get("text", "")
            if msg["msg_type"] == "error":
                errors.append(f"{content['ename']}: {content['evalue']}")
            if msg["msg_type"] == "status" and content["execution_state"] == "idle":
                break
        assert not errors, errors
        assert done, f"no output for {QUIET_S:.0f} s before {ROUNDS} rounds finished; the kernel's parent walk is spinning"
    finally:
        client.stop_channels()
        manager.shutdown_kernel(now=True)
