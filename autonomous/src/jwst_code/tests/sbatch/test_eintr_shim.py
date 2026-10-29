"""Tests corresponding to sbatch/eintr_shim.c and its wiring in sbatch/run_webrtc.sh."""

from pathlib import Path
import os
import shutil
import subprocess
import sys
import textwrap

import pytest

ROOT = Path(__file__).resolve().parents[2]
SBATCH = ROOT / "sbatch"

HARNESS = textwrap.dedent("""
    import ctypes, os, select, signal, sys, threading, time
    libc = ctypes.CDLL(None, use_errno=True)
    libc.epoll_wait.argtypes = [ctypes.c_int, ctypes.c_void_p, ctypes.c_int, ctypes.c_int]
    signal.signal(signal.SIGUSR2, lambda *_: None)
    r, w = os.pipe()
    ep = select.epoll(); ep.register(r, select.EPOLLIN)
    events = ctypes.create_string_buffer(12 * 1024)
    result = {}
    def wait(label):
        started = time.monotonic()
        rc = libc.epoll_wait(ep.fileno(), events, 1024, 600)
        result[label] = (rc, ctypes.get_errno(), round(time.monotonic() - started, 2))
    worker = threading.Thread(target=wait, args=("worker",)); worker.start()
    time.sleep(0.15); signal.pthread_kill(worker.ident, signal.SIGUSR2); worker.join()
    timer = threading.Timer(0.15, lambda: os.kill(os.getpid(), signal.SIGUSR2)); timer.start()
    wait("main"); timer.join()
    print(repr(result))
""")


def _run(env):
    completed = subprocess.run([sys.executable, "-c", HARNESS], env=env, capture_output=True, text=True, timeout=30)
    assert completed.returncode == 0, completed.stderr
    return eval(completed.stdout.strip().splitlines()[-1])


@pytest.fixture(scope="module")
def shim(tmp_path_factory):
    if not shutil.which("gcc") or sys.platform != "linux":
        pytest.skip("gcc on Linux is required to build the shim")
    out = tmp_path_factory.mktemp("shim") / "eintr_shim.so"
    subprocess.run(["gcc", "-O2", "-shared", "-fPIC", "-o", str(out), str(SBATCH / "eintr_shim.c"), "-ldl"], check=True)
    return out


def test_worker_thread_waits_are_restarted_and_the_main_thread_keeps_eintr(shim):
    """A worker thread's interrupted epoll_wait runs on to its timeout; the main thread still sees EINTR."""
    env = {key: value for key, value in os.environ.items() if key != "LD_PRELOAD"}
    without = _run(env)
    assert without["worker"][0] == -1 and without["worker"][1] == 4 and without["worker"][2] < 0.5   # EINTR, cut short
    with_shim = _run(dict(env, LD_PRELOAD=str(shim)))
    assert with_shim["worker"][0] == 0 and with_shim["worker"][2] >= 0.55                          # restarted to the timeout
    assert with_shim["main"][0] == -1 and with_shim["main"][1] == 4                                 # unchanged on the main thread


def test_launcher_builds_and_preloads_the_shim_with_an_off_switch():
    """run_webrtc.sh compiles sbatch/eintr_shim.c beside the run's metrics, preloads it in the worker, honours JWST_EINTR_SHIM=0."""
    script = (SBATCH / "run_webrtc.sh").read_text(encoding="utf-8")
    assert 'JWST_EINTR_SHIM:-1' in script and '/eintr_shim.c"' in script
    assert 'gcc -O2 -shared -fPIC -o "${shim_dir}/eintr_shim.so"' in script
    assert 'export LD_PRELOAD="${EINTR_SHIM_SO}${LD_PRELOAD:+:${LD_PRELOAD}}"' in script
    assert script.index("export EINTR_SHIM_SO") < script.index('"${launch[@]}" bash -lc')
