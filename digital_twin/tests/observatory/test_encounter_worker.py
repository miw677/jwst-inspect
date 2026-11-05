import copy
import json
import os
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

from observatory.common import knob
from observatory.encounter_worker import SolverProcess


class Stub:
    def __init__(self, et):
        self.et = et

    def advance(self, environment):
        if environment.get("fail"):
            raise ValueError("requested failure")
        self.et = environment["et"]
        return {"et": self.et, "pid": os.getpid()}


class SolverProcessProtocolTests(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.solver = SolverProcess(self.directory.name, knob)

    def tearDown(self):
        self.solver.close()
        self.directory.cleanup()

    def test_the_child_advances_the_core_it_receives_and_returns_it(self):
        core, result, elapsed = self.solver.advance(Stub(1.0), {"et": 6.0})
        self.assertEqual(core.et, 6.0)
        self.assertEqual(result["et"], 6.0)
        self.assertNotEqual(result["pid"], os.getpid())
        self.assertGreaterEqual(elapsed, 0.0)
        core, result, _ = self.solver.advance(core, {"et": 11.0})
        self.assertEqual((core.et, result["et"]), (11.0, 11.0))

    def test_the_child_is_pointed_at_the_cuda_libraries_the_parent_mapped(self):
        from observatory.encounter_worker import loaded_cuda_library_directories

        with tempfile.TemporaryDirectory() as directory:
            maps = Path(directory) / "maps"
            maps.write_text(
                "7f00-7f01 r-xp 00000000 00:00 1 /bundle/nvidia/cuda_nvrtc/lib/libnvrtc.so.12\n"
                "7f02-7f03 r-xp 00000000 00:00 2 /bundle/nvidia/cuda_runtime/lib/libcudart.so.12\n"
                "7f04-7f05 r-xp 00000000 00:00 3 /usr/lib/libc.so.6\n"
                "7f06-7f07 rw-p 00000000 00:00 0 [heap]\n"
                "7f08-7f09 r-xp 00000000 00:00 4 /bundle/nvidia/cuda_nvrtc/lib/libnvrtc-builtins.so.12.8\n"
            )
            self.assertEqual(loaded_cuda_library_directories(maps), ["/bundle/nvidia/cuda_nvrtc/lib", "/bundle/nvidia/cuda_runtime/lib"])
            self.assertEqual(loaded_cuda_library_directories(Path(directory) / "absent"), [])

    def test_another_interpreter_searches_the_callers_path_after_its_own(self):
        from unittest.mock import patch

        from observatory import encounter_worker

        captured = {}

        class Popen:
            def __init__(self, argv, **kwargs):
                captured.update(argv=argv, env=kwargs["env"])

        foreign = Path(self.directory.name) / "python"
        foreign.write_text("")
        # the container lane's path carries the Kit interpreter's own standard library, which must not shadow the child's
        kit_stdlib = "/isaac-sim/kit/python/lib/python3.12"
        caller = "/caller/tests"
        package = str(Path(encounter_worker.__file__).resolve().parents[1])

        def configured(name, default):
            return str(foreign) if name == "OBS_ENCOUNTER_SOLVER_PYTHON" else knob(name, default)

        with patch.object(encounter_worker.subprocess, "Popen", Popen), patch.dict(os.environ, {"PYTHONPATH": os.pathsep.join([kit_stdlib, package, caller])}):
            SolverProcess(self.directory.name, configured)
        self.assertEqual(captured["argv"][0], str(foreign))
        self.assertEqual(captured["env"]["PYTHONPATH"], package)
        appended = captured["env"][encounter_worker.APPENDED_PATH_ENV].split(os.pathsep)
        # the caller's PYTHONPATH first, then its sys.path, where a test module importing this one lives
        self.assertEqual(appended[:2], [kit_stdlib, caller])
        self.assertIn(str(Path(__file__).resolve().parent), [str(Path(entry).resolve()) for entry in appended])
        self.assertNotIn(package, appended)
        own = ["/child/lib/python3.11", caller]
        added = encounter_worker.append_caller_path(captured["env"], own)
        self.assertEqual(added[0], kit_stdlib)
        self.assertEqual(own[:3], ["/child/lib/python3.11", caller, kit_stdlib])

    def test_the_solver_imports_without_usd_as_kits_plain_interpreter_requires(self):
        import subprocess

        code = 'import sys; sys.modules["pxr"] = None; import observatory.encounter, observatory.encounter_worker; print("imported")'
        answer = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, env={**os.environ, "PYTHONPATH": os.pathsep.join(sys.path)})
        self.assertEqual(answer.stdout.strip(), "imported", answer.stderr)

    def test_a_failed_interval_is_raised_with_the_child_traceback_and_the_worker_survives(self):
        with self.assertRaisesRegex(ValueError, "requested failure") as caught:
            self.solver.advance(Stub(1.0), {"et": 6.0, "fail": True})
        self.assertTrue(any("raised in encounter solver worker" in note for note in caught.exception.__notes__))
        core, _, _ = self.solver.advance(Stub(1.0), {"et": 2.0})
        self.assertEqual(core.et, 2.0)


class FrameTransportTests(unittest.TestCase):
    def test_a_frame_larger_than_the_pipe_arrives_whole_through_partial_writes(self):
        import fcntl
        import pickle
        import threading
        import time

        from observatory.encounter_worker import HEADER, read_exact, write_frame

        read_end, write_end = os.pipe()
        # a non-blocking write end takes only what fits in the kernel's pipe buffer on each write, as an interrupted unbuffered write does
        flags = fcntl.fcntl(write_end, fcntl.F_GETFL)
        fcntl.fcntl(write_end, fcntl.F_SETFL, flags | os.O_NONBLOCK)
        capacity = fcntl.fcntl(write_end, getattr(fcntl, "F_GETPIPE_SZ", 1032))
        payload = {"id": "frame", "blob": os.urandom(4 * capacity)}
        received = {}

        def reader():
            time.sleep(0.2)
            size = HEADER.unpack(read_exact(read_end, HEADER.size, 0.5, lambda: None))[0]
            received["payload"] = pickle.loads(read_exact(read_end, size, 0.5, lambda: None))

        thread = threading.Thread(target=reader)
        thread.start()
        with open(write_end, "wb", buffering=0) as stream:
            write_frame(stream, payload)
        thread.join(10)
        os.close(read_end)
        self.assertFalse(thread.is_alive(), "the reader never received the whole frame")
        self.assertEqual(received["payload"], payload)


@unittest.skipUnless(os.environ.get("OBS_ATTEMPT"), "OBS_ATTEMPT names the attempt whose retained encounter checkpoints these tests replay")
@unittest.skipUnless(os.environ.get("SLURM_JOB_ID"), "retained checkpoints integrate on the CUDA environment backend, which needs an allocation")
class SolverProcessEquivalenceTests(unittest.TestCase):
    def checkpoints(self):
        from observatory.encounter import Encounter

        root = Path(os.environ["OBS_ATTEMPT"]) / "outputs/encounters"
        count = int(knob("OBS_TEST_SOLVER_EQUIVALENCE_INTERVALS", 2))
        for directory in sorted(root.glob("*/*/"), key=lambda path: path.stat().st_mtime, reverse=True):
            # the service writes checkpoints in epoch order, so write order pairs each with the next without reading the whole branch
            paths = sorted(directory.glob("*.checkpoint.json"), key=lambda path: path.stat().st_mtime)[: count + 1]
            found = []
            for earlier, later in zip(paths, paths[1:], strict=False):
                first, second = json.loads(earlier.read_text()), json.loads(later.read_text())
                try:
                    core = Encounter.restore(first["core"])
                except (KeyError, ValueError):
                    # written by another source or an older configuration schema; only this source's checkpoints replay
                    break
                if float(second["core"]["et"]) <= float(first["core"]["et"]):
                    break
                found.append((core, json.loads(Path(second["receipt"]).read_text())["environment"]))
            if len(found) == count:
                return found
        self.skipTest("no retained checkpoint restores under this source")

    def test_the_worker_integrates_exactly_what_the_process_integrates(self):
        from unittest.mock import patch

        from observatory.encounter_service import plain

        pairs = self.checkpoints()
        # bit-for-bit needs one integrator and one interpreter on both sides; the compiled kernel has its own tolerance test
        with tempfile.TemporaryDirectory() as directory, patch.dict(os.environ, {"OBS_ENCOUNTER_KERNEL": "python", "OBS_ENCOUNTER_SOLVER_PYTHON": sys.executable}):
            solver = SolverProcess(directory, knob)
            try:
                for core, environment in pairs:
                    local = copy.deepcopy(core)
                    expected = local.advance(copy.deepcopy(environment))
                    remote, result, _ = solver.advance(copy.deepcopy(core), copy.deepcopy(environment))
                    self.assertEqual(json.dumps(plain(result), sort_keys=True), json.dumps(plain(expected), sort_keys=True))
                    self.assertEqual(json.dumps(plain(remote.interval_records), sort_keys=True), json.dumps(plain(local.interval_records), sort_keys=True))
            finally:
                solver.close()

    def test_receipts_written_after_the_answer_equal_those_written_before_it(self):
        from unittest.mock import patch

        pairs = self.checkpoints()
        written = {}
        for lag in ("0", "1"):
            directory = Path(tempfile.mkdtemp())
            with patch.dict(os.environ, {"OBS_ENCOUNTER_KERNEL": "python", "OBS_ENCOUNTER_SOLVER_PYTHON": sys.executable}):
                solver = SolverProcess(directory, knob, receipt_lag=int(lag))
                try:
                    for index, (core, environment) in enumerate(pairs):
                        solver.advance(copy.deepcopy(core), copy.deepcopy(environment), persist={"directory": str(directory), "identifier": f"interval{index}", "arrival": None})
                    # a reader of the directory sees every answered interval once it has flushed
                    solver.flush()
                    latest = json.loads((directory / "latest.json").read_text())
                    self.assertEqual(Path(latest["receipt"]).name, f"interval{len(pairs) - 1}.json")
                finally:
                    solver.close()
            written[lag] = directory
        for index in range(len(pairs)):
            receipts = [json.loads((written[lag] / f"interval{index}.json").read_text()) for lag in ("0", "1")]
            for receipt in receipts:
                receipt.pop("created_utc")
                receipt["integration"].pop("solver_pid")
            self.assertEqual(receipts[0], receipts[1])
            cores = [json.loads((written[lag] / f"interval{index}.checkpoint.json").read_text())["core"] for lag in ("0", "1")]
            self.assertEqual(json.dumps(cores[0], sort_keys=True), json.dumps(cores[1], sort_keys=True))


if __name__ == "__main__":
    unittest.main()
