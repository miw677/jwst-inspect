"""Verify that publication evidence identifies the complete, unchanged tested source."""

import importlib.util
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from observatory.readiness import source_identity

SCRIPT = Path(__file__).resolve().parents[2] / "tools/observatory/run_component_suite.py"
SPEC = importlib.util.spec_from_file_location("component_suite_runner", SCRIPT)
RUNNER = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(RUNNER)


class ComponentSuiteEvidenceTests(unittest.TestCase):
    def test_reused_allocation_does_not_request_a_new_grant(self):
        command = RUNNER.scheduler_prefix("123", 4, "16G", "02:00:00", "container")
        self.assertEqual(command, ["srun", "--overlap", "--jobid=123", "--ntasks=1", "--cpus-per-task=4"])
        for argument in command:
            self.assertFalse(argument.startswith(("--partition", "--mem", "--time", "--gres")))
        for lane in ("container", "venv"):
            with self.assertRaisesRegex(ValueError, "existing GPU allocation"):
                RUNNER.scheduler_prefix("", 4, "16G", "02:00:00", lane)
        self.assertIn("--partition=cpu", RUNNER.scheduler_prefix("", 4, "16G", "02:00:00", "mcp"))

    def test_production_lane_requires_uuid_and_cpu_lanes_are_explicit_oracles(self):
        for job, gpu in (("", "GPU-fixture"), ("123", ""), ("123", "0")):
            with self.assertRaisesRegex(ValueError, "UUID"):
                RUNNER.lane_execution("container", job, gpu)
        gpu = RUNNER.lane_execution("container", "123", "GPU-fixture")
        self.assertEqual((gpu["role"], gpu["encounter_environment_backend"]), ("production_gpu", "cuda"))
        cpu = RUNNER.lane_execution("venv", "123", "")
        self.assertEqual((cpu["role"], cpu["encounter_environment_backend"]), ("explicit_cpu_scalar_oracle", "scalar"))
        self.assertEqual(RUNNER.lane_execution("mcp", "", "")["role"], "cpu_protocol_exception")

    def test_reuse_refuses_stopped_foreign_insufficient_and_cpu_only_gpu_grants(self):
        base = "JobId=123 JobState=RUNNING UserId=member(1000) NumCPUs=4 AllocTRES=cpu=4,gres/shard:admin=32"
        with patch.object(RUNNER.getpass, "getuser", return_value="member"):
            with patch.object(RUNNER.subprocess, "run", return_value=SimpleNamespace(stdout=base)):
                self.assertEqual(RUNNER.allocation_record("123", "container", 4)["job_id"], "123")
            for record in (base.replace("RUNNING", "COMPLETED"), base.replace("member(", "other("),
                           base.replace("NumCPUs=4", "NumCPUs=1"), base.replace(",gres/shard:admin=32", "")):
                for lane in ("container", "venv"):
                    with patch.object(RUNNER.subprocess, "run", return_value=SimpleNamespace(stdout=record)), self.assertRaises(ValueError):
                        RUNNER.allocation_record("123", lane, 4)

    def test_partial_selection_cannot_claim_complete_lane(self):
        for lane in ("venv", "container"):
            self.assertTrue(RUNNER.suite_selection(lane, "test_*.py", None)["complete_lane"])
            self.assertFalse(RUNNER.suite_selection(lane, "test_film.py", None)["complete_lane"])
            self.assertFalse(RUNNER.suite_selection(lane, "test_*.py", ["test_film"])["complete_lane"])
        self.assertTrue(RUNNER.suite_selection("mcp", "test_*.py", list(RUNNER.MCP_TEST_NAMES))["complete_lane"])
        self.assertFalse(RUNNER.suite_selection("mcp", "test_*.py", ["test_mcp_bridge"])["complete_lane"])

    def test_source_or_test_drift_refuses_green_test_result(self):
        for changed in ("src/observatory/unit.py", "tests/observatory/test_unit.py"):
            with self.subTest(changed=changed), tempfile.TemporaryDirectory() as directory:
                package = Path(directory)
                path = package / changed
                path.parent.mkdir(parents=True)
                path.write_text("value = 'before'\n")
                command = {
                    "lane": "venv",
                    "selection": RUNNER.suite_selection("venv", "test_*.py", None),
                    "source_identity": source_identity(package),
                    "test_identity": RUNNER.test_identity(package),
                }
                original = {"passed": True, "tests": 1, "failures": 0, "errors": 0, "skips": 0}
                accepted = RUNNER.bind_result(original, command, package, 0)
                self.assertTrue(accepted["passed"])
                path.write_text("value = 'after'\n")
                rejected = RUNNER.bind_result(original, command, package, 0)
                self.assertFalse(rejected["passed"])
                self.assertNotEqual(rejected["returncode"], 0)
                self.assertEqual(rejected["child_returncode"], 0)
                self.assertTrue(original["passed"])

    def test_scheduler_failure_cannot_be_hidden_by_green_test_result(self):
        with tempfile.TemporaryDirectory() as directory:
            package = Path(directory)
            command = {
                "lane": "venv",
                "selection": RUNNER.suite_selection("venv", "test_*.py", None),
                "source_identity": source_identity(package),
                "test_identity": RUNNER.test_identity(package),
            }
            result = RUNNER.bind_result({"passed": True}, command, package, 1)
            self.assertFalse(result["passed"])
            self.assertEqual(result["returncode"], 1)


if __name__ == "__main__":
    unittest.main()
