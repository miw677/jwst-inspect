"""Check exact scientific output correspondence and bounded worker failure cleanup."""

import ast
import csv
import json
import os
import tempfile
import threading
import time
import unittest
from collections.abc import Mapping
from concurrent.futures import ThreadPoolExecutor, wait
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
from PIL import Image

from observatory.common import atomic_json, knob, sha256, utc

SOURCE = Path(__file__).resolve().parents[2] / "src/observatory/recorder.py"


def recorder_namespace():
    namespace = dict(np=np, csv=csv, json=json, time=time, os=os, threading=threading, Mapping=Mapping, Image=Image, wait=wait,
                     atomic_json=atomic_json, sha256=sha256, utc=utc, knob=knob, ThreadPoolExecutor=ThreadPoolExecutor)
    tree = ast.parse(SOURCE.read_text())
    nodes = [node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name in {"serializable", "persist", "_persist"}]
    nodes += [node for node in tree.body if isinstance(node, ast.ClassDef) and node.name == "ScientificRecorder"]
    exec(compile(ast.Module(body=nodes, type_ignores=[]), str(SOURCE), "exec"), namespace)
    return namespace


class RecorderPersistenceTests(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.root = Path(self.directory.name)
        self.namespace = recorder_namespace()
        self.payload = {"annotators": {
            "rgb": {"product": {"data": np.arange(96, dtype=np.uint8).reshape(4, 6, 4)}},
            "distance_to_camera": {"product": {"data": np.arange(24, dtype=np.float32).reshape(4, 6)}},
            "semantic_segmentation": {"product": {"data": np.arange(24, dtype=np.uint32).reshape(4, 6)}},
            "instance_segmentation": {"product": {"data": np.arange(24, dtype=np.uint32).reshape(4, 6)}},
            "CameraParams": {"product": {"projection": np.eye(4)}},
        }}
        self.metadata = {"body_names": ["fixture"], "gravity_source_mu_m3_s2": [1.0], "body_mu_m3_s2": [1.0], "radii_m": [[1.0] * 3],
                         "snapshot": {"et": 1.0, "active": [True], "states": [[0.0] * 6], "orientations": {"fixture": np.eye(3).tolist()}},
                         "truth": {"inspector_packet": {"et": 1.0, "environment_branch": "world", "branch": "inspector", "step_id": 1,
                                                         "body_state": [0.0] * 6, "com_state": [0.0] * 6, "body_to_inertial": np.eye(3).tolist()}}}

    def file_contract(self, directory):
        manifest = json.loads((directory / "manifest.json").read_text())
        return [{**row, "path": Path(row["path"]).name} for row in manifest["files"]]

    def test_reused_workers_preserve_every_file_and_manifest_order(self):
        persist = self.namespace["persist"]
        serial = self.root / "serial"
        persist(serial, self.payload, self.metadata)
        expected = self.file_contract(serial)
        for workers in (2, 4):
            with ThreadPoolExecutor(max_workers=workers) as pool:
                for repeat in range(2):
                    output = self.root / f"workers_{workers}_{repeat}"
                    result = persist(output, self.payload, self.metadata, pool, workers)
                    proof = result["persistence"]
                    self.assertEqual(proof["output_workers_requested"], workers)
                    self.assertGreaterEqual(proof["output_workers_effective"], 1)
                    self.assertLessEqual(proof["output_workers_effective"], workers)
                    self.assertTrue(proof["disjoint_output_paths"])
                    self.assertEqual((proof["scene_owners"], proof["frames_in_flight"]), (1, 1))
                    names = {task["path"] for task in proof["worker_tasks"]}
                    self.assertEqual(names, {str(output / row["path"]) for row in expected if row["path"].endswith((".npy", ".png"))})
                    for task in proof["worker_tasks"]:
                        self.assertGreater(task["thread_id"], 0)
                        self.assertLessEqual(task["started_s"], task["finished_s"])
                        self.assertEqual(task["bytes"], Path(task["path"]).stat().st_size)
                    self.assertEqual(self.file_contract(output), expected)
                    for row in expected:
                        self.assertEqual((output / row["path"]).read_bytes(), (serial / row["path"]).read_bytes())
                    self.assertFalse(list(output.glob("*.tmp")))

    def test_failed_worker_drains_other_writes_before_returning_without_manifest(self):
        blocked, release = threading.Event(), threading.Event()
        stall = knob("OBS_RECORDER_TEST_STALL_S", 5.0)
        real_hash = self.namespace["sha256"]

        def fail(path):
            if "_rgb_" in path.name:
                blocked.set()
                if not release.wait(stall):
                    raise RuntimeError("test writer did not make progress")
            if "distance_to_camera" in path.name:
                raise OSError("injected scientific write failure")
            return real_hash(path)

        output = self.root / "failed"
        with ThreadPoolExecutor(max_workers=2) as writers, ThreadPoolExecutor(max_workers=1) as coordinator:
            with patch.dict(self.namespace, {"sha256": fail}):
                future = coordinator.submit(self.namespace["persist"], output, self.payload, self.metadata, writers, 2)
                try:
                    self.assertTrue(blocked.wait(stall))
                    self.assertFalse(future.done())
                    self.assertFalse((output / "manifest.json").exists())
                finally:
                    release.set()
                with self.assertRaisesRegex(OSError, "injected"):
                    future.result(timeout=stall)
                self.assertFalse((output / "manifest.json").exists())
                self.assertFalse(list(output.glob("*.tmp")))

    def test_ambiguous_array_names_cannot_race_on_one_output_path(self):
        payload = {**self.payload, "a_b": np.zeros(2), "a": {"b": np.ones(2)}}
        output = self.root / "collision"
        with ThreadPoolExecutor(max_workers=2) as pool, self.assertRaisesRegex(ValueError, "duplicate scientific output"):
            self.namespace["persist"](output, payload, self.metadata, pool, 2)
        self.assertFalse((output / "manifest.json").exists())

    def test_retained_full_payload_remains_byte_identical(self):
        selected = os.getenv("OBS_RECORDER_TEST_MANIFEST")
        if not selected:
            self.skipTest("set OBS_RECORDER_TEST_MANIFEST to a retained capture for the pinned-container equality check")
        manifest_path = Path(selected)
        manifest = json.loads(manifest_path.read_text())
        for row in manifest["files"]:
            path = Path(row["path"])
            self.assertEqual(path.stat().st_size, row["bytes"])
            self.assertEqual(sha256(path), row["sha256"])

        def hydrate(value):
            if isinstance(value, dict) and set(value) == {"array_file", "shape", "dtype"}:
                array = np.load(manifest_path.parent / value["array_file"], allow_pickle=False)
                self.assertEqual((list(array.shape), str(array.dtype)), (value["shape"], value["dtype"]))
                return array
            if isinstance(value, dict):
                return {key: hydrate(item) for key, item in value.items()}
            if isinstance(value, list):
                return [hydrate(item) for item in value]
            return value

        payload = hydrate(json.loads((manifest_path.parent / "replicator.json").read_text()))
        metadata = json.loads((manifest_path.parent / "state.json").read_text())
        output = self.root / "retained"
        with ThreadPoolExecutor(max_workers=4) as pool:
            result = self.namespace["persist"](output, payload, metadata, pool, 4)
        print(f"Retained payload persistence evidence: {json.dumps(result['persistence'], sort_keys=True)}", flush=True)
        self.assertEqual(self.file_contract(output), [{**row, "path": Path(row["path"]).name} for row in manifest["files"]])
        for row in manifest["files"]:
            self.assertEqual((output / Path(row["path"]).name).read_bytes(), Path(row["path"]).read_bytes())

    def test_worker_knob_serial_and_reusable_pool_lifecycle(self):
        kind = self.namespace["ScientificRecorder"]
        for count in (1, 4):
            with patch.dict(os.environ, {"OBS_CAPTURE_OUTPUT_WORKERS": str(count)}):
                recorder = kind(SimpleNamespace(recording=SimpleNamespace(state=lambda: {})))
            self.assertEqual(recorder.output_workers, count)
            self.assertEqual(recorder.output_pool is None, count == 1)
            self.assertEqual(recorder.state()["output_workers"], {"requested": count, "effective_last_capture": 0, "evidence": None,
                                                                  "policy": "independent array and PNG outputs within one held frame"})
            pool = recorder.output_pool
            recorder.close()
            if pool is not None:
                with self.assertRaisesRegex(RuntimeError, "shutdown"):
                    pool.submit(lambda: None)
        with patch.dict(os.environ, {"OBS_CAPTURE_OUTPUT_WORKERS": "0"}), self.assertRaisesRegex(ValueError, "must be positive"):
            kind(SimpleNamespace())


if __name__ == "__main__":
    unittest.main()
