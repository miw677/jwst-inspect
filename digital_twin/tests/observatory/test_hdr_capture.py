"""Verify original HDR bytes, paired writer completion and explicit capture failures."""

import ast
import asyncio
import ctypes
import json
import os
import sys  # noqa: F401  names reached through exec namespaces built from globals()
import tempfile
import unittest
from collections.abc import Callable, Sequence
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import patch

import numpy as np

try:
    import OpenEXR
except ModuleNotFoundError as exc:
    # the OpenEXR pin lives in the attempt validation environment; the container lane records this module as skipped, never as an error
    raise unittest.SkipTest(f"OpenEXR is pinned in the venv lane only: {exc}") from exc

from observatory import hdr_capture as hdr

FORMATS = SimpleNamespace(RGBA16_SFLOAT="RGBA16_SFLOAT", RGB32_SFLOAT="RGB32_SFLOAT", RGBA32_SFLOAT="RGBA32_SFLOAT")


def deliver(callback, array):
    raw = array.tobytes()
    owner = ctypes.create_string_buffer(raw)
    new = ctypes.pythonapi.PyCapsule_New
    new.restype = ctypes.py_object
    new.argtypes = [ctypes.c_void_p, ctypes.c_char_p, ctypes.c_void_p]
    capsule = new(ctypes.cast(owner, ctypes.c_void_p), b"hdr-test-buffer", None)
    callback(capsule, len(raw), array.shape[1], array.shape[0], FORMATS.RGBA16_SFLOAT if array.dtype == np.float16 else FORMATS.RGBA32_SFLOAT)
    ctypes.memset(owner, 0, len(raw))


class CaptureBase:
    def __init__(self, names, paths, format_desc):
        self.names = names
        self.paths = paths
        self.format_desc = format_desc
        self.frame_info = {"frame_number": 10, "resolution": (10, 4)}
        self.result = None

    async def wait_for_result(self):
        while self.result is None:
            await asyncio.sleep(0)
        return self.result

    def deliver_aov_buffer(self, callback, aov):
        self.callback = callback

    def save_aov_to_file(self, path, aov, format_desc):
        self.writer_requested = True


class HdrCaptureTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        self.path = self.root / "001.exr"
        self.array = np.full((4, 10, 4), 1e-7, dtype=np.float32)
        self.array[:, :, 3] = 1.0
        self.frames = 0
        self.events = []
        self.capture = None
        self.write_frame = 4
        self.callback_frame = 2
        self.error = None

        def schedule(capture):
            self.capture = capture
            capture.capture_aov(str(self.path), {"name": "HdrColor", "texture": {"rp_resource": object()}})
            capture.result = ["HdrColor"]

        self.view = SimpleNamespace(schedule_capture=schedule)

        async def update():
            await asyncio.sleep(0.001)
            self.frames += 1
            if self.frames == self.callback_frame:
                deliver(self.capture.callback, self.array)
            if self.frames == self.write_frame:
                if self.error:
                    raise self.error
                OpenEXR.File({}, {"RGBA": self.array.astype(np.float16)}).write(str(self.path))

        self.app = SimpleNamespace(next_update_async=update)

    def run_capture(self):
        return asyncio.run(hdr.capture_hdr(self.view, self.path, self.app, lambda phase, *args: self.events.append(phase), OpenEXR, CaptureBase, FORMATS))

    def test_callback_lifetime_and_exact_precision_survive_half_writer(self):
        result = self.run_capture()
        native = np.load(result["npy"]["path"])
        self.assertTrue(np.array_equal(native, self.array))
        self.assertEqual(Path(result["raw"]["path"]).read_bytes(), self.array.tobytes())
        self.assertEqual(result["dtype"], "<f4")
        self.assertEqual(result["file"]["dtype"], "<f2")
        self.assertGreater(result["pair"]["max_absolute_file_native_difference"], 0)
        self.assertTrue(result["pair"]["file_matches_native_after_dtype_conversion"])
        self.assertEqual(self.events[-1], "writer completed")
        self.assertGreaterEqual(self.frames, self.write_frame)

    def test_nonempty_partial_file_is_not_completion(self):
        original = self.app.next_update_async

        async def update():
            await original()
            if self.frames == 1:
                self.path.write_bytes(b"incomplete exr header")

        self.app.next_update_async = update
        result = self.run_capture()
        self.assertTrue(result["file"]["full_decode"])
        self.assertGreaterEqual(self.frames, 4)

    def test_unknown_format_and_padded_buffer_rejected_without_guess(self):
        with self.assertRaisesRegex(ValueError, "unsupported"):
            hdr.buffer_array(self.array.tobytes(), 10, 4, "unknown", FORMATS)
        with self.assertRaisesRegex(ValueError, "byte count"):
            hdr.buffer_array(self.array.tobytes() + b"padding", 10, 4, FORMATS.RGBA32_SFLOAT, FORMATS)
        array, info = hdr.buffer_array(self.array.astype(np.float16).tobytes(), 10, 4, FORMATS.RGBA16_SFLOAT, FORMATS)
        self.assertEqual(array.dtype, np.float16)
        self.assertEqual(info["buffer_size"], array.nbytes)

    def test_missing_callback_stalls_instead_of_accepting_existing_file(self):
        self.callback_frame = -1
        with patch.dict("os.environ", {"OBS_CAPTURE_WRITE_STALL_S": ".05"}), self.assertRaisesRegex(RuntimeError, "callback or writer stalled"):
            self.run_capture()
        self.assertIn("error", json.loads(self.path.with_suffix(".capture.json").read_text()))

    def test_missing_writer_stalls_and_retains_copied_original_bytes(self):
        self.write_frame = -1
        with patch.dict("os.environ", {"OBS_CAPTURE_WRITE_STALL_S": ".05"}), self.assertRaisesRegex(RuntimeError, "callback or writer stalled"):
            self.run_capture()
        self.assertEqual(self.path.with_suffix(".raw").read_bytes(), self.array.tobytes())

    def test_file_from_another_frame_cannot_be_certified(self):
        original = self.app.next_update_async

        async def update():
            await original()
            if self.frames == self.write_frame:
                OpenEXR.File({}, {"RGBA": np.ones_like(self.array, dtype=np.float16)}).write(str(self.path))

        self.app.next_update_async = update
        with self.assertRaisesRegex(RuntimeError, "beyond writer dtype"):
            self.run_capture()
        self.assertEqual(self.path.with_suffix(".raw").read_bytes(), self.array.tobytes())

    def test_duplicate_callback_and_invalid_resource_are_errors(self):
        capture = hdr.dual_capture_type(CaptureBase, FORMATS)(self.path)
        capture.capture_aov(str(self.path), {"name": "HdrColor", "texture": {"rp_resource": None}})
        self.assertIsInstance(capture.error, RuntimeError)
        capture = hdr.dual_capture_type(CaptureBase, FORMATS)(self.path)
        deliver(capture.on_buffer, self.array)
        deliver(capture.on_buffer, self.array)
        self.assertIn("more than once", str(capture.error))

    def test_cancelled_readback_keeps_original_error_and_bytes(self):
        self.error = asyncio.CancelledError()
        with self.assertRaises(asyncio.CancelledError):
            self.run_capture()
        self.assertEqual(self.path.with_suffix(".raw").read_bytes(), self.array.tobytes())
        self.assertIn("CancelledError", json.loads(self.path.with_suffix(".capture.json").read_text())["error"])

    def test_readback_rejects_file_changed_during_decode(self):
        class Reader:
            def __enter__(inner):
                return SimpleNamespace(channels=lambda: {"RGBA": SimpleNamespace(pixels=self.array)})

            def __exit__(inner, *args):
                self.path.write_bytes(b"changed file size")

        self.path.write_bytes(b"x")
        with self.assertRaisesRegex(RuntimeError, "changed during"):
            hdr.read_exr(SimpleNamespace(File=lambda path: Reader()), self.path)

    def test_changed_file_after_completed_decode_cannot_reuse_stale_result(self):
        async def exercise():
            OpenEXR.File({}, {"RGBA": self.array}).write(str(self.path))
            state = hdr.ExrReadback(self.path, OpenEXR)
            self.assertIsNone(state.poll())
            await state.future
            old = state.future.result()[1]["sha256"]
            replacement = np.ones_like(self.array)
            OpenEXR.File({}, {"RGBA": replacement}).write(str(self.path))
            self.assertIsNone(state.poll())
            self.assertIsNotNone(state.future)
            await state.future
            pixels, record = state.poll()
            self.assertNotEqual(record["sha256"], old)
            np.testing.assert_array_equal(pixels, replacement)
            state.close()

        asyncio.run(exercise())

    def test_file_only_readback_reuses_complete_decode_and_liveness(self):
        original = self.app.next_update_async

        async def update():
            await asyncio.sleep(0.001)
            self.frames += 1
            if self.frames == 1:
                self.path.write_bytes(b"partial")
            if self.frames == 3:
                OpenEXR.File({}, {"RGBA": self.array}).write(str(self.path))

        self.app.next_update_async = update
        pixels, record = asyncio.run(hdr.wait_exr(self.path, OpenEXR, self.app, lambda *args: self.events.append(args[0])))
        self.assertTrue(np.array_equal(pixels, self.array))
        self.assertTrue(record["full_decode"])
        self.assertEqual(self.events[-1], "writer completed")

    def test_late_callback_after_cancel_retains_bytes_without_reporting_success(self):
        capture = hdr.dual_capture_type(CaptureBase, FORMATS)(self.path)
        capture.abandoned = True
        capture.error = asyncio.CancelledError()
        deliver(capture.on_buffer, self.array)
        self.assertEqual(self.path.with_suffix(".raw").read_bytes(), self.array.tobytes())
        self.assertIn("CancelledError", json.loads(self.path.with_suffix(".capture.json").read_text())["error"])

    def test_installed_delegate_uses_identical_resource_and_frame_metadata(self):
        path = os.environ.get("OBS_HDR_CAPTURE_SOURCE")
        if not path:
            self.skipTest("installed capture source witness requires pinned validation input")
        source = Path(path)
        tree = ast.parse(source.read_bytes())
        nodes = [node for node in tree.body if isinstance(node, ast.ClassDef)]
        namespace = {
            "asyncio": asyncio,
            "Any": Any,
            "Callable": Callable,
            "Sequence": Sequence,
            "carb": SimpleNamespace(log_error=lambda value: None),
            "omni": SimpleNamespace(kit=SimpleNamespace(app=SimpleNamespace(get_app=lambda: self.app))),
        }
        exec(compile(ast.Module(body=nodes, type_ignores=[]), str(source), "exec"), namespace)
        resource = object()
        metadata = object()
        calls = []

        def callback(fn, rp, **kwargs):
            calls.append(("callback", rp, kwargs["metadata"]))
            deliver(fn, self.array)

        def file(path, rp, **kwargs):
            calls.append(("file", rp, kwargs["metadata"]))
            OpenEXR.File({}, {"RGBA": self.array.astype(np.float16)}).write(path)

        api = SimpleNamespace(capture_next_frame_rp_resource_callback=callback, capture_next_frame_rp_resource_to_file=file)

        class Base(namespace["MultiAOVFileCapture"]):
            @property
            def render_capture(inner):
                return api

        def schedule(capture):
            capture.capture(
                {"HdrColor": {"name": "HdrColor", "texture": {"rp_resource": resource}}},
                {"frame_number": 10, "resolution": (10, 4), "metadata": metadata},
                None,
                None,
            )

        async def update():
            await asyncio.sleep(0.001)

        namespace["omni"].kit.app.get_app = lambda: SimpleNamespace(next_update_async=update)
        result = asyncio.run(
            hdr.capture_hdr(
                SimpleNamespace(schedule_capture=schedule), self.path, SimpleNamespace(next_update_async=update), lambda *args: None, OpenEXR, Base, FORMATS
            )
        )
        self.assertEqual(calls, [("callback", resource, metadata), ("file", resource, metadata)])
        self.assertTrue(result["pair"]["file_matches_native_after_dtype_conversion"])


if __name__ == "__main__":
    unittest.main()
