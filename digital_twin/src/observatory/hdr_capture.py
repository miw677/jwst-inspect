"""Retain exact native HDR callback bytes and verify their paired EXR writer output."""

import asyncio
import ctypes
import importlib
import os
import sys
import time
from pathlib import Path

import numpy as np

from .common import atomic_json, knob, sha256, utc


def openexr_reader():
    directory = os.environ.get("OBS_HDR_OPENEXR_PATH")
    if directory:
        directory = Path(directory).resolve(strict=True)
        sys.path.insert(0, str(directory))
    try:
        module = importlib.import_module("OpenEXR")
    finally:
        if directory:
            sys.path.remove(str(directory))
    path = Path(module.__file__).resolve(strict=True)
    if directory and path.parent != directory:
        raise RuntimeError(f"HDR OpenEXR module differs from the explicitly selected directory: {path}")
    return module, {"path": str(path), "sha256": sha256(path), "version": module.__version__}


def copy_capsule(capsule, size):
    if not isinstance(size, int) or size <= 0:
        raise ValueError("native HDR callback byte count must be positive")
    get_name = ctypes.pythonapi.PyCapsule_GetName
    get_name.restype = ctypes.c_char_p
    get_name.argtypes = [ctypes.py_object]
    get_pointer = ctypes.pythonapi.PyCapsule_GetPointer
    get_pointer.restype = ctypes.c_void_p
    get_pointer.argtypes = [ctypes.py_object, ctypes.c_char_p]
    pointer = get_pointer(capsule, get_name(capsule))
    if not pointer:
        raise ValueError("native HDR callback capsule has no buffer")
    return ctypes.string_at(pointer, size)


def buffer_array(raw, width, height, byte_format, formats):
    choices = (("RGBA16_SFLOAT", "float16", 4), ("RGB32_SFLOAT", "float32", 3), ("RGBA32_SFLOAT", "float32", 4))
    selected = next(((name, dtype, channels) for name, dtype, channels in choices if byte_format == getattr(formats, name)), None)
    if selected is None:
        raise ValueError(f"unsupported native HDR callback format: {byte_format}")
    name, dtype, channels = selected
    dtype = np.dtype(dtype)
    if width <= 0 or height <= 0 or len(raw) != width * height * channels * dtype.itemsize:
        raise ValueError("native HDR callback byte count differs from its tightly packed dimensions")
    array = np.frombuffer(raw, dtype=dtype).reshape(height, width, channels)
    if not np.isfinite(array).all():
        raise ValueError("native HDR callback contains nonfinite values")
    return array, {
        "texture_format": name,
        "format_repr": str(byte_format),
        "dtype": dtype.str,
        "byteorder": sys.byteorder,
        "shape": list(array.shape),
        "order": "C",
        "buffer_size": len(raw),
    }


def dual_capture_type(base, formats):
    class DualHdrCapture(base):
        def __init__(self, path):
            super().__init__(["HdrColor"], [str(path)], format_desc={"format": "exr", "compression": "zip"})
            self.path = Path(path)
            self.raw = None
            self.array = None
            self.metadata = {}
            self.error = None
            self.callback_count = 0
            self.submission_count = 0
            self.submitted = False
            self.abandoned = False

        def capture_aov(self, path, aov):
            try:
                self.submission_count += 1
                if self.submission_count != 1 or aov["name"] != "HdrColor" or aov["texture"]["rp_resource"] is None:
                    raise RuntimeError("HDR capture requires one valid HdrColor resource")
                self.metadata["frame_info"] = {
                    key: value for key, value in self.frame_info.items() if key in ("frame_number", "swh_frame_number", "resolution", "viewport_handle")
                }
                self.metadata.update(aov=aov["name"], same_frame_submission=True, submitted_at=utc())
                self.deliver_aov_buffer(self.on_buffer, aov)
                self.save_aov_to_file(path, aov, self.format_desc)
                self.submitted = True
            except BaseException as exc:
                self.error = exc

        def on_buffer(self, capsule, size, width, height, byte_format):
            try:
                self.callback_count += 1
                if self.callback_count != 1:
                    raise RuntimeError("HDR callback delivered more than once")
                self.raw = copy_capsule(capsule, size)
                self.metadata.update(callback_at=utc(), buffer_size=size, width=width, height=height, format_repr=str(byte_format))
                self.array, description = buffer_array(self.raw, width, height, byte_format, formats)
                self.metadata.update(description)
            except BaseException as exc:
                self.error = exc
            if self.abandoned:
                try:
                    persist_buffer(self)
                except Exception as exc:
                    self.metadata["late_callback_persistence_error"] = f"{type(exc).__name__}: {exc}"

    return DualHdrCapture


def persist_buffer(capture):
    record = dict(capture.metadata)
    record.update(callback_count=capture.callback_count, submission_count=capture.submission_count)
    if capture.raw is not None:
        path = capture.path.with_suffix(".raw")
        temporary = path.with_suffix(".raw.tmp")
        temporary.write_bytes(capture.raw)
        temporary.replace(path)
        record["raw"] = {"path": str(path), "sha256": sha256(path), "size_bytes": path.stat().st_size}
    if capture.array is not None:
        path = capture.path.with_suffix(".npy")
        temporary = path.with_suffix(".npy.tmp")
        with temporary.open("wb") as stream:
            np.save(stream, capture.array, allow_pickle=False)
        temporary.replace(path)
        record["npy"] = {"path": str(path), "sha256": sha256(path), "size_bytes": path.stat().st_size}
    if capture.error is not None:
        record["error"] = f"{type(capture.error).__name__}: {capture.error}"
    atomic_json(capture.path.with_suffix(".capture.json"), record)
    return record


def read_exr(module, path):
    before = path.stat()
    with module.File(str(path)) as source:
        channels = source.channels()
        name = "RGBA" if "RGBA" in channels else "RGB"
        pixels = np.array(channels[name].pixels, copy=True)
    digest = sha256(path)
    after = path.stat()
    if (before.st_size, before.st_mtime_ns) != (after.st_size, after.st_mtime_ns):
        raise RuntimeError("EXR changed during full pixel readback")
    if pixels.ndim != 3 or pixels.shape[-1] not in (3, 4) or not np.isfinite(pixels).all():
        raise ValueError("EXR readback contains invalid RGB pixels")
    return pixels, {
        "path": str(path),
        "sha256": digest,
        "size_bytes": after.st_size,
        "mtime_ns": after.st_mtime_ns,
        "dtype": pixels.dtype.str,
        "shape": list(pixels.shape),
        "full_decode": True,
    }


def pair_readback(native, pixels):
    if pixels.shape[:2] != native.shape[:2] or pixels.shape[-1] != native.shape[-1]:
        raise ValueError("paired EXR and native callback dimensions differ")
    expected = native.astype(pixels.dtype)
    matched = bool(np.array_equal(expected, pixels))
    return {
        "file_matches_native_after_dtype_conversion": matched,
        "max_absolute_file_native_difference": float(np.max(np.abs(pixels.astype(np.float64) - native.astype(np.float64)))),
        "max_absolute_file_conversion_difference": float(np.max(np.abs(pixels.astype(np.float64) - expected.astype(np.float64)))),
        "native_dtype": native.dtype.str,
        "file_dtype": pixels.dtype.str,
        "comparison": "all pixels and channels; exact equality after conversion to writer dtype; no rescaling or subtraction",
    }


class ExrReadback:
    def __init__(self, path, reader):
        self.path = Path(path)
        self.reader = reader
        self.future = None
        self.result = None
        self.signature = None
        self.attempted = None
        self.error = None
        self.progress = time.perf_counter()

    def poll(self):
        signature = (self.path.stat().st_size, self.path.stat().st_mtime_ns) if self.path.exists() else None
        if signature != self.signature:
            self.signature = signature
            self.progress = time.perf_counter()
            self.result = None
        if self.future is not None and self.future.done():
            try:
                result = self.future.result()
                current = (self.path.stat().st_size, self.path.stat().st_mtime_ns)
                if (result[1]["size_bytes"], result[1]["mtime_ns"]) == current:
                    self.result = result
                else:
                    self.result = None
                    self.error = "EXR changed after decoding and before completion readback"
                if current != self.signature:
                    self.signature = current
                    self.progress = time.perf_counter()
                signature = current
            except Exception as exc:
                self.error = f"{type(exc).__name__}: {exc}"
            self.future = None
        if self.future is None and self.result is None and signature and signature[0] and signature != self.attempted:
            self.attempted = signature
            self.future = asyncio.create_task(asyncio.to_thread(read_exr, self.reader, self.path))
        return self.result

    def close(self):
        if self.future is not None:
            self.future.add_done_callback(lambda completed: completed.exception() if not completed.cancelled() else None)


async def wait_exr(path, reader, app, observe):
    readback = ExrReadback(path, reader)
    try:
        while readback.poll() is None:
            await app.next_update_async()
            observe("writer wait", True)
            if time.perf_counter() - readback.progress > knob("OBS_CAPTURE_WRITE_STALL_S", 30.0):
                raise RuntimeError(f"EXR writer stalled: file={readback.signature} readback_error={readback.error}")
        observe("writer completed", True)
        return readback.result
    finally:
        readback.close()


async def capture_hdr(view, path, app, observe, reader, base, formats):
    capture = dual_capture_type(base, formats)(path)
    view.schedule_capture(capture)
    future = asyncio.ensure_future(capture.wait_for_result())
    reader_state = ExrReadback(path, reader)
    progress = time.perf_counter()
    callback_count = 0
    try:
        while reader_state.result is None or capture.array is None or not future.done():
            await app.next_update_async()
            observe("capture wait", True)
            if capture.error is not None:
                raise capture.error
            if capture.callback_count != callback_count:
                callback_count = capture.callback_count
                progress = time.perf_counter()
            if future.done() and "HdrColor" not in future.result():
                raise RuntimeError("native capture delegate did not submit HdrColor")
            reader_state.poll()
            if time.perf_counter() - max(progress, reader_state.progress) > knob("OBS_CAPTURE_WRITE_STALL_S", 30.0):
                raise RuntimeError(
                    f"native HDR callback or writer stalled: callback_count={capture.callback_count} file={reader_state.signature} readback_error={reader_state.error}"
                )
        observe("capture completed", True)
        if not capture.submitted:
            raise RuntimeError("native HDR file submission did not complete")
        frame = capture.metadata.get("frame_info", {})
        if frame.get("frame_number") is None or list(frame.get("resolution", ())) != [capture.array.shape[1], capture.array.shape[0]]:
            raise RuntimeError("native HDR callback dimensions or frame identity disagree with the submitted viewport frame")
        pixels, file_record = reader_state.result
        capture.metadata["file"] = file_record
        capture.metadata["pair"] = pair_readback(capture.array, pixels)
        record = persist_buffer(capture)
        if not record["pair"]["file_matches_native_after_dtype_conversion"]:
            raise RuntimeError("paired EXR pixels differ from the native callback beyond writer dtype conversion")
        observe("writer completed", True)
        return record
    except BaseException as exc:
        capture.error = exc
        capture.abandoned = True
        try:
            persist_buffer(capture)
        except Exception as persistence:
            exc.add_note(f"HDR failure evidence could not be persisted: {persistence}")
        raise
    finally:
        if not future.done():
            future.cancel()
        reader_state.close()
