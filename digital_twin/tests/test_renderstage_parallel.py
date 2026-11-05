"""Independent capture requests use bounded workers without sharing outputs."""

from __future__ import annotations

import threading
import time
from pathlib import Path

import pytest

from dtlib import renderstage


def requests(tmp_path: Path, count: int) -> dict[str, dict]:
    """Build distinct minimal request records for a mocked capture."""
    return {
        f"task_{index}": {
            "name": f"task_{index}",
            "out_dir": tmp_path / f"out_{index}",
            "log_path": tmp_path / f"log_{index}.txt",
        }
        for index in range(count)
    }


def test_capture_many_uses_bounded_concurrency_and_preserves_order(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    lock = threading.Lock()
    active = 0
    peak = 0

    def fake_capture(**kwargs) -> renderstage.CaptureResult:
        nonlocal active, peak
        with lock:
            active += 1
            peak = max(peak, active)
        time.sleep(0.02)
        with lock:
            active -= 1
        return renderstage.CaptureResult("MEASURED", kwargs["out_dir"], kwargs["out_dir"] / "capture_report.json")

    monkeypatch.setattr(renderstage, "capture", fake_capture)
    work = requests(tmp_path, 6)
    results = renderstage.capture_many(work, workers=3)
    assert list(results) == list(work)
    assert peak == 3
    assert all(result.ok for result in results.values())


def test_capture_many_reports_each_result_as_it_finishes(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    release = {name: threading.Event() for name in ("task_0", "task_1")}
    seen: list[tuple[str, bool]] = []

    def fake_capture(**kwargs) -> renderstage.CaptureResult:
        release[kwargs["name"]].wait(timeout=5)
        return renderstage.CaptureResult("MEASURED", kwargs["out_dir"], kwargs["out_dir"] / "capture_report.json")

    def on_result(name: str, result: renderstage.CaptureResult) -> None:
        seen.append((name, result.ok))
        if name == "task_1":
            release["task_0"].set()

    monkeypatch.setattr(renderstage, "capture", fake_capture)
    release["task_1"].set()
    results = renderstage.capture_many(requests(tmp_path, 2), workers=2, on_result=on_result)
    assert seen == [("task_1", True), ("task_0", True)]
    assert list(results) == ["task_0", "task_1"]


def test_capture_many_rejects_shared_output_paths(tmp_path: Path) -> None:
    work = requests(tmp_path, 2)
    work["task_1"]["out_dir"] = work["task_0"]["out_dir"]
    with pytest.raises(ValueError, match="distinct output"):
        renderstage.capture_many(work, workers=2)


def test_capture_many_rejects_nonpositive_workers(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="positive"):
        renderstage.capture_many(requests(tmp_path, 1), workers=0)
