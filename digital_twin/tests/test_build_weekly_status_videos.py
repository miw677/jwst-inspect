"""The weekly video builder writes one mp4, poster and sidecar per video from named source images, with the frame count its slides, holds and fades imply."""

import importlib.util
import json
import shutil
import subprocess
import sys
from pathlib import Path

import pytest
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
# the builder imports its sibling tool by name, as it does when run from tools/
sys.path.insert(0, str(ROOT / "tools"))
SPEC = importlib.util.spec_from_file_location("build_weekly_status_videos", ROOT / "tools/build_weekly_status_videos.py")
videos = importlib.util.module_from_spec(SPEC)
sys.modules["build_weekly_status_videos"] = videos
SPEC.loader.exec_module(videos)

pytestmark = pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="ffmpeg not on PATH")


def spec_with_two_slides(tmp_path: Path) -> Path:
    """A spec of one video with two slides, the second with two panels."""
    for name, colour in (("a.png", (200, 40, 40)), ("b.png", (40, 200, 40))):
        Image.new("RGB", (64, 36), colour).save(tmp_path / name)
    spec = {"report": "2099-01-01_group1_weekly_status", "videos": [{"id": "demo", "title": "demo", "cards": ["G1-16"], "fps": 4, "hold_s": 1.0, "fade_s": 0.5, "slides": [
        {"caption": "one", "panels": [{"path": str(tmp_path / "a.png"), "label": "a"}]},
        {"caption": "two", "panels": [{"path": str(tmp_path / "a.png")}, {"path": str(tmp_path / "b.png"), "crop": [0.0, 0.0, 0.5, 1.0]}]}]}]}
    path = tmp_path / "videos_spec.json"
    path.write_text(json.dumps(spec), encoding="utf-8")
    return path


def test_a_video_is_written_with_poster_sidecar_and_the_implied_frame_count(tmp_path, monkeypatch):
    """Two slides of 4 frames with a 2-frame fade give 10 frames; the sidecar names both sources with digests."""
    monkeypatch.setenv("DT_VIDEO_DEVICE", "cpu")
    monkeypatch.setenv("DT_VIDEO_CODEC", "libx264")
    monkeypatch.setenv("DT_VIDEO_WIDTH", "320")
    monkeypatch.setenv("DT_VIDEO_HEIGHT", "180")
    monkeypatch.setattr(sys, "argv", ["build", str(spec_with_two_slides(tmp_path)), "--out-dir", str(tmp_path / "out")])
    assert videos.main() == 0
    sidecar = json.loads((tmp_path / "out/demo/demo.sidecar.json").read_text())
    assert sidecar["frames"] == 10 and sidecar["blend_device"] == "cpu"
    assert {Path(s["path"]).name for s in sidecar["sources"]} == {"a.png", "b.png"}
    assert (tmp_path / "out/demo/demo_poster.png").is_file()
    probe = subprocess.run(["ffprobe", "-v", "error", "-count_frames", "-show_entries", "stream=nb_read_frames", "-of", "csv=p=0", str(tmp_path / "out/demo/demo.mp4")], capture_output=True, text=True, check=True)
    assert int(probe.stdout.strip()) == 10
    assert json.loads((tmp_path / "out/videos_manifest.json").read_text())["videos"][0]["sha256"] == sidecar["mp4"]["sha256"]


def test_a_missing_source_stops_the_build(tmp_path, monkeypatch):
    """A slide naming an image that is not on disk refuses rather than writing a partial video."""
    monkeypatch.setenv("DT_VIDEO_DEVICE", "cpu")
    monkeypatch.setenv("DT_VIDEO_CODEC", "libx264")
    spec = spec_with_two_slides(tmp_path)
    (tmp_path / "b.png").unlink()
    monkeypatch.setattr(sys, "argv", ["build", str(spec), "--out-dir", str(tmp_path / "out")])
    with pytest.raises(FileNotFoundError):
        videos.main()
    assert not (tmp_path / "out/demo/demo.mp4").exists()
