"""The consumer regression check decides every verdict and exit code end to end on synthetic render sets with known answers."""

from __future__ import annotations

import json
import shutil
from pathlib import Path

import numpy as np
import pytest
import yaml

from programs import regression_check

SHAPE = (32, 48)
VIEWS = ("view_a", "view_b")
BUS = (slice(8, 16), slice(8, 16))
BUFFERS = ("rgb", "distance_to_camera", "normals", "semantic_segmentation", "instance_segmentation")


def write_set(root: Path, *, brighten: bool = False, relabel: bool = False) -> Path:
    """A render directory in the capture_suite layout: a mirror field with a small bus block, every declared buffer on disk."""
    root.mkdir(parents=True)
    for name in VIEWS:
        rgb = np.full((*SHAPE, 4), 90, dtype=np.uint8)
        rgb[..., 3] = 255
        rgb[BUS[0], BUS[1], :3] = 150
        if brighten:
            rgb[BUS[0], BUS[1], :3] = 200
        ids = np.ones(SHAPE, dtype=np.uint32)
        ids[BUS] = 2
        arrays = {"rgb": rgb, "distance_to_camera": np.full(SHAPE, 10.0, dtype=np.float32), "normals": np.zeros((*SHAPE, 4), dtype=np.float32),
                  "semantic_segmentation": ids, "instance_segmentation": ids.copy()}
        for annotator, array in arrays.items():
            np.save(root / f"{name}__{annotator}.npy", array)
        labels = {"annotators": {"semantic_segmentation": {"idToLabels": {"1": {"class": "mirror"}, "2": {"class": "mirror" if relabel else "bus"}}},
                                 "instance_segmentation": {"idToLabels": {"1": "/World/mirror", "2": "/World/bus"}}}}
        (root / f"{name}.labels.json").write_text(json.dumps(labels))
        (root / f"{name}.sidecar.json").write_text(json.dumps({"view": name, "buffers": {a: {"path": f"{name}__{a}.npy"} for a in BUFFERS}, "labels_json": f"{name}.labels.json"}))
    return root


@pytest.fixture
def suite(tmp_path: Path) -> dict[str, Path]:
    golden = write_set(tmp_path / "golden")
    floor = tmp_path / "repeat"
    shutil.copytree(golden, floor)
    thresholds = tmp_path / "thresholds.json"
    thresholds.write_text(json.dumps({"ssim_floor": 0.999, "mapd_ceiling": 0.002, "tile_mad_ceiling": 0.01, "embedding_rmse_ceiling": 0.01, "tile_px": 8, "attempt": "synthetic"}))
    expected = tmp_path / "expected.yaml"
    expected.write_text(yaml.safe_dump({"changes": [{"arm": "bus_paint", "reason": "an intentional bus colour change", "region": {"classes": ["bus"]}}]}))
    return {"golden": golden, "floor": floor, "thresholds": thresholds, "expected": expected, "tmp": tmp_path}


def run(suite: dict[str, Path], candidate: Path, name: str, *extra: str) -> tuple[int, dict]:
    out = suite["tmp"] / f"out_{name}"
    code = regression_check.main(["--golden", str(suite["golden"]), "--floor", str(suite["floor"]), "--candidate", str(candidate), "--thresholds", str(suite["thresholds"]),
                                  "--expected", str(suite["expected"]), "--out", str(out), *extra])
    return code, json.loads((out / "check_report.json").read_text())


def fake_embeddings(offset: float, seen: list[dict] | None = None):
    def embed(paths, out_dir, knobs):
        if seen is not None:
            seen.append({"paths": dict(paths), "out_dir": out_dir, "knobs": knobs})
        return {key: np.full(2048, offset if key.startswith("candidate::") else 0.0, dtype=np.float32) for key in paths}
    return embed


def test_an_unchanged_candidate_without_the_embedding_is_not_a_pass_and_exits_two(suite) -> None:
    code, report = run(suite, suite["golden"], "noembed", "--no-embed")
    assert code == 2
    assert report["views_passed"] and not report["passed"] and not report["embedding_checked"]
    assert report["provenance"]["embedding"] is None and report["provenance"]["code_commit"]


def test_an_unchanged_candidate_passes_and_embeds_its_untied_frame_in_fp32(suite, monkeypatch) -> None:
    seen: list[dict] = []
    monkeypatch.setattr(regression_check, "_embeddings", fake_embeddings(0.0, seen))
    code, report = run(suite, suite["golden"], "pass")
    assert code == 0 and report["passed"] and report["verdicts"] == {"pass": len(VIEWS)}
    paths = seen[0]["paths"]
    for name in VIEWS:
        untied = paths[f"candidate::{name}"]
        assert untied.parent == seen[0]["out_dir"] / "untied" and untied.is_file()
        assert np.array_equal(np.load(untied), np.load(suite["golden"] / f"{name}__rgb.npy"))
        assert paths[f"golden::{name}"] == suite["golden"] / f"{name}__rgb.npy"
    assert seen[0]["knobs"]["precision"] == "fp32"
    assert report["provenance"]["embedding"]["untied_candidate"] is True and report["provenance"]["embedding"]["precision"] == "fp32"


def test_an_embedding_over_its_ceiling_fails_an_otherwise_unchanged_view(suite, monkeypatch) -> None:
    monkeypatch.setattr(regression_check, "_embeddings", fake_embeddings(1.0))
    code, report = run(suite, suite["golden"], "embed_breach")
    assert code == 1 and report["verdicts"] == {"regression": len(VIEWS)}
    table = (suite["tmp"] / "out_embed_breach" / "view_verdicts.csv").read_text()
    assert "embedding_rmse" in table


def test_a_missing_buffer_fails_its_view_even_when_the_rest_pass(suite, monkeypatch) -> None:
    monkeypatch.setattr(regression_check, "_embeddings", fake_embeddings(0.0))
    candidate = suite["tmp"] / "missing"
    shutil.copytree(suite["golden"], candidate)
    (candidate / "view_b__normals.npy").unlink()
    code, report = run(suite, candidate, "missing")
    assert code == 1 and report["verdicts"] == {"pass": 1, "missing_buffer": 1}


def test_a_relabel_is_semantic_drift_annotated_or_not(suite, monkeypatch) -> None:
    monkeypatch.setattr(regression_check, "_embeddings", fake_embeddings(0.0))
    candidate = write_set(suite["tmp"] / "relabel", relabel=True)
    for annotation in ((), ("--annotation", "bus_paint")):
        code, report = run(suite, candidate, f"relabel{len(annotation)}", *annotation)
        assert code == 1 and report["verdicts"] == {"semantic_drift": len(VIEWS)}


def test_a_pixel_change_is_a_regression_unless_annotated_where_it_lands(suite, monkeypatch) -> None:
    monkeypatch.setattr(regression_check, "_embeddings", fake_embeddings(0.0))
    candidate = write_set(suite["tmp"] / "brighter", brighten=True)
    code, report = run(suite, candidate, "unannotated")
    assert code == 1 and report["verdicts"] == {"regression": len(VIEWS)}
    code, report = run(suite, candidate, "annotated", "--annotation", "bus_paint")
    assert code == 0 and report["verdicts"] == {"accepted_change": len(VIEWS)}


def test_an_unknown_annotation_is_refused(suite) -> None:
    with pytest.raises(SystemExit, match="not in"):
        run(suite, suite["golden"], "unknown", "--annotation", "no_such_arm", "--no-embed")
