"""Tests for the host-side LOD comparison: distances, spread, detection, resolution rung, the curve and the DP-G1-A decision."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from dtlib import imagecompare

RNG = np.random.default_rng(50)


def frame(value: float, shape: tuple[int, int] = (32, 32)) -> np.ndarray:
    rgb = np.zeros((*shape, 4), dtype=np.uint8)
    rgb[..., :3] = int(round(value * 255))
    rgb[..., 3] = 255
    return rgb


def textured(shape: tuple[int, int] = (48, 48)) -> np.ndarray:
    yy, xx = np.mgrid[0 : shape[0], 0 : shape[1]]
    luma = (np.sin(xx / 3.0) * np.cos(yy / 5.0) * 0.4 + 0.5) * 255
    rgb = np.zeros((*shape, 4), dtype=np.uint8)
    rgb[..., :3] = luma[..., None].astype(np.uint8)
    rgb[..., 3] = 255
    return rgb


class TestDistances:
    def test_identical_frames(self) -> None:
        a = textured()
        assert imagecompare.mad(a, a) == 0.0
        assert imagecompare.ssim(a, a) == pytest.approx(1.0)
        assert imagecompare.psnr(a, a) == 99.0
        assert imagecompare.psnr(a, a, cap_db=60.0) == 60.0

    def test_shift_raises_mad_and_lowers_ssim(self) -> None:
        a = textured()
        shifted = np.roll(a, 4, axis=1)
        assert imagecompare.mad(a, shifted) > 0.05
        assert imagecompare.ssim(a, shifted) < 0.9
        assert imagecompare.psnr(a, shifted) < 30.0

    def test_uniform_offset_gives_exact_mad(self) -> None:
        assert imagecompare.mad(frame(0.2), frame(0.4)) == pytest.approx(51 / 255, abs=1e-9)
        assert imagecompare.mad(frame(0.2), frame(0.2)) == 0.0

    def test_mask_restricts_the_comparison(self) -> None:
        a = frame(0.2)
        b = frame(0.2)
        b[:16] = 255
        mask = np.zeros((32, 32), dtype=bool)
        mask[16:] = True
        assert imagecompare.mad(a, b, mask=mask) == 0.0
        assert imagecompare.mad(a, b) > 0.0
        with pytest.raises(ValueError, match="selects no pixels"):
            imagecompare.mad(a, b, mask=np.zeros((32, 32), dtype=bool))

    def test_shape_mismatch_fails(self) -> None:
        with pytest.raises(ValueError, match="differ in shape"):
            imagecompare.mad(frame(0.2), frame(0.2, (16, 16)))


class TestSpreadAndFloor:
    def test_gaussian_noise_spread_matches_the_expected_mad(self) -> None:
        sigma = 0.05
        base = np.full((128, 128), 0.5)
        frames = [np.clip(base + RNG.normal(0.0, sigma, base.shape), 0, 1) for _ in range(6)]
        spread = imagecompare.pairwise_spread(frames)
        assert spread["n_pairs"] == 15
        assert spread["identical"] is False
        assert spread["mean"] == pytest.approx(2 * sigma / np.sqrt(np.pi), rel=0.05)

    def test_identical_repeats_are_flagged_and_the_floor_falls_back(self) -> None:
        a = textured()
        spread = imagecompare.pairwise_spread([a, a.copy(), a.copy()])
        assert spread["identical"] is True and spread["mean"] == 0.0
        assert imagecompare.noise_floor(spread, 0.01) == (0.01, "convergence_residual")
        assert imagecompare.noise_floor(spread, None) == (None, "unavailable")
        noisy = imagecompare.pairwise_spread([frame(0.2), frame(0.3)])
        assert imagecompare.noise_floor(noisy, 0.5) == (pytest.approx(noisy["mean"]), "repeat_spread")

    def test_single_frame_has_no_spread(self) -> None:
        assert imagecompare.pairwise_spread([frame(0.2)]) == {"mean": None, "max": None, "n_pairs": 0, "identical": None}

    def test_convergence_residual_and_arm_delta(self) -> None:
        a = textured()
        b = np.roll(a, 2, axis=0)
        assert imagecompare.convergence_residual([a], [a]) == 0.0
        delta = imagecompare.arm_delta([a, a], [b, b])
        assert delta["image_delta"] > 0 and delta["image_delta"] == delta["image_delta_frame"]
        assert 0 < delta["ssim"] < 1 and delta["psnr"] < 99


class TestDetection:
    def test_detect_ratio(self) -> None:
        assert imagecompare.detect(0.03, 0.01, 3.0) == (pytest.approx(3.0), True, False)
        assert imagecompare.detect(0.02, 0.01, 3.0) == (pytest.approx(2.0), False, False)
        assert imagecompare.detect(0.02, 0.0, 3.0) == (None, True, True)
        assert imagecompare.detect(0.0, None, 3.0) == (None, False, True)

    def test_resolution_rung(self) -> None:
        floors = {64: 0.02, 256: 0.006, 1024: 0.003}
        assert imagecompare.resolution_rung(floors, 0.02, 3.0) == 256
        assert imagecompare.resolution_rung(floors, 0.005, 3.0) is None
        assert imagecompare.resolution_rung({64: None, 256: 0.0}, 0.02, 3.0) is None


def write_sweep(tmp_path: Path, *, identical_repeats: bool = False, candidate_shift: int = 3) -> tuple[dict, Path, dict]:
    """Write a synthetic lod_sweep_v1 report with frames on disk: a reference and two candidates over two rungs."""
    sweep_dir = tmp_path / "sweep"
    sweep_dir.mkdir()
    base = textured((40, 40)).astype(np.float64)
    depth = np.full((40, 40), 10.0, dtype=np.float32)
    depth[:8] = np.inf
    frames = []
    levels = {"ref": 0, "fine": 1, "coarse": candidate_shift}
    for arm, shift in levels.items():
        for spp in (64, 256):
            noise_scale = 12.0 if spp == 64 else 3.0
            for repeat in range(3):
                noise = 0.0 if identical_repeats else RNG.normal(0.0, noise_scale, (40, 40, 1))
                rgb = np.clip(np.roll(base, shift, axis=1) + noise, 0, 255).astype(np.uint8)
                rgb[..., 3] = 255
                stem = f"{arm}__cam0__spp{spp:05d}__r{repeat:02d}"
                np.save(sweep_dir / f"{stem}__rgb.npy", rgb)
                entry = {"arm": arm, "camera": "cam0", "spp": spp, "repeat": repeat, "rgb": f"{stem}__rgb.npy", "depth": None, "render_s": 0.1 * spp / 64, "iterations": 1, "device_memory": {"device_used_mib": 1000.0 + spp}}
                if repeat == 0:
                    np.save(sweep_dir / f"{stem}__distance_to_camera.npy", depth)
                    entry["depth"] = f"{stem}__distance_to_camera.npy"
                    entry["rgb_stats"] = {"background_cut_m": 30.0}
                frames.append(entry)
    report = {
        "schema": "lod_sweep_v1",
        "reference": "ref",
        "arms": [{"name": n, "stage": f"/x/{n}.usda"} for n in levels],
        "cameras": [{"name": "cam0", "position": [0, 0, 10], "look_at": [0, 0, 0]}],
        "repeats": 3,
        "spp_ladder": [64, 256],
        "frames": frames,
    }
    (tmp_path / "lod_sweep.json").write_text(json.dumps(report), encoding="utf-8")
    candidates = {"ref": {"faces_after": 1000, "points_after": 600, "bytes": 5000, "target_ratio": None}, "fine": {"faces_after": 500, "points_after": 300, "bytes": 2500, "target_ratio": 0.5}, "coarse": {"faces_after": 100, "points_after": 60, "bytes": 500, "target_ratio": 0.1}}
    return report, sweep_dir, candidates


class TestCurveAndDecision:
    def test_curve_columns_and_reference_rows(self, tmp_path: Path) -> None:
        report, sweep_dir, candidates = write_sweep(tmp_path)
        curve = imagecompare.build_lod_curve(report, sweep_dir, candidates, threshold=0.02, detect_ratio=3.0)
        expected = ["level", "target_ratio", "spp", "cameras", "repeats", "image_delta", "image_delta_frame", "ssim", "psnr", "repeat_spread", "repeats_identical", "convergence_residual", "noise_floor", "noise_floor_estimator", "detect_ratio", "detected", "resolvable", "s_per_frame", "s_per_frame_median", "peak_mib", "memory_measured", "faces_after", "points_after", "bytes", "face_ratio", "point_ratio"]
        assert list(curve.columns) == expected
        assert len(curve) == 6
        ref = curve[curve["level"] == "ref"]
        assert (ref["image_delta"] == 0.0).all() and (ref["detected"] == False).all()  # noqa: E712
        assert (ref["noise_floor"] > 0).all() and (ref["noise_floor_estimator"] == "repeat_spread").all()
        assert (curve["memory_measured"]).all() and curve["peak_mib"].max() == 1256.0
        coarse = curve[(curve["level"] == "coarse") & (curve["spp"] == 256)].iloc[0]
        assert coarse["face_ratio"] == pytest.approx(0.1) and coarse["image_delta"] > curve[(curve["level"] == "fine") & (curve["spp"] == 256)].iloc[0]["image_delta"]

    def test_identical_repeats_use_the_convergence_residual(self, tmp_path: Path) -> None:
        report, sweep_dir, candidates = write_sweep(tmp_path, identical_repeats=True)
        curve = imagecompare.build_lod_curve(report, sweep_dir, candidates, threshold=0.02, detect_ratio=3.0)
        low = curve[(curve["level"] == "ref") & (curve["spp"] == 64)].iloc[0]
        assert bool(low["repeats_identical"]) is True
        assert low["noise_floor_estimator"] == "convergence_residual"
        top = curve[(curve["level"] == "ref") & (curve["spp"] == 256)].iloc[0]
        assert top["noise_floor"] is None or pd.isna(top["noise_floor"])

    def test_decision_picks_the_coarsest_admissible(self) -> None:
        curve = pd.DataFrame(
            [
                {"level": "ref", "spp": 64, "image_delta": 0.0, "detected": False, "detect_ratio": 0.0, "noise_floor": 0.02, "faces_after": 1000},
                {"level": "ref", "spp": 256, "image_delta": 0.0, "detected": False, "detect_ratio": 0.0, "noise_floor": 0.004, "faces_after": 1000},
                {"level": "fine", "spp": 256, "image_delta": 0.005, "detected": False, "detect_ratio": 1.25, "noise_floor": 0.004, "faces_after": 500},
                {"level": "mid", "spp": 256, "image_delta": 0.010, "detected": False, "detect_ratio": 2.5, "noise_floor": 0.004, "faces_after": 200},
                {"level": "coarse", "spp": 256, "image_delta": 0.030, "detected": True, "detect_ratio": 7.5, "noise_floor": 0.004, "faces_after": 100},
            ]
        )
        curve.attrs["reference"] = "ref"
        decision = imagecompare.decide_working_lod(curve, threshold=0.02, detect_ratio=3.0)
        assert decision["state"] == "decided" and decision["working_lod"] == "mid" and decision["rung_spp"] == 256
        assert [a["level"] for a in decision["admissible"]] == ["fine", "mid"]
        assert "coarsest" in decision["reason"]

    def test_decision_falls_back_to_the_reference(self) -> None:
        curve = pd.DataFrame(
            [
                {"level": "ref", "spp": 256, "image_delta": 0.0, "detected": False, "detect_ratio": 0.0, "noise_floor": 0.004, "faces_after": 1000},
                {"level": "coarse", "spp": 256, "image_delta": 0.030, "detected": True, "detect_ratio": 7.5, "noise_floor": 0.004, "faces_after": 100},
            ]
        )
        curve.attrs["reference"] = "ref"
        decision = imagecompare.decide_working_lod(curve, threshold=0.02, detect_ratio=3.0)
        assert decision["working_lod"] == "reference" and decision["resolvable"] is True and decision["admissible"] == []
        unresolvable = imagecompare.decide_working_lod(curve, threshold=0.001, detect_ratio=3.0)
        assert unresolvable["working_lod"] == "reference" and unresolvable["resolvable"] is False and unresolvable["state"] == "decided"
        empty = imagecompare.decide_working_lod(pd.DataFrame(), threshold=0.02, detect_ratio=3.0)
        assert empty["working_lod"] == "reference" and empty["state"] == "decided"

    def test_end_to_end_decision_on_the_synthetic_sweep(self, tmp_path: Path) -> None:
        report, sweep_dir, candidates = write_sweep(tmp_path, candidate_shift=6)
        curve = imagecompare.build_lod_curve(report, sweep_dir, candidates, threshold=0.05, detect_ratio=3.0)
        decision = imagecompare.decide_working_lod(curve, threshold=0.05, detect_ratio=3.0)
        assert decision["state"] == "decided"
        assert decision["working_lod"] in ("fine", "coarse", "reference")
        assert decision["rung_spp"] in (64, 256, None)
