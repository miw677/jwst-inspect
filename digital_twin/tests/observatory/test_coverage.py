"""Per-frame component coverage from retained semantic segmentation, and the survey span a full-sweep record sizes itself from."""

import ast
import csv
import json
import math
import shutil
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

STUDY = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(STUDY / "src"))

from observatory.common import sha256  # noqa: E402
from observatory.coverage import component_label, frame_coverage, semantic_counts, sequence_coverage, verify_sequence_coverage  # noqa: E402


def extracted(name, filename, namespace):
    tree = ast.parse((STUDY / "src/observatory" / filename).read_text())
    node = next(row for row in tree.body if isinstance(row, ast.FunctionDef) and row.name == name)
    exec(compile(ast.Module(body=[node], type_ignores=[]), filename, "exec"), namespace)
    return namespace[name]


# the renderer joins a prim's class labels with commas, in its own order
LABELS = {"0": {"class": "BACKGROUND"}, "1": {"class": "UNLABELLED"}, "2": {"class": "jwst"}, "3": {"class": "jwst,primary_mirror_segment"}, "4": {"class": "sunshield_layer,jwst"}}


def capture(directory, segmentation, *, labels=None):
    directory.mkdir(parents=True)
    np.save(directory / "semantic_segmentation_0.npy", segmentation.astype(np.uint32))
    (directory / "replicator.json").write_text(
        json.dumps(
            {
                "annotators": {
                    "semantic_segmentation": {
                        "product": {"data": {"array_file": "semantic_segmentation_0.npy", "shape": list(segmentation.shape), "dtype": "uint32"}, "idToLabels": LABELS if labels is None else labels}
                    }
                }
            }
        )
    )
    manifest = directory / "manifest.json"
    manifest.write_text(json.dumps({"files": []}))
    return manifest


class FrameCoverage(unittest.TestCase):
    def test_component_pixels_exclude_renderer_and_body_labels(self):
        with tempfile.TemporaryDirectory() as root:
            segmentation = np.zeros((10, 20), dtype=np.uint32)
            segmentation[:5, :] = 2
            segmentation[2:4, 3:13] = 3
            segmentation[7, 0:3] = 4
            segmentation[9, :] = 1
            capture(Path(root) / "frame", segmentation)
            coverage = frame_coverage(Path(root) / "frame", "JWST", ["JWST", "Sun", "Earth"], backend="numpy-test")
            self.assertEqual(coverage["frame_pixels"], 200)
            self.assertEqual(coverage["components"], {"primary_mirror_segment": 20, "sunshield_layer": 3})
            self.assertNotIn("BACKGROUND", coverage["labels"])

    def test_component_label_drops_the_body_token_in_any_order_and_case(self):
        self.assertEqual(component_label("jwst,primary_mirror_segment", ["JWST", "Sun"]), "primary_mirror_segment")
        self.assertEqual(component_label("antenna_dish,jwst", ["JWST"]), "antenna_dish")
        self.assertIsNone(component_label("jwst", ["JWST"]))
        self.assertIsNone(component_label("BACKGROUND", ["JWST"]))

    def test_shape_disagreement_is_refused(self):
        with tempfile.TemporaryDirectory() as root:
            directory = Path(root) / "frame"
            capture(directory, np.zeros((4, 4), dtype=np.uint32))
            record = json.loads((directory / "replicator.json").read_text())
            record["annotators"]["semantic_segmentation"]["product"]["data"]["shape"] = [4, 5]
            (directory / "replicator.json").write_text(json.dumps(record))
            with self.assertRaises(ValueError):
                frame_coverage(directory, "JWST", ["JWST"])


class SequenceCoverage(unittest.TestCase):
    def test_shared_component_is_counted_only_for_its_target(self):
        labels = {
            "0": {"class": "BACKGROUND"},
            "1": {"class": "jwst,support_truss"},
            "2": {"class": "support_truss,roman"},
            "3": {"class": "support_truss,JWST"},
            "4": {"class": "support_truss"},
            "5": {"class": "jwst_other,support_truss"},
        }
        with tempfile.TemporaryDirectory() as root:
            directory = Path(root) / "capture"
            segmentation = np.zeros((4, 8), dtype=np.uint32)
            segmentation.flat[:3] = 1
            segmentation.flat[3:11] = 2
            segmentation.flat[11:13] = 3
            segmentation.flat[13:17] = 4
            segmentation.flat[17:20] = 5
            manifest = capture(directory, segmentation, labels=labels)
            for target, expected, resolved in (("JWST", 5, False), ("Roman", 8, True)):
                with self.subTest(target=target):
                    coverage = frame_coverage(directory, target, ["JWST", "Roman"], backend="numpy-test")
                    self.assertEqual(coverage["components"], {"support_truss": expected})
                    self.assertEqual(coverage["frame_pixels"], 32)
                    sequence = Path(root) / target
                    sequence.mkdir()
                    record = {"id": target, "manifest": str(sequence / "manifest.json"), "frames": [{"index": 0, "et": 1000.0, "manifest": str(manifest)}]}
                    result = sequence_coverage(record, target, ["JWST", "Roman"], ["support_truss"], minimum_pixels=6, backend="numpy-test")
                    self.assertEqual(result["frames"][0]["pixels"], expected)
                    self.assertEqual(result["frames"][0]["resolved"], resolved)
                    self.assertEqual(result["summary"][0]["frames_resolved"], int(resolved))

    def test_csv_rows_summary_and_manifest_hashes(self):
        with tempfile.TemporaryDirectory() as root:
            sequence = Path(root) / "sequence"
            sequence.mkdir()
            frames = []
            for index, patch in enumerate((12, 64, 200)):
                segmentation = np.zeros((32, 32), dtype=np.uint32)
                segmentation.flat[:patch] = 3
                manifest = capture(Path(root) / f"capture{index}", segmentation)
                frames.append({"index": index, "et": 1000.0 + 30.0 * index, "manifest": str(manifest)})
            record = {"id": "a" * 32, "manifest": str(sequence / "manifest.json"), "frames": frames, "camera_path": "/World/Inspector/Sensors/NavCam"}
            result = sequence_coverage(record, "JWST", ["JWST"], ["primary_mirror_segment", "sunshield_layer"], minimum_pixels=64, backend="numpy-test")
            rows = list(csv.DictReader((sequence / "coverage_frames.csv").open()))
            self.assertEqual(len(rows), 6)
            mirror = [row for row in rows if row["component"] == "primary_mirror_segment"]
            self.assertEqual([row["resolved"] for row in mirror], ["False", "True", "True"])
            self.assertEqual([int(row["pixels"]) for row in mirror], [12, 64, 200])
            summary = {row["component"]: row for row in csv.DictReader((sequence / "coverage_summary.csv").open())}
            self.assertEqual(summary["primary_mirror_segment"]["frames_resolved"], "2")
            self.assertEqual(summary["primary_mirror_segment"]["first_resolved_et"], "1030.0")
            self.assertEqual(summary["sunshield_layer"]["frames_resolved"], "0")
            self.assertEqual(summary["sunshield_layer"]["first_resolved_et"], "")
            manifest = json.loads(Path(result["manifest"]).read_text())
            self.assertEqual(manifest["resolved_components"], 1)
            self.assertEqual(manifest["minimum_pixels"], 64)
            for name, entry in manifest["files"].items():
                self.assertEqual(entry["sha256"], sha256(sequence / name))

    def test_zero_floor_is_refused(self):
        with tempfile.TemporaryDirectory() as root:
            record = {"id": "b" * 32, "manifest": str(Path(root) / "manifest.json"), "frames": [], "camera_path": None}
            with self.assertRaises(ValueError):
                sequence_coverage(record, "JWST", ["JWST"], ["primary_mirror_segment"], minimum_pixels=0)


class CoverageVerification(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name) / "attempt"
        self.directory = self.root / "sequence"
        self.directory.mkdir(parents=True)
        camera = "/World/Inspector/Sensors/NavCam"
        frames = []
        for index, pixels in enumerate((2, 4)):
            directory = self.root / f"capture{index}"
            segmentation = np.zeros((2, 4), dtype=np.uint32)
            segmentation.flat[:pixels] = 3
            manifest = capture(directory, segmentation)
            metadata = self.root / f"metadata{index}"
            metadata.mkdir()
            state = metadata / "state.json"
            state.write_text(json.dumps({"body_names": ["JWST", "Roman"], "snapshot": {"et": 1000.0 + index}, "camera": {"path": camera}}))
            files = [directory / "semantic_segmentation_0.npy", directory / "replicator.json", state]
            manifest.write_text(json.dumps({"files": [{"path": str(path), "sha256": sha256(path), "bytes": path.stat().st_size} for path in files]}))
            frames.append({"index": index, "et": 1000.0 + index, "manifest": str(manifest), "manifest_sha256": sha256(manifest)})
        self.record = {"id": "a" * 32, "manifest": str(self.directory / "manifest.json"), "frames": frames,
                       "camera_path": camera, "coverage": {"target": "JWST"}}
        sequence_coverage(self.record, "JWST", ["JWST", "Roman"], ["primary_mirror_segment"], minimum_pixels=3, backend="numpy-test")
        (self.directory / "manifest.json").write_text(json.dumps(self.record))

    def replace_rows(self, name, rows):
        path = self.directory / name
        with path.open("w", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
        manifest = self.directory / "coverage_manifest.json"
        value = json.loads(manifest.read_text())
        value["files"][name] = {"sha256": sha256(path), "bytes": path.stat().st_size, "rows": len(rows)}
        manifest.write_text(json.dumps(value))

    def rows(self, name="coverage_frames.csv"):
        with (self.directory / name).open() as stream:
            return list(csv.DictReader(stream))

    def verify(self):
        return verify_sequence_coverage(self.directory, self.root, backend="numpy-test")

    def test_staged_paths_and_manifest_selected_state_are_verified_read_only(self):
        staged = Path(self.temporary.name) / "staged"
        shutil.copytree(self.root, staged)
        before = {str(path.relative_to(staged)): sha256(path) for path in staged.rglob("*") if path.is_file()}
        shutil.rmtree(self.root)
        result = verify_sequence_coverage(staged / "sequence", staged, self.root, backend="numpy-test")
        self.assertEqual((result["status"], result["frames"], result["rows"], result["pixels_examined"]), ("passed", 2, 2, 16))
        self.assertEqual(result["resolved_components"], 1)
        self.assertEqual(before, {str(path.relative_to(staged)): sha256(path) for path in staged.rglob("*") if path.is_file()})

    def test_self_consistent_csv_counts_do_not_override_rendered_pixels(self):
        rows = self.rows()
        rows[0].update(pixels="7", frame_fraction=str(7 / 8), resolved="True")
        self.replace_rows("coverage_frames.csv", rows)
        summary = self.rows("coverage_summary.csv")
        summary[0].update(frames_resolved="2", resolved_fraction="1.0", max_pixels="7", first_resolved_et="1000.0")
        self.replace_rows("coverage_summary.csv", summary)
        with self.assertRaisesRegex(ValueError, "pixels disagree"):
            self.verify()

    def test_wrong_row_identity_and_incomplete_grid_are_rejected(self):
        original = self.rows()
        for key, value in (("target", "Roman"), ("et", "999.0"), ("camera_path", "/Other"), ("capture", str(self.root / "capture1"))):
            rows = [dict(row) for row in original]
            rows[0][key] = value
            self.replace_rows("coverage_frames.csv", rows)
            with self.subTest(key=key), self.assertRaisesRegex(ValueError, "row target, epoch, camera or capture"):
                self.verify()
        for rows in ([original[0]], [original[0], original[0]]):
            self.replace_rows("coverage_frames.csv", rows)
            with self.assertRaisesRegex(ValueError, "omits or duplicates"):
                self.verify()

    def test_changed_evidence_during_verification_is_rejected(self):
        def alter(*args, **kwargs):
            result = frame_coverage(*args, **kwargs)
            path = Path(args[0]) / "manifest.json"
            path.write_text(path.read_text() + "\n")
            return result

        with patch("observatory.coverage.frame_coverage", side_effect=alter), self.assertRaisesRegex(ValueError, "evidence changed"):
            self.verify()


class SemanticCounts(unittest.TestCase):
    def test_default_does_not_fall_back_outside_allocation(self):
        with patch.dict("os.environ", {}, clear=True), self.assertRaisesRegex(RuntimeError, "Slurm allocation"):
            semantic_counts(np.array([0, 1], dtype=np.uint32))

    def test_noninteger_labels_are_refused(self):
        with self.assertRaisesRegex(ValueError, "must be integers"):
            semantic_counts(np.array([1.5]), backend="numpy-test")

    def test_unknown_backend_is_refused(self):
        with self.assertRaisesRegex(ValueError, "unknown coverage backend"):
            semantic_counts(np.array([0], dtype=np.uint32), backend="cpu")

    def test_unsigned_high_identifiers_are_preserved_by_oracle(self):
        ids, counts = semantic_counts(np.array([0, 2**32 - 1, 2**32 - 1], dtype=np.uint32), backend="numpy-test")
        self.assertEqual(ids.tolist(), [0, 2**32 - 1])
        self.assertEqual(counts.tolist(), [1, 2])


class SurveySpan(unittest.TestCase):
    def setUp(self):
        self.survey_span_s = extracted("survey_span_s", "recording_sequence.py", {"np": np, "math": math, "SETTLE_ALLOWANCE": 2.0})
        self.parameters = {
            "survey_angle_rad": 2 * math.pi,
            "survey_speed_m_s": 0.02,
            "survey_surface_clearance_m": 25.0,
            "initial_surface_clearance_m": 60.0,
            "approach_speed_m_s": 0.03,
            "position_gain_s2": 1e-4,
            "velocity_gain_s": 0.02,
            "arrival_position_tolerance_m": 0.5,
        }
        # critically damped station controller: one closed-loop root at -0.01 per second, two allowances of ln(35 / 0.5) time constants
        self.settle_s = 2.0 * math.log(35.0 / 0.5) / 0.01

    def packet(self, phase, swept=0.0, current=1, passes=2):
        return {
            "phase": phase,
            "evidence": {"survey_ring_radius_m": 36.0, "survey_passes": passes, "survey_pass": current, "actual_survey_angle_rad": swept},
        }

    def test_approach_counts_both_passes_and_the_retreat(self):
        pass_s = 2 * math.pi * 36.0 / 0.02
        approach_s = 35.0 / 0.03
        self.assertAlmostEqual(self.survey_span_s(self.packet("approach"), self.parameters), 2 * pass_s + 2 * approach_s + 2 * self.settle_s)

    def test_a_started_second_pass_only_counts_its_remainder_and_the_retreat(self):
        remainder = (2 * math.pi - math.pi) * 36.0 / 0.02
        self.assertAlmostEqual(self.survey_span_s(self.packet("survey", swept=math.pi, current=2), self.parameters), remainder + 35.0 / 0.03 + self.settle_s)

    def test_retreat_leaves_the_retreat_and_its_settling(self):
        self.assertAlmostEqual(self.survey_span_s(self.packet("retreat"), self.parameters), 35.0 / 0.03 + self.settle_s)

    def test_settling_outlasts_the_retained_roman_retreat(self):
        # the retained Roman tail 256e46e4 sized itself to 387 frames at 30 s and ended in retreat at 54.8 m clearance with 0.029 m/s still to shed; the bound must exceed that
        self.assertGreater(self.survey_span_s(self.packet("retreat"), self.parameters), 35.0 / 0.03 + 400.0)


if __name__ == "__main__":
    unittest.main()
