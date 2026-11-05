"""Reject missing, stale or misframed mission inputs before transfer targeting."""

import csv  # noqa: F401  names reached through exec namespaces built from globals()
import json
import os
import runpy
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import spiceypy as spice

from observatory.common import sha256
from observatory.mission_coverage import audit_retained, header_segments, intersect_intervals, merge_intervals, missing_intervals, utc_epoch, vector_table


class ReconstructionConfiguration(unittest.TestCase):
    def test_reconstruction_uses_exact_runtime_configuration_including_camera_extensions(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "outputs").mkdir()
            configuration = {"year": 2026, "bodies": [], "presets": ["runtime_camera_extension"], "runtime_only": {"retained": True}}
            (root / "outputs/config.json").write_text(json.dumps(configuration))
            script = Path(__file__).resolve().parents[2] / "tools/observatory/reconstruct_maneuvers.py"
            with (
                patch.object(sys, "argv", [str(script), "--attempt", str(root)]),
                patch("observatory.ephemeris.Reference", side_effect=RuntimeError("configuration observed")) as reference,
            ):
                with self.assertRaisesRegex(RuntimeError, "configuration observed"):
                    runpy.run_path(str(script), run_name="__main__")
            reference.assert_called_once_with(root, configuration)

    def test_reconstruction_does_not_fall_back_to_study_configuration(self):
        with tempfile.TemporaryDirectory() as directory:
            script = Path(__file__).resolve().parents[2] / "tools/observatory/reconstruct_maneuvers.py"
            with patch.object(sys, "argv", [str(script), "--attempt", directory]), patch("observatory.ephemeris.Reference") as reference:
                with self.assertRaises(FileNotFoundError):
                    runpy.run_path(str(script), run_name="__main__")
            reference.assert_not_called()


class Intervals(unittest.TestCase):
    def test_disjoint_source_epochs_are_not_bridged(self):
        self.assertEqual(merge_intervals([(0, 10), (20, 40), (5, 9)]), [[0.0, 10.0], [20.0, 40.0]])
        self.assertEqual(intersect_intervals([[(0, 10), (20, 40)], [(5, 30)]]), [[5.0, 10.0], [20.0, 30.0]])
        self.assertEqual(missing_intervals([(0, 10), (20, 40)], 5, 50), [[10.0, 20.0], [40.0, 50.0]])

    def test_incompatible_years_have_no_common_window(self):
        self.assertEqual(intersect_intervals([[(0, 10)], [(20, 30)]]), [])

    def test_complete_endpoint_coverage(self):
        self.assertEqual(missing_intervals([(0, 10), (10, 20)], 0, 20), [])
        self.assertEqual(intersect_intervals([[(0, 10)], [(10, 20)]]), [[10.0, 10.0]])

    def test_invalid_intervals_fail(self):
        for values in [[(5, 4)], [(0, float("nan"))]]:
            with self.assertRaises(ValueError):
                merge_intervals(values)
        with self.assertRaises(ValueError):
            intersect_intervals([])
        with self.assertRaises(ValueError):
            missing_intervals([], 0, 0)


class RetainedSources(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(dir=os.environ.get("OBS_MISSION_COVERAGE_TEST_ROOT"))
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.query = {"body": "verification_fixture", "name": "fixture", "command": -170, "kind": "analytic source-integrity fixture"}
        self.source = self.root / "source.txt"
        self.output = self.root / "states.csv"
        self.values = np.array(
            [[2451545.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0], [2451545.5, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0], [2451546.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0]]
        )
        self.header = "Target body name: Verification (-170)\nCenter body name: Sun (10)\nOutput units    : KM-S\nOutput type     : GEOMETRIC cartesian states\nReference frame : Ecliptic of J2000.0\nJDTDB,\n$$SOE\n"
        self.rewrite()

    def rewrite(self):
        rows = ["{}, ignored date, {},".format(row[0], ",".join(map(str, row[1:]))) for row in self.values]
        self.source.write_text(self.header + "\n".join(rows) + "\n$$EOE\n")
        np.savetxt(self.output, self.values, delimiter=",", header="jd_tdb,x_km,y_km,z_km,vx_km_s,vy_km_s,vz_km_s", comments="")
        self.audit = {
            "rows": len(self.values),
            "first_jd_tdb": self.values[0, 0],
            "last_jd_tdb": self.values[-1, 0],
            "step_s": 43200.0,
            "sha256": sha256(self.output),
            "source": {"path": str(self.source), "sha256": sha256(self.source), "query": self.query},
        }
        self.write_audit()

    def write_audit(self):
        self.output.with_suffix(".audit.json").write_text(json.dumps(self.audit))

    def test_complete_raw_value_retention(self):
        result = audit_retained(self.output, self.query)
        self.assertEqual(result["rows"], len(self.values))
        self.assertEqual(result["interval"], [0.0, 86400.0])

    def test_changed_csv_and_rehashed_sidecar_still_fail(self):
        changed = self.values.copy()
        changed[1, 4] += 1
        np.savetxt(self.output, changed, delimiter=",", header="fixture", comments="")
        self.audit["sha256"] = sha256(self.output)
        self.write_audit()
        with self.assertRaisesRegex(ValueError, "reproduces every raw"):
            audit_retained(self.output, self.query)

    def test_truncated_or_modified_source_fails(self):
        self.source.write_text(self.source.read_text() + "changed")
        with self.assertRaisesRegex(ValueError, "checksum"):
            audit_retained(self.output, self.query)

    def test_missing_sample_is_not_interpolated_across(self):
        self.values = self.values[[0, 2]]
        self.rewrite()
        with self.assertRaisesRegex(ValueError, "gap or unexpected cadence"):
            audit_retained(self.output, self.query)

    def test_duplicate_state_epoch_fails(self):
        self.values[1, 0] = self.values[0, 0]
        self.rewrite()
        with self.assertRaisesRegex(ValueError, "duplicated or unordered"):
            audit_retained(self.output, self.query)

    def test_sidecar_end_does_not_extend_actual_coverage(self):
        self.audit["last_jd_tdb"] += 1
        self.write_audit()
        with self.assertRaisesRegex(ValueError, "coverage sidecar"):
            audit_retained(self.output, self.query)

    def test_target_frame_and_correction_are_enforced(self):
        text = self.source.read_text()
        for old, new in [("Sun (10)", "Earth (399)"), ("KM-S", "AU-D"), ("GEOMETRIC", "APPARENT"), ("Ecliptic of J2000.0", "ICRF"), ("(-170)", "(-211)")]:
            with self.subTest(new=new), self.assertRaises(ValueError):
                vector_table(text.replace(old, new), self.query["command"])

    def test_query_identity_cannot_change_silently(self):
        with self.assertRaisesRegex(ValueError, "query changed"):
            audit_retained(self.output, {**self.query, "body": "other"})


class DatedHeaders(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        spice.furnsh(os.environ["OBS_MISSION_COVERAGE_TEST_LSK"])

    def test_source_file_kinds_remain_distinct(self):
        text = " Revised: Jan 01, 2000 Verification -170\nTrajectory files Start (TDB) End (TDB)\n DEFINITIVE_EPHEMERIS 2000-Jan-01 12:00 2000-Jan-02 12:00\n PREDICTED 2000-Jan-02 12:00 2000-Jan-03 12:00\n UNKNOWN_KIND 2000-Jan-04 12:00 2000-Jan-05 12:00\n*****"
        segments = header_segments(text, -170)
        self.assertEqual([row["classification"] for row in segments], ["reconstructed", "predicted", "unclassified"])
        self.assertEqual(merge_intervals([row["interval"] for row in segments]), [[0.0, 172800.0], [259200.0, 345600.0]])

    def test_wrong_body_or_unrecognized_header_fails(self):
        with self.assertRaisesRegex(ValueError, "identity"):
            header_segments(" Revised: Jan 01, 2000 Verification -211\nTrajectory files", -170)

    def test_iso_utc_has_no_tdb_silent_shift(self):
        actual = utc_epoch("2000-01-01T12:00:00Z")
        expected = float(spice.str2et("2000 JAN 01 12:00:00 UTC"))
        self.assertEqual(actual, expected)
        self.assertNotEqual(actual, 0.0)
        with self.assertRaisesRegex(ValueError, "must be UTC"):
            utc_epoch("2000-01-01T12:00:00+01:00")


if __name__ == "__main__":
    unittest.main()
