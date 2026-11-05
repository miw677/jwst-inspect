"""The sky, surfaces, ocean and solar raw inputs resolve to the shared raw dataset the configuration names, a fetch never writes into it, and a hydrated attempt reads the published copies of those subjects from the dataset only when the dataset holds the published bytes."""

import csv
import hashlib
import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from observatory.common import ATTEMPT_INPUTS, fetch_directory, input_directory, input_path, shared_input_subjects
from observatory.inputs import shared_published_inputs
from observatory.layout import package_root

SHARED = Path("/data/shared/raw/observatory_inputs")
SUBJECTS = ("sky", "surfaces", "ocean", "solar")
CLEAR = {f"OBS_INPUT_ROOT_{subject.upper()}": "" for subject in SUBJECTS} | {"OBS_KERNEL_ROOT": ""}


def configuration():
    return json.loads((package_root() / "config/observatory/observatory.json").read_text())


class InputRootTests(unittest.TestCase):
    def test_the_configuration_names_the_shared_dataset_for_each_subject(self):
        with patch.dict(os.environ, CLEAR):
            for subject in SUBJECTS:
                self.assertEqual(input_directory("/attempt", subject, configuration()), SHARED / subject)
            self.assertEqual(sorted(shared_input_subjects("/attempt", configuration())), ["kernels", *sorted(SUBJECTS)])

    def test_a_configuration_written_before_the_input_roots_defers_to_the_package(self):
        with patch.dict(os.environ, CLEAR):
            self.assertEqual(input_directory("/attempt", "ocean", {"kernel_urls": []}), SHARED / "ocean")
            self.assertEqual(sorted(shared_input_subjects("/attempt", {"kernel_urls": []})), ["kernels", *sorted(SUBJECTS)])

    def test_an_override_wins_and_attempt_selects_the_attempts_own_inputs(self):
        config = {"input_roots": {"sky": str(SHARED / "sky")}, "kernel_root": ""}
        with patch.dict(os.environ, {**CLEAR, "OBS_INPUT_ROOT_SKY": "/elsewhere"}):
            self.assertEqual(input_directory("/attempt", "sky", config), Path("/elsewhere"))
        with patch.dict(os.environ, {**CLEAR, "OBS_INPUT_ROOT_SKY": ATTEMPT_INPUTS}):
            self.assertEqual(input_directory("/attempt", "sky", config), Path("/attempt/inputs/sky"))
            self.assertEqual(shared_input_subjects("/attempt", config), {})
        with patch.dict(os.environ, CLEAR):
            self.assertEqual(input_directory("/attempt", "gravity", config), Path("/attempt/inputs/gravity"))

    def test_configured_relative_paths_resolve_through_their_subject(self):
        config = {"input_roots": {"ocean": str(SHARED / "ocean")}}
        with patch.dict(os.environ, CLEAR):
            self.assertEqual(input_path("/attempt", "inputs/ocean/nasa/a.nc", config), SHARED / "ocean/nasa/a.nc")
            self.assertEqual(input_path("/attempt", "inputs/horizons/r.csv", config), Path("/attempt/inputs/horizons/r.csv"))
            self.assertEqual(input_path("/attempt", "outputs/config.json", config), Path("/attempt/outputs/config.json"))

    def test_a_fetch_into_a_shared_subject_is_refused(self):
        config = {"input_roots": {"surfaces": str(SHARED / "surfaces")}}
        with patch.dict(os.environ, CLEAR):
            with self.assertRaisesRegex(SystemExit, "shared raw dataset"):
                fetch_directory("/attempt", "surfaces", config)
            self.assertEqual(fetch_directory("/attempt", "horizons", config), Path("/attempt/inputs/horizons"))
        with patch.dict(os.environ, {**CLEAR, "OBS_INPUT_ROOT_SURFACES": ATTEMPT_INPUTS}):
            self.assertEqual(fetch_directory("/attempt", "surfaces", config), Path("/attempt/inputs/surfaces"))

    @unittest.skipUnless((SHARED / "sky/colorimetry").is_dir(), "shared observatory_inputs dataset absent")
    def test_the_shared_dataset_is_read_only_and_listed_in_the_raw_manifest(self):
        with Path("/data/shared/raw/manifest.csv").open(newline="", encoding="utf-8") as stream:
            rows = {row["relpath"] for row in csv.DictReader(stream) if row["dataset"] == SHARED.name}
        files = [path for path in SHARED.rglob("*") if path.is_file()]
        inside = {row for row in rows if row.startswith(f"{SHARED.name}/")}
        self.assertEqual({path.relative_to(SHARED.parent).as_posix() for path in files}, inside)
        # the dataset's acquisition record sits under the raw provenance folder beside the data it describes
        self.assertTrue(all((SHARED.parent / row).is_file() for row in rows - inside), rows - inside)
        self.assertFalse(os.access(SHARED / "sky", os.W_OK))


class SharedHydrationTests(unittest.TestCase):
    def publication(self, raw, data=b"field", record=b'{"path": "x"}\n', listed=True):
        (raw / "set/sky").mkdir(parents=True)
        (raw / "set/sky/a.bin").write_bytes(data)
        (raw / "set/sky/a.bin.source.json").write_bytes(record)
        published_record = b'{"path": "published"}\n'
        with (raw / "manifest.csv").open("w", newline="") as handle:
            writer = csv.writer(handle)
            writer.writerow(["dataset", "relpath", "bytes", "sha256", "source_url", "retrieved_at_utc"])
            writer.writerow(["set", "set/sky/a.bin", len(data), hashlib.sha256(data).hexdigest(), "https://example/a.bin", "2026-09-18T00:00:00Z"])
            writer.writerow(["set", "set/sky/a.bin.source.json", len(record), hashlib.sha256(record).hexdigest(), "https://example/a.bin", "2026-09-18T00:00:00Z"])
        (raw / "provenance").mkdir()
        pairs = {"set/sky/a.bin.source.json": {"published_sha256": hashlib.sha256(published_record).hexdigest(), "sha256": hashlib.sha256(record).hexdigest()}} if listed else {}
        (raw / "provenance/set_record.json").write_text(json.dumps({"dataset": "set", "relocated": pairs}))
        return {
            "attempt/inputs/sky/a.bin": {"sha256": hashlib.sha256(b"field").hexdigest(), "bytes": 5},
            "attempt/inputs/sky/a.bin.source.json": {"sha256": hashlib.sha256(published_record).hexdigest(), "bytes": len(published_record)},
            "attempt/inputs/gravity/g.csv": {"sha256": "0" * 64, "bytes": 1},
        }

    def test_published_subject_files_map_to_the_shared_dataset(self):
        with tempfile.TemporaryDirectory() as tmp:
            raw = Path(tmp)
            files = self.publication(raw)
            with patch.dict(os.environ, {"OBS_RAW_MANIFEST": str(raw / "manifest.csv")}):
                mapped = shared_published_inputs(files, "inputs", {"sky": raw / "set/sky"})
            self.assertEqual(mapped, {"attempt/inputs/sky/a.bin": str(raw / "set/sky/a.bin"), "attempt/inputs/sky/a.bin.source.json": str(raw / "set/sky/a.bin.source.json")})
            self.assertEqual(shared_published_inputs(files, "inputs", {}), {})

    def test_a_shared_file_with_other_bytes_or_no_row_is_refused(self):
        with tempfile.TemporaryDirectory() as tmp:
            raw = Path(tmp)
            files = self.publication(raw, data=b"other")
            with patch.dict(os.environ, {"OBS_RAW_MANIFEST": str(raw / "manifest.csv")}), self.assertRaisesRegex(ValueError, "changed=1"):
                shared_published_inputs(files, "inputs", {"sky": raw / "set/sky"})
        with tempfile.TemporaryDirectory() as tmp:
            raw = Path(tmp)
            files = self.publication(raw)
            (raw / "set/sky/a.bin").unlink()
            with patch.dict(os.environ, {"OBS_RAW_MANIFEST": str(raw / "manifest.csv")}), self.assertRaisesRegex(ValueError, "missing=1"):
                shared_published_inputs(files, "inputs", {"sky": raw / "set/sky"})

    def test_a_relocated_record_needs_its_listed_digest_pair(self):
        with tempfile.TemporaryDirectory() as tmp:
            raw = Path(tmp)
            files = self.publication(raw, listed=False)
            with patch.dict(os.environ, {"OBS_RAW_MANIFEST": str(raw / "manifest.csv")}), self.assertRaisesRegex(ValueError, "changed=1"):
                shared_published_inputs(files, "inputs", {"sky": raw / "set/sky"})

    def test_a_dataset_without_json_records_still_maps_its_data(self):
        with tempfile.TemporaryDirectory() as tmp:
            raw = Path(tmp)
            files = self.publication(raw)
            (raw / "set/sky/a.bin.source.json").unlink()
            listing = (raw / "manifest.csv").read_text().splitlines(keepends=True)
            (raw / "manifest.csv").write_text("".join(line for line in listing if ".source.json" not in line))
            with patch.dict(os.environ, {"OBS_RAW_MANIFEST": str(raw / "manifest.csv")}):
                self.assertEqual(shared_published_inputs(files, "inputs", {"sky": raw / "set/sky"}), {"attempt/inputs/sky/a.bin": str(raw / "set/sky/a.bin")})


if __name__ == "__main__":
    unittest.main()
