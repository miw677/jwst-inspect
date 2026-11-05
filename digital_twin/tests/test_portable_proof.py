"""A portable proof names private folders only by the publisher's tokens and keeps every other byte."""

import json
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
from portable_proof import portable, portable_notebook  # noqa: E402


class PortableProofTest(unittest.TestCase):
    def test_private_folders_become_tokens(self):
        text, count = portable("root=/data/scratch/member_1/runs/x and /home/member_1/.cache but /data/shared/assets stays")
        self.assertEqual(text, "root=${DT_PRIVATE_SCRATCH}/runs/x and ${HOME}/.cache but /data/shared/assets stays")
        self.assertEqual(count, 2)

    def test_a_scratch2_folder_keeps_its_own_token(self):
        text, count = portable("new=/data/scratch2/member_1/runs/x old=/data/scratch/member_1/runs/y")
        self.assertEqual(text, "new=${DT_PRIVATE_SCRATCH2}/runs/x old=${DT_PRIVATE_SCRATCH}/runs/y")
        self.assertEqual(count, 2)

    def test_notebook_and_its_green_run_summary_are_tokenized(self):
        with tempfile.TemporaryDirectory() as tmp:
            run = Path(tmp) / "scratch_run"
            (run / "reports").mkdir(parents=True)
            private_run = f"/data/scratch/member_1/runs/{run.name}"
            (run / "reports/run_summary.json").write_text(json.dumps({"acceptance_green": True, "run_dir": private_run}))
            notebook = Path(tmp) / "proof.ipynb"
            done = f"[proof done] status=MEASURED green=True artifacts=3 root={run} elapsed_s=1.0\n"
            cell = {"cell_type": "code", "execution_count": 1, "source": ["print(1)\n"], "outputs": [{"output_type": "stream", "name": "stdout", "text": [f"path={private_run}\n", done]}]}
            notebook.write_text(json.dumps({"cells": [cell], "metadata": {}, "nbformat": 4, "nbformat_minor": 5}))
            receipt = portable_notebook(notebook)
            tokenized = json.loads(notebook.read_text())
            self.assertIn("path=${DT_PRIVATE_SCRATCH}/runs/scratch_run\n", tokenized["cells"][0]["outputs"][0]["text"])
            summary = json.loads((Path(tmp) / "verification_run_summary.json").read_text())
            self.assertEqual(summary, {"acceptance_green": True, "run_dir": "${DT_PRIVATE_SCRATCH}/runs/scratch_run"})
            self.assertEqual((receipt["notebook_replacements"], receipt["summary_replacements"]), (1, 1))

    def test_a_notebook_without_a_green_run_is_refused(self):
        with tempfile.TemporaryDirectory() as tmp:
            notebook = Path(tmp) / "proof.ipynb"
            notebook.write_text(json.dumps({"cells": [], "metadata": {}, "nbformat": 4, "nbformat_minor": 5}))
            with self.assertRaises(SystemExit):
                portable_notebook(notebook)


if __name__ == "__main__":
    unittest.main()
