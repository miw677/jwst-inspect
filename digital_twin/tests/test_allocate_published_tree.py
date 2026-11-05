"""A member allocates an attempt from the read-only published group root; a protected checkout and a protected executions root stay refused."""

import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

TOOL = Path(__file__).resolve().parents[1] / "tools/allocate_attempt.py"


def package(root: Path, published: bool) -> None:
    """Write the smallest package the allocator reads: registry, one experiment and its protocol."""
    (root / "research/studies/fixture_study/experiments").mkdir(parents=True)
    (root / "research/studies/fixture_study/protocols").mkdir(parents=True)
    (root / "research/registry.yaml").write_text("studies:\n  - id: fixture_study\n")
    (root / "research/studies/fixture_study/experiments/fixture_v1.yaml").write_text("protocol: fixture_v1\n")
    (root / "research/studies/fixture_study/protocols/fixture_v1.md").write_text("# Fixture\n")
    if published:
        (root / "SOURCE_GENERATION.json").write_text(json.dumps({"commit": "c" * 40}))


def allocate(package_root: Path, executions: Path, protected: Path, cwd: Path) -> subprocess.CompletedProcess:
    env = {**os.environ, "DT_PROTECTED_ROOTS": str(protected)}
    return subprocess.run([sys.executable, str(TOOL), "--study", "fixture_study", "--experiment", "fixture_v1", "--package-root", str(package_root), "--executions-root", str(executions)], capture_output=True, text=True, env=env, cwd=cwd)


class AllocatePublishedTreeTest(unittest.TestCase):
    def test_published_root_allocates_with_its_generation_commit(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            published = tmp / "groups/digital_twin"
            package(published, published=True)
            result = allocate(published, tmp / "scratch/executions", published, tmp)
            self.assertEqual(result.returncode, 0, result.stderr)
            attempt = json.loads((Path(result.stdout.strip().splitlines()[-1]) / "attempt.json").read_text())
            self.assertEqual(attempt["source"], {"commit": "c" * 40, "dirty": False, "published_tree": str(published)})

    def test_protected_checkout_and_executions_root_stay_refused(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            protected = tmp / "groups/digital_twin"
            package(protected, published=False)
            self.assertIn("refusing package_root", allocate(protected, tmp / "scratch/executions", protected, tmp).stderr)
            published = tmp / "published"
            package(published, published=True)
            self.assertIn("refusing executions_root", allocate(published, protected / "runs", protected, tmp).stderr)


if __name__ == "__main__":
    unittest.main()
