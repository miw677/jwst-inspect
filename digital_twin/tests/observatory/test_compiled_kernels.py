"""A new session snapshot takes the numba compilations of an unchanged kernel from the previous snapshot, and none for a changed one."""

import os
import shutil
import tempfile
import unittest
from pathlib import Path

from observatory.readiness import seed_compiled_kernels

MODULE = "src/observatory/encounter_kernel.py"


class CompiledKernelSeedTests(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.root = Path(self.directory.name)
        self.package = self.root / "package" / MODULE
        self.package.parent.mkdir(parents=True)
        self.package.write_text("def segment():\n    return 0\n")

    def tearDown(self):
        self.directory.cleanup()

    def snapshot(self, name):
        target = self.root / "sources" / name / MODULE
        target.parent.mkdir(parents=True)
        shutil.copy2(self.package, target)
        return self.root / "sources" / name

    def test_an_unchanged_kernel_takes_the_previous_compilations(self):
        previous = self.snapshot("previous")
        cache = previous / "src/observatory/__pycache__"
        cache.mkdir()
        for name in ("encounter_kernel.segment-85.py311.nbi", "encounter_kernel.segment-85.py311.1.nbc", "other.segment-1.py311.nbi"):
            (cache / name).write_bytes(b"compiled")
        current = self.snapshot("current")
        seeded = seed_compiled_kernels(self.root / "sources", current)
        self.assertEqual([row["files"] for row in seeded], [2])
        copied = sorted(path.name for path in (current / "src/observatory/__pycache__").iterdir())
        self.assertEqual(copied, ["encounter_kernel.segment-85.py311.1.nbc", "encounter_kernel.segment-85.py311.nbi"])

    def test_a_changed_kernel_or_stamp_takes_no_seed(self):
        previous = self.snapshot("previous")
        (previous / "src/observatory/__pycache__").mkdir()
        (previous / "src/observatory/__pycache__/encounter_kernel.segment-85.py311.nbi").write_bytes(b"compiled")
        current = self.snapshot("current")
        (current / MODULE).write_text("def segment():\n    return 1\n")
        self.assertEqual(seed_compiled_kernels(self.root / "sources", current), [])
        shutil.copy2(self.package, current / MODULE)
        stamp = (current / MODULE).stat()
        os.utime(current / MODULE, (stamp.st_atime, stamp.st_mtime + 10))
        self.assertEqual(seed_compiled_kernels(self.root / "sources", current), [])
        self.assertEqual(seed_compiled_kernels(self.root / "missing", current), [])


if __name__ == "__main__":
    unittest.main()
