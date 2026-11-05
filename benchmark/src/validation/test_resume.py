"""Frame-level resume: a restart must reuse completed frames, and only when it is sound.

An interrupted render leaves real work on disk. Job 5878 hit its 20-minute limit with 91
of 100 frames rendered and valid; without a frame-level skip that work is paid for twice.
These tests pin the completeness rule and the condition under which skipping is safe.

The actual completeness method is loaded without Isaac imports and tested against
checkpoint hashes, including partial and corrupted outputs.
"""
import json
import os
import shutil
import tempfile
import unittest
from pathlib import Path

import ast
import sys
from types import SimpleNamespace

GENERATION = Path(__file__).resolve().parents[1] / 'generation'
sys.path.insert(0, str(GENERATION))
from factory.checkpoints import PATTERNS, mark_complete

# Exercise the actual method without importing Isaac-only modules.
tree = ast.parse((GENERATION / 'factory/replicator.py').read_text())
cls = next(node for node in tree.body if isinstance(node, ast.ClassDef) and node.name == 'ReplicatorManager')
method = next(node for node in cls.body if isinstance(node, ast.FunctionDef) and node.name == 'frame_is_complete')
namespace = {}
exec(compile(ast.Module(body=[method], type_ignores=[]), 'replicator.py', 'exec'), namespace)
REQUIRED = PATTERNS


def frame_is_complete(output_dir, frame_id):
    return namespace['frame_is_complete'](SimpleNamespace(output_dir=output_dir), frame_id)


class FrameCompletenessTests(unittest.TestCase):
    def setUp(self):
        self.dir = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, self.dir)

    def write(self, frame, names=REQUIRED, size=16):
        for pattern in names:
            p = Path(self.dir) / pattern.format(int(frame))
            p.write_bytes(b"{}" if p.suffix == '.json' and size else b"x" * size)
        if names == REQUIRED and size:
            mark_complete(self.dir, int(frame))

    def test_a_fully_written_frame_is_complete(self):
        self.write(7)
        self.assertTrue(frame_is_complete(self.dir, 7))

    def test_nonempty_outputs_without_checkpoint_are_incomplete(self):
        self.write(7)
        (Path(self.dir) / 'checkpoint_0007.json').unlink()
        self.assertFalse(frame_is_complete(self.dir, 7))

    def test_changed_nonempty_output_is_incomplete(self):
        self.write(7)
        (Path(self.dir) / 'rgb_rt_0007.png').write_bytes(b'changed')
        self.assertFalse(frame_is_complete(self.dir, 7))

    def test_a_frame_with_nothing_on_disk_is_not_complete(self):
        self.assertFalse(frame_is_complete(self.dir, 7))

    def test_a_frame_missing_one_artefact_is_not_complete(self):
        """A run interrupted between writes must be redone, not trusted."""
        for missing in REQUIRED:
            with self.subTest(missing=missing):
                shutil.rmtree(self.dir); os.makedirs(self.dir)
                self.write(3, names=[p for p in REQUIRED if p != missing])
                self.assertFalse(frame_is_complete(self.dir, 3))

    def test_a_zero_byte_artefact_is_not_complete(self):
        """A file created but not yet written is the classic interrupted-write case."""
        self.write(4)
        (Path(self.dir) / "depth_0004.npy").write_bytes(b"")
        self.assertFalse(frame_is_complete(self.dir, 4))

    def test_completeness_is_per_frame(self):
        self.write(0)
        self.assertTrue(frame_is_complete(self.dir, 0))
        self.assertFalse(frame_is_complete(self.dir, 1))

    def test_frame_ids_are_zero_padded_to_four(self):
        self.write(12)
        self.assertTrue(frame_is_complete(self.dir, 12))
        self.assertTrue(os.path.exists(Path(self.dir) / "rgb_rt_0012.png"))

    def test_no_output_dir_is_never_complete(self):
        self.assertFalse(frame_is_complete(None, 0))

    def test_both_render_modes_are_required(self):
        """rt alone is not a finished frame: the dataset ships both."""
        self.write(5, names=[p for p in REQUIRED if p != "rgb_pt_{:04d}.png"])
        self.assertFalse(frame_is_complete(self.dir, 5))


class ResumeSoundnessTests(unittest.TestCase):
    """Skipping is only sound when a frame's randomness comes from its index."""

    @staticmethod
    def skip_allowed(config):
        return bool(config.get("randomization", {}).get("frame_indexed_reseed", False))

    def test_skip_is_allowed_under_frame_indexed_reseed(self):
        self.assertTrue(self.skip_allowed({"randomization": {"frame_indexed_reseed": True}}))

    def test_skip_is_refused_under_sequence_reseeding(self):
        """Otherwise skipping frame k shifts every later frame's draw."""
        self.assertFalse(self.skip_allowed({"randomization": {"frame_indexed_reseed": False}}))

    def test_skip_is_refused_when_unspecified(self):
        self.assertFalse(self.skip_allowed({"randomization": {}}))
        self.assertFalse(self.skip_allowed({}))


if __name__ == "__main__":
    unittest.main()
