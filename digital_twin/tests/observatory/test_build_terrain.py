"""The scene build authors root tiles through the terrain runtime; its offline runtime carries the state tile authoring reads, including the atmosphere shell binding."""

import json
import tempfile
import unittest
from pathlib import Path

from pxr import Sdf, Usd

from observatory.build import offline_terrain
from observatory.common import sha256


def write(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data))
    return path


class OfflineTerrain(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        medium = self.root / "outputs/atmosphere/key"
        atmosphere = write(medium / "manifest.json", {"medium": "fixture"})
        write(self.root / "outputs/atmosphere/latest.json", {"manifest": str(atmosphere), "sha256": sha256(atmosphere)})
        artifacts = {}
        for name in ("mbsdf", "module"):
            path = medium / "shell/s" / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(name.encode())
            artifacts[name] = {"path": str(path), "sha256": sha256(path)}
        shell = write(
            medium / "shell/s/manifest.json",
            {"identity_key": "shellkey", **artifacts, "surface": {"enabled": False}, "atmosphere_manifest": {"sha256": sha256(atmosphere)}},
        )
        write(medium / "shell/latest.json", {"manifest": str(shell), "sha256": sha256(shell)})
        self.stage = Usd.Stage.CreateInMemory()
        prim = self.stage.DefinePrim("/World/Bodies/Earth/Atmosphere", "Xform")
        self.attribute = prim.CreateAttribute("observatory:atmosphere", Sdf.ValueTypeNames.String)

    def test_earth_tiles_resolve_the_shell_the_build_bound(self):
        self.attribute.Set(json.dumps({"shell": "shellkey"}))
        terrain = offline_terrain(self.stage, 1000.0, self.root)
        self.assertIsNone(terrain.atmosphere_record("Earth"), "a shell without surface illumination leaves the tiles unlit")
        self.assertTrue(terrain.atmosphere_resolved)
        self.assertIsNone(terrain.atmosphere_record("Moon"))

    def test_a_stage_bound_to_another_shell_is_refused(self):
        self.attribute.Set(json.dumps({"shell": "othershell"}))
        with self.assertRaisesRegex(ValueError, "rebuild the scene"):
            offline_terrain(self.stage, 1000.0, self.root).atmosphere_record("Earth")
