"""Check retained diagnostic evidence and the installed metadata failure without starting Kit."""

import ast
import importlib.util
import os
import re
import unittest
from collections import defaultdict
from contextlib import suppress
from enum import Enum, auto
from pathlib import Path
from types import SimpleNamespace

STUDY = Path(__file__).resolve().parents[2]
SPEC = importlib.util.spec_from_file_location("native_diagnostics", STUDY / "src/observatory/native/native_diagnostics.py")
DIAGNOSTICS = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(DIAGNOSTICS)


class DiagnosticEvidenceTests(unittest.TestCase):
    def test_traceback_continuations_survive_log_collection(self):
        lines = [
            "[Warning] import failed",
            "Traceback (most recent call last):",
            '  File "example.py", line 3',
            "TypeError: metadata missing",
            "[Info] next event",
        ]
        rows = DIAGNOSTICS.log_alerts(lines)
        self.assertEqual(len(rows), 2)
        self.assertIn("TypeError: metadata missing", rows[-1]["text"])
        self.assertNotIn("next event", rows[-1]["text"])

    def test_library_mapping_keeps_path_and_deduplicates_segments(self):
        maps = "1000-2000 r--p 0000 08:01 42 /runtime/with space/libusd.so\n2000-3000 r-xp 1000 08:01 42 /runtime/with space/libusd.so\n3000-4000 rw-p 0000 00:00 0 [heap]"
        rows = DIAGNOSTICS.mapped_libraries(maps, re.compile("usd"))
        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0]["path"], "/runtime/with space/libusd.so")
        self.assertEqual(len(rows[0]["segments"]), 2)


def source_definitions(path, names, namespace):
    tree = ast.parse(path.read_text(), filename=str(path))
    selected = []
    for node in tree.body:
        if (
            isinstance(node, (ast.ClassDef, ast.FunctionDef))
            and node.name in names
            or isinstance(node, ast.Assign)
            and any(isinstance(target, ast.Name) and target.id in names for target in node.targets)
        ):
            selected.append(node)
    preamble = ast.parse("from __future__ import annotations").body
    exec(compile(ast.Module(body=preamble + selected, type_ignores=[]), str(path), "exec"), namespace)
    return SimpleNamespace(__file__=str(path), **{name: namespace[name] for name in names})


class InstalledAnimationMetadataTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        configured = os.environ.get("OBS_DIAGNOSTIC_ISAAC_ROOT")
        if not configured:
            raise unittest.SkipTest("Set OBS_DIAGNOSTIC_ISAAC_ROOT to the pinned installed runtime for the source-backed reproduction")
        root = Path(configured) / "extscache"
        (cls.extension,) = root.glob("omni.anim.graph.core-*")
        (tools,) = root.glob("omni.graph.tools-*")
        cls.internal = tools / "omni/graph/tools/_impl/internal"
        namespace = {
            "Path": Path,
            "defaultdict": defaultdict,
            "Enum": Enum,
            "auto": auto,
            "re": re,
            "suppress": suppress,
            "LOG": SimpleNamespace(disabled=True),
        }
        files = source_definitions(
            cls.internal / "file_utils.py",
            {"FileType", "_FILE_PREFIXES", "_FILE_SUFFIXES", "get_ogn_type_and_node", "is_generated_file_type", "is_user_file_type"},
            namespace,
        )
        namespace.update(get_generator_extension_version=lambda _: (1, 0, 0), get_target_extension_version=lambda _: (1, 0, 0))
        versions = source_definitions(
            cls.internal / "versions.py", {"Compatibility", "VersionProperties", "_version_compatibility", "GenerationVersions"}, namespace
        )
        definitions = source_definitions(cls.internal / "node_type_definition.py", {"NodeTypeDefinition"}, namespace)
        prefix = "omni.graph.tools._impl.internal."
        cls.modules = {prefix + "file_utils": files, prefix + "versions": versions, prefix + "node_type_definition": definitions}
        cls.result = DIAGNOSTICS.animation_version_probe(cls.extension, cls.modules)

    def test_shipped_test_selection_reproduces_missing_version_exception(self):
        self.assertTrue(self.result["nodes"])
        self.assertEqual(self.result["version_sources"], [])
        for row in self.result["nodes"]:
            self.assertTrue(all(value is None for value in row["generated_versions"].values()))
            self.assertEqual(row["database_to_use"], {"status": "returned", "path": None})
            self.assertEqual(row["test_to_use"]["exception"], "TypeError: 'NoneType' object is not subscriptable")
            self.assertIn("_version_compatibility", row["test_to_use"]["traceback"])
            self.assertIn("actual_version[0]", row["test_to_use"]["traceback"])

    def test_ogn_keys_are_already_qualified(self):
        import json

        for row in self.result["nodes"]:
            keys = [key for key in json.loads(row["definition"]["text"]) if not key.startswith("$")]
            self.assertTrue(keys)
            self.assertTrue(all(key.startswith("omni.anim.graph.") for key in keys))


if __name__ == "__main__":
    unittest.main()
