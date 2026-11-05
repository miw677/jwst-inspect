"""Exercise source guards, real vendor selectors and narrow import adaptation without Kit or GPUs."""

import ast
import hashlib
import importlib.util
import json
import os
import re
import shutil
import sys
import tempfile
import unittest
from collections import defaultdict
from contextlib import suppress
from enum import Enum, auto
from pathlib import Path
from types import ModuleType, SimpleNamespace
from unittest.mock import patch

from observatory import vendor_compat as compat

STUDY = Path(__file__).resolve().parents[2]
MANIFEST = json.loads((STUDY / "config/observatory/vendor_compatibility.json").read_text())


def definitions(path, names, namespace):
    tree = ast.parse(path.read_text(), filename=str(path))
    nodes = [
        item
        for item in tree.body
        if isinstance(item, (ast.ClassDef, ast.FunctionDef))
        and item.name in names
        or isinstance(item, ast.Assign)
        and any(isinstance(target, ast.Name) and target.id in names for target in item.targets)
    ]
    exec(compile(ast.Module(body=ast.parse("from __future__ import annotations").body + nodes, type_ignores=[]), str(path), "exec"), namespace)
    return SimpleNamespace(__file__=str(path), **{name: namespace[name] for name in names})


class GuardTests(unittest.TestCase):
    def test_receipt_rejects_partial_closed_foreign_or_changed_manifest(self):
        digest = hashlib.sha256(json.dumps(MANIFEST, sort_keys=True).encode()).hexdigest()
        base = {
            "schema": "observatory-vendor-compatibility-receipt-v1",
            "pid": os.getpid(),
            "manifest_sha256": digest,
            "events": [{"event": name} for name in ("installed", "animation_selector_installed", "hoops_kit_libraries_reused", "hoops_bindings_imported")]
            + [{"event": "animation_test_selected", "node": Path(row["definition"]).stem} for row in MANIFEST["animation_nodes"]],
        }
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "vendor_compatibility.json"
            path.write_text(json.dumps(base))
            self.assertEqual(compat.validate_receipt(directory, os.getpid())["status"], "adapter_events_complete")
            for change in ({"events": base["events"][:-1]}, {"events": base["events"] + [{"event": "closed"}]}, {"pid": -1}, {"manifest_sha256": "changed"}):
                with self.subTest(change=change):
                    path.write_text(json.dumps({**base, **change}))
                    with self.assertRaises(RuntimeError):
                        compat.validate_receipt(directory, os.getpid())

    def test_library_resolution_refuses_missing_duplicate_or_wrong_provider(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            lib = root / "vendor/bin/libtarget.so"
            lib.parent.mkdir(parents=True)
            lib.touch()
            manifest = {"libraries": [{"name": lib.name, "path": "vendor/bin/libtarget.so"}]}
            line = f"0-1 r-xp 0000 01:01 1 {lib}\n"
            self.assertEqual(compat.kit_library_paths(root, manifest, line), [lib])
            for maps in ("", line + "1-2 r-xp 0000 01:01 2 /other/libtarget.so\n", "0-1 r-xp 0000 01:01 2 /other/libtarget.so\n"):
                with self.subTest(maps=maps), self.assertRaisesRegex(RuntimeError, "ownership"):
                    compat.kit_library_paths(root, manifest, maps)

    def test_source_drift_rejected_before_execution(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "source.py"
            path.write_text('raise AssertionError("must not execute")')
            with self.assertRaisesRegex(RuntimeError, "source changed"):
                compat.verified_source(directory, {"files": {"source.py": "wrong"}}, "source.py")

    def test_real_no_load_reuses_existing_system_library(self):
        maps = Path("/proc/self/maps").read_text()
        candidates = [path for name, paths in compat.mapped_paths(maps).items() if name == "libc.so.6" for path in paths]
        self.assertEqual(len(candidates), 1)
        library = Path(candidates[0]).resolve()
        owner = compat.Compatibility("/", "/unused", {"libraries": [{"name": library.name, "path": str(library).lstrip("/")}]})
        owner.emit = lambda *args, **kwargs: None
        before = compat.mapped_paths(maps)
        owner.preload_kit_libraries()
        after = compat.mapped_paths(Path("/proc/self/maps").read_text())
        self.assertEqual(before[library.name], after[library.name])
        self.assertEqual(len(owner.handles), 1)

    def test_late_install_refused_without_changing_importers(self):
        before = list(sys.meta_path)
        with patch.dict(sys.modules, {"omni.converter.hoops": ModuleType("omni.converter.hoops")}):
            with self.assertRaisesRegex(RuntimeError, "before Animation Graph"):
                compat.install("/unused", "/unused")
        self.assertEqual(sys.meta_path, before)


class InstalledSourceTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        configured = os.environ.get("OBS_COMPAT_SOURCE_ROOT")
        if not configured:
            raise unittest.SkipTest("Set OBS_COMPAT_SOURCE_ROOT to the extracted pinned Isaac source tree")
        cls.root = Path(configured)
        cls.internal = cls.root / MANIFEST["providers"]["tools"] / "omni/graph/tools/_impl/internal"
        for path in MANIFEST["files"]:
            compat.verified_source(cls.root, MANIFEST, path)

    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.directory = Path(self.temporary.name)
        self.addCleanup(self.temporary.cleanup)
        namespace = {
            "Path": Path,
            "defaultdict": defaultdict,
            "Enum": Enum,
            "auto": auto,
            "re": re,
            "suppress": suppress,
            "LOG": SimpleNamespace(disabled=True),
        }
        definitions(
            self.internal / "file_utils.py",
            {"FileType", "_FILE_PREFIXES", "_FILE_SUFFIXES", "get_ogn_type_and_node", "is_generated_file_type", "is_user_file_type"},
            namespace,
        )
        namespace.update(get_generator_extension_version=lambda _: (1, 81, 0), get_target_extension_version=lambda _: (3, 1, 5))
        definitions(self.internal / "versions.py", {"Compatibility", "VersionProperties", "_version_compatibility", "GenerationVersions"}, namespace)
        definitions(self.internal / "node_type_definition.py", {"NodeTypeDefinition"}, namespace)
        self.module = SimpleNamespace(__file__=str(self.internal / "node_type_definition.py"), **namespace)
        self.owner = compat.Compatibility(self.root, self.directory / "receipts", MANIFEST)
        self.events = []
        self.owner.emit = lambda event, **payload: self.events.append((event, payload))
        self.addCleanup(self.owner.close)

    def node(self, row):
        module = self.module
        source = self.root / row["definition"]
        node = module.NodeTypeDefinition(source.stem, source)
        node.add_files([(self.root / row["test"], module.FileType.TEST), (self.root / row["template"], module.FileType.USD)])
        return node

    def cache_fixture(self, row, node):
        for key, kind in [("test", self.module.FileType.TEST), ("template", self.module.FileType.USD)]:
            original = self.root / row[key]
            copied = self.directory / node.name / original.name
            copied.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(original, copied)
            node.cached_files[kind] = copied
        return node.cached_files[self.module.FileType.TEST][0]

    def test_actual_vendor_none_failure_is_repaired_for_all_shipped_nodes(self):
        nodes = [(row, self.node(row)) for row in MANIFEST["animation_nodes"]]
        for _, node in nodes:
            with self.assertRaisesRegex(TypeError, "not subscriptable"):
                node.test_to_use()
        self.owner.patch_selector(self.module)
        for row, node in nodes:
            selected = self.cache_fixture(row, node)
            self.assertEqual(node.test_to_use(), selected)
            self.assertTrue(all(value is None for value in node.generated_versions._versions.values()))
        self.assertEqual(sum(event == "animation_test_selected" for event, _ in self.events), len(nodes))

    def test_missing_stale_or_wrong_version_cache_fails_instead_of_dropping_tests(self):
        row = MANIFEST["animation_nodes"][0]
        node = self.node(row)
        self.owner.patch_selector(self.module)
        with self.assertRaisesRegex(RuntimeError, "requires regenerated"):
            node.test_to_use()
        self.cache_fixture(row, node)
        node.cached_files.file_info[self.module.FileType.TEST] = (node.cached_files[self.module.FileType.TEST][0], 0)
        with self.assertRaisesRegex(RuntimeError, "requires regenerated"):
            node.test_to_use()
        self.cache_fixture(row, node)
        key = next(iter(node.cached_versions._versions))
        node.cached_versions._versions[key] = (0, 0, 0)
        with self.assertRaisesRegex(RuntimeError, "unverified generator"):
            node.test_to_use()

    def test_known_versions_and_unrelated_nodes_use_original_selector(self):
        row = MANIFEST["animation_nodes"][0]
        node = self.node(row)
        self.owner.patch_selector(self.module)
        node.generated_versions = self.module.GenerationVersions(self.module.Compatibility.FullyCompatible)
        self.assertEqual(node.test_to_use(), self.root / row["test"])
        unrelated = self.directory / "Unrelated.ogn"
        unrelated.write_text("{}")
        other = self.module.NodeTypeDefinition("Unrelated", unrelated)
        other.add_files([(self.root / row["test"], self.module.FileType.TEST)])
        with self.assertRaisesRegex(TypeError, "not subscriptable"):
            other.test_to_use()

    def test_close_restores_own_selector_and_does_not_overwrite_foreign_change(self):
        original = self.module.NodeTypeDefinition.test_to_use
        self.owner.patch_selector(self.module)
        self.owner.close()
        self.assertIs(self.module.NodeTypeDefinition.test_to_use, original)
        self.module.NodeTypeDefinition.test_to_use = lambda _: "other owner"
        self.owner.close()
        self.assertEqual(self.module.NodeTypeDefinition.test_to_use(None), "other owner")

    def test_original_hoops_warning_and_corrected_binding_import(self):
        path = self.root / MANIFEST["hoops_source"]
        data = path.read_bytes()
        pxr = ModuleType("pxr")
        pxr.Sdf, pxr.Tf = object(), object()
        native = ModuleType("fixture._omni_converter_hoops")
        native.convert = object()

        def execute(code):
            namespace = {
                "__file__": str(path),
                "__name__": "fixture",
                "__package__": "fixture",
                "_observatory_preload_kit_libraries": lambda: self.events.append(("preload", {})),
            }
            with patch.dict(sys.modules, {"pxr": pxr, "fixture._omni_converter_hoops": native}), patch("importlib.util.find_spec", return_value=None):
                exec(code, namespace)
            return namespace

        with self.assertLogs("fixture", level="WARNING") as original_logs:
            original = execute(compile(data, str(path), "exec"))
        self.assertEqual(len(original_logs.records), len(MANIFEST["libraries"]))
        with self.assertNoLogs("fixture", level="WARNING"):
            repaired = execute(compat.corrected_hoops_code(data, str(path)))
        self.assertIs(original["convert"], native.convert)
        self.assertIs(repaired["convert"], native.convert)
        self.assertEqual(self.events, [("preload", {})])

    def test_install_and_close_are_session_owned(self):
        before = list(sys.meta_path)
        owner = compat.install(self.root, self.directory / "install")
        self.addCleanup(owner.close)
        self.assertIs(sys.meta_path[0], owner.finder)
        self.assertIsNone(owner.finder.find_spec("unrelated.test"))
        with self.assertRaisesRegex(RuntimeError, "already installed"):
            compat.install(self.root, self.directory / "duplicate")
        owner.close()
        self.assertEqual(sys.meta_path, before)

    def test_real_import_protocol_preserves_hoops_exports(self):
        manifest = {**MANIFEST, "hoops_module": "hoops"}
        owner = compat.Compatibility(self.root, self.directory, manifest)
        events = []
        owner.emit = lambda event, **payload: events.append(event)
        owner.preload_kit_libraries = lambda: events.append("verified_preload")
        owner.finder = compat._Finder(owner)
        pxr = ModuleType("pxr")
        pxr.Sdf, pxr.Tf = object(), object()
        native = ModuleType("hoops._omni_converter_hoops")
        native.convert = object()
        parent = (self.root / manifest["hoops_source"]).parent.parent
        sys.meta_path.insert(0, owner.finder)
        sys.path.insert(0, str(parent))
        try:
            with patch.dict(sys.modules, {"pxr": pxr, "hoops._omni_converter_hoops": native}), patch("importlib.util.find_spec", return_value=None):
                loaded = importlib.import_module("hoops")
                self.assertIs(loaded.convert, native.convert)
                self.assertIsInstance(loaded.__spec__.loader, compat._Loader)
                self.assertEqual(events, ["verified_preload", "hoops_bindings_imported"])
        finally:
            sys.modules.pop("hoops", None)
            sys.path.remove(str(parent))
            owner.close()

    def test_native_validation_requires_test_imports_and_node_registration(self):
        owner = compat.Compatibility(self.root, self.directory, MANIFEST)
        for event in ("installed", "animation_selector_installed", "hoops_kit_libraries_reused", "hoops_bindings_imported"):
            owner.emit(event)
        modules = {}
        names = set()
        for row in MANIFEST["animation_nodes"]:
            name = Path(row["definition"]).stem
            test = self.root / row["test"]
            source = self.root / row["definition"]
            owner.emit("animation_test_selected", node=name, test=str(test), test_sha256=compat.sha256(test), source=str(source))
            modules[f"omni.anim.graph.core.ogn.tests.Test{name}"] = SimpleNamespace(__file__=str(test), TestOgn=type("TestOgn", (), {}))
            names.update(key for key in json.loads(source.read_text()) if not key.startswith("$"))
        modules["omni.graph.core"] = SimpleNamespace(get_registered_nodes=lambda: names)
        modules["omni.converter.hoops._omni_converter_hoops"] = SimpleNamespace(__file__="test-native-binding-fixture")
        with patch.dict(sys.modules, modules):
            self.assertEqual(compat.validate_startup(self.directory)["status"], "startup_imports_verified")
            omitted = next(name for name in modules if ".tests." in name)
            sys.modules.pop(omitted)
            with self.assertRaisesRegex(RuntimeError, "test is not imported"):
                compat.validate_startup(self.directory)
        modules["omni.graph.core"] = SimpleNamespace(get_registered_nodes=lambda: [])
        with patch.dict(sys.modules, modules), self.assertRaisesRegex(RuntimeError, "native nodes missing"):
            compat.validate_startup(self.directory)


if __name__ == "__main__":
    unittest.main()
