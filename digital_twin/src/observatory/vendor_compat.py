"""Apply source-guarded startup repairs without modifying installed Kit packages."""

from __future__ import annotations

import ast
import ctypes
import hashlib
import importlib.abc
import json
import os
import sys
import threading
from pathlib import Path

from .common import atomic_json, sha256, utc
from .layout import package_root


def verified_source(root, manifest, relative):
    path = (Path(root) / relative).resolve()
    if not path.is_relative_to(Path(root).resolve()):
        raise RuntimeError(f"Compatibility source escapes the runtime: {relative}")
    data = path.read_bytes()
    actual = hashlib.sha256(data).hexdigest()
    expected = manifest["files"][relative]
    if actual != expected:
        raise RuntimeError(f"Compatibility source changed: {path} detected={actual} expected={expected}")
    return data


def mapped_paths(text):
    paths = {}
    for line in text.splitlines():
        fields = line.split(maxsplit=5)
        if len(fields) == 6 and fields[5].startswith("/"):
            paths.setdefault(Path(fields[5]).name, set()).add(fields[5])
    return paths


def kit_library_paths(root, manifest, maps_text):
    observed = mapped_paths(maps_text)
    result = []
    for library in manifest["libraries"]:
        expected = (Path(root) / library["path"]).resolve()
        candidates = observed.get(library["name"], set())
        if not expected.is_file() or candidates != {str(expected)}:
            raise RuntimeError(f"Kit library ownership is not established: {library['name']} expected={expected} mapped={sorted(candidates)}")
        result.append(expected)
    return result


def cached_animation_test(definition, module, emit):
    versions = module.GenerationVersions(module.Compatibility.FullyCompatible)
    current = dict(versions._versions)
    cached = dict(definition.cached_versions._versions)
    if not current or any(value is None for value in current.values()) or cached != current:
        raise RuntimeError(f"Animation Graph test cache has unverified generator/target versions: {definition.name}")
    test, mtime = definition.cached_files[module.FileType.TEST]
    source, source_mtime = definition.user_files[module.FileType.OGN]
    template, _ = definition.cached_files[module.FileType.USD]
    if test is None or not test.is_file() or mtime < source_mtime or template is None or not template.is_file():
        raise RuntimeError(f"Animation Graph requires regenerated test and USD template from the current generator: {definition.name}")
    emit(
        "animation_test_selected",
        node=definition.name,
        packaged_versions="unknown",
        source=str(source),
        source_sha256=sha256(source),
        test=str(test),
        test_sha256=sha256(test),
        template=str(template),
        template_sha256=sha256(template),
        generated_versions={key.value: value for key, value in current.items()},
    )
    return test


def corrected_hoops_code(data, filename):
    tree = ast.parse(data, filename=filename)
    selected = [node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name == "_preload_linux_runtime_libraries"]
    if len(selected) != 1:
        raise RuntimeError(f"Hoops preload entrypoint changed: {filename}")
    selected[0].body = ast.parse("return _observatory_preload_kit_libraries()").body
    return compile(ast.fix_missing_locations(tree), filename, "exec")


class Compatibility:
    """Own two targeted import adapters and their session-local evidence."""

    def __init__(self, isaac_root, receipt_directory, manifest):
        self.root = Path(isaac_root).resolve()
        self.directory = Path(receipt_directory)
        self.manifest = manifest
        self.events = []
        self.lock = threading.RLock()
        self.original_selector = None
        self.selector_class = None
        self.selector_wrapper = None
        self.finder = None
        self.handles = []

    def emit(self, event, **payload):
        with self.lock:
            self.events.append({"utc": utc(), "event": event, **payload})
            atomic_json(
                self.directory / "vendor_compatibility.json",
                {
                    "schema": "observatory-vendor-compatibility-receipt-v1",
                    "pid": os.getpid(),
                    "runtime_root": str(self.root),
                    "manifest_sha256": hashlib.sha256(json.dumps(self.manifest, sort_keys=True).encode()).hexdigest(),
                    "events": self.events,
                    "native_feature_acceptance": "pending",
                },
            )
        print(f"[observatory] vendor compatibility event={event} details={json.dumps(payload, sort_keys=True)}", flush=True)

    def patch_selector(self, module):
        if self.selector_class is not None:
            if self.selector_class is not module.NodeTypeDefinition:
                raise RuntimeError("Graph selector class was replaced during compatibility ownership")
            return
        path = Path(module.__file__).resolve()
        expected = self.root / self.manifest["selector_source"]
        if path != expected.resolve():
            raise RuntimeError(f"Graph selector came from an unexpected runtime: {path}")
        verified_source(self.root, self.manifest, self.manifest["selector_source"])
        cls = module.NodeTypeDefinition
        original = cls.test_to_use
        sources = {str((self.root / row["definition"]).resolve()): row for row in self.manifest["animation_nodes"]}

        def select(definition):
            source, _ = definition.user_files[module.FileType.OGN]
            row = sources.get(str(source.resolve())) if source is not None else None
            current = module.GenerationVersions(module.Compatibility.FullyCompatible)
            missing = any(definition.generated_versions[key] is None for key in current._versions)
            if row is None or not missing:
                return original(definition)
            for key in ("definition", "test", "template"):
                verified_source(self.root, self.manifest, row[key])
            return cached_animation_test(definition, module, self.emit)

        self.original_selector = original
        self.selector_class = cls
        self.selector_wrapper = select
        cls.test_to_use = select
        self.emit("animation_selector_installed", source=str(path), source_sha256=sha256(path))

    def preload_kit_libraries(self):
        if os.name != "posix" or not hasattr(os, "RTLD_NOLOAD"):
            raise RuntimeError("Pinned Hoops compatibility requires Linux RTLD_NOLOAD")
        paths = kit_library_paths(self.root, self.manifest, Path("/proc/self/maps").read_text())
        mode = os.RTLD_NOW | os.RTLD_GLOBAL | os.RTLD_NOLOAD
        handles = [ctypes.CDLL(str(path), mode=mode) for path in paths]
        self.handles.extend(handles)
        self.emit("hoops_kit_libraries_reused", paths=[str(path) for path in paths], new_libraries_loaded=False, standalone_wheel_layout_used=False)

    def close(self):
        if self.finder in sys.meta_path:
            sys.meta_path.remove(self.finder)
        if self.selector_class is not None and self.selector_class.test_to_use is self.selector_wrapper:
            self.selector_class.test_to_use = self.original_selector
        self.emit("closed")


class _Loader(importlib.abc.Loader):
    def __init__(self, original, owner, kind):
        self.original, self.owner, self.kind = original, owner, kind

    def create_module(self, spec):
        method = getattr(self.original, "create_module", None)
        return method(spec) if method else None

    def exec_module(self, module):
        if self.kind == "selector":
            self.original.exec_module(module)
            self.owner.patch_selector(module)
            return
        relative = self.owner.manifest["hoops_source"]
        if Path(module.__spec__.origin).resolve() != (self.owner.root / relative).resolve():
            raise RuntimeError("Hoops module resolved outside the verified runtime")
        data = verified_source(self.owner.root, self.owner.manifest, relative)
        module._observatory_preload_kit_libraries = self.owner.preload_kit_libraries
        exec(corrected_hoops_code(data, str(self.owner.root / relative)), module.__dict__)
        self.owner.emit("hoops_bindings_imported", source=str(self.owner.root / relative), source_sha256=hashlib.sha256(data).hexdigest())

    def __getattr__(self, name):
        return getattr(self.original, name)


class _Finder(importlib.abc.MetaPathFinder):
    def __init__(self, owner):
        self.owner = owner

    def find_spec(self, fullname, path=None, target=None):
        kinds = {self.owner.manifest["selector_module"]: "selector", self.owner.manifest["hoops_module"]: "hoops"}
        if fullname not in kinds:
            return None
        for finder in sys.meta_path:
            if finder is self:
                continue
            spec = finder.find_spec(fullname, path, target)
            if spec is not None:
                if spec.loader is None:
                    raise RuntimeError(f"Compatibility target has no Python loader: {fullname}")
                spec.loader = _Loader(spec.loader, self.owner, kinds[fullname])
                return spec
        raise ImportError(f"Pinned compatibility target cannot be resolved: {fullname}")


def install(isaac_root, receipt_directory):
    """Install before Animation Graph and Hoops startup; retain the returned owner until shutdown."""
    manifest = json.loads((package_root() / "config/observatory/vendor_compatibility.json").read_text())
    if "omni.anim.graph.core" in sys.modules or manifest["hoops_module"] in sys.modules:
        raise RuntimeError("Vendor compatibility must be installed before Animation Graph and Hoops startup")
    if any(isinstance(finder, _Finder) for finder in sys.meta_path):
        raise RuntimeError("Vendor compatibility is already installed")
    owner = Compatibility(isaac_root, receipt_directory, manifest)
    for relative in manifest["files"]:
        verified_source(owner.root, manifest, relative)
    owner.finder = _Finder(owner)
    owner.emit("verified", source_hashes=manifest["files"])
    try:
        loaded = sys.modules.get(manifest["selector_module"])
        if loaded is not None:
            owner.patch_selector(loaded)
        sys.meta_path.insert(0, owner.finder)
        owner.emit("installed")
    except BaseException:
        owner.close()
        raise
    return owner


def validate_receipt(receipt_directory, expected_pid=None):
    """Require complete adapter events while keeping import and feature acceptance distinct."""
    manifest = json.loads((package_root() / "config/observatory/vendor_compatibility.json").read_text())
    receipt = json.loads((Path(receipt_directory) / "vendor_compatibility.json").read_text())
    digest = hashlib.sha256(json.dumps(manifest, sort_keys=True).encode()).hexdigest()
    if receipt.get("schema") != "observatory-vendor-compatibility-receipt-v1" or receipt.get("manifest_sha256") != digest:
        raise RuntimeError("Vendor compatibility receipt does not match the current source manifest")
    if expected_pid is not None and receipt.get("pid") != expected_pid:
        raise RuntimeError("Vendor compatibility receipt belongs to another process")
    events = receipt["events"]
    names = [row["event"] for row in events]
    required = {"installed", "animation_selector_installed", "hoops_kit_libraries_reused", "hoops_bindings_imported"}
    missing = required - set(names)
    nodes = {Path(row["definition"]).stem for row in manifest["animation_nodes"]}
    selected = {row["node"] for row in events if row["event"] == "animation_test_selected"}
    if missing or nodes - selected or "closed" in names:
        raise RuntimeError(
            f"Vendor compatibility startup incomplete: events={sorted(missing)} animation_nodes={sorted(nodes - selected)} closed={'closed' in names}"
        )
    return {
        "status": "adapter_events_complete",
        "pid": receipt["pid"],
        "selected_nodes": sorted(nodes),
        "manifest_sha256": digest,
        "qualification": "Receipt events prove adapter activity; use validate_startup inside the same native process to verify imports and node registration.",
    }


def validate_startup(receipt_directory):
    """Verify native test imports, bindings and registered nodes without evaluating or converting scenes."""
    result = validate_receipt(receipt_directory, expected_pid=os.getpid())
    receipt = json.loads((Path(receipt_directory) / "vendor_compatibility.json").read_text())
    selected = {row["node"]: row for row in receipt["events"] if row["event"] == "animation_test_selected"}
    imported = []
    expected = set()
    for name in result["selected_nodes"]:
        row = selected[name]
        module_name = f"omni.anim.graph.core.ogn.tests.Test{name}"
        module = sys.modules.get(module_name)
        if (
            module is None
            or not hasattr(module, "TestOgn")
            or Path(module.__file__).resolve() != Path(row["test"]).resolve()
            or sha256(module.__file__) != row["test_sha256"]
        ):
            raise RuntimeError(f"Animation Graph generated test is not imported from its selected source: {module_name}")
        expected.update(key for key in json.loads(Path(row["source"]).read_text()) if not key.startswith("$"))
        imported.append(module_name)
    core = sys.modules.get("omni.graph.core")
    registered = set(core.get_registered_nodes()) if core is not None else set()
    if expected - registered:
        raise RuntimeError(f"Animation Graph native nodes missing after startup: {sorted(expected - registered)}")
    binding = sys.modules.get("omni.converter.hoops._omni_converter_hoops")
    if binding is None:
        raise RuntimeError("Hoops native binding is not loaded")
    return {
        **result,
        "status": "startup_imports_verified",
        "test_modules": imported,
        "registered_nodes": sorted(expected),
        "hoops_binding": getattr(binding, "__file__", None),
        "qualification": "Native imports and registration only; graph evaluation and CAD conversion are separate acceptance tests.",
    }
