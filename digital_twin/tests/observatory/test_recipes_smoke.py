"""Bounded smoke test: every retained recipe, validator and native diagnostic compiles, and every guarded module imports in its lane."""

import importlib
import importlib.util
import sys
import unittest
from pathlib import Path

PACKAGE = Path(__file__).resolve().parents[2]
DATA = PACKAGE / "src/observatory/cli/data"
VALIDATE = PACKAGE / "src/observatory/cli/validate"
NATIVE = PACKAGE / "src/observatory/native"

# internal roots whose absence is a defect; any other missing root is a lane-owned dependency, reported with its name and never silently passed
INTERNAL_ROOTS = {"observatory", "dtlib"}


def module_paths(directory):
    return sorted(path for path in directory.glob("*.py") if path.name != "__init__.py")


def load_script_module(path, extra_path):
    # validators import siblings by bare name the way the tools wrappers run them
    inserted = str(extra_path) not in sys.path
    if inserted:
        sys.path.insert(0, str(extra_path))
    try:
        spec = importlib.util.spec_from_file_location(f"smoke_{path.stem}", path)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        return module
    finally:
        if inserted:
            sys.path.remove(str(extra_path))


class RecipeSmokeTests(unittest.TestCase):
    def check(self, path, loader):
        """Compile every module; import only a guarded one, whose import runs no work; name a missing lane dependency."""
        source = path.read_text()
        compile(source, str(path), "exec")
        if "__main__" not in source:
            return "compiled"
        try:
            module = loader()
        except ModuleNotFoundError as exc:
            root = (exc.name or "").split(".")[0]
            if root and root not in INTERNAL_ROOTS:
                return f"deferred:{root}"
            raise
        self.assertTrue(hasattr(module, "main") or "argparse" in source, path.name)
        return "imported"

    def census(self, directory, loader_for):
        paths = module_paths(directory)
        self.assertGreater(len(paths), 0)
        outcomes = {}
        for path in paths:
            with self.subTest(module=path.stem):
                outcomes.setdefault(self.check(path, loader_for(path)), []).append(path.stem)
        print(f"{directory.name}: {sorted((kind, len(names)) for kind, names in outcomes.items())} of {len(paths)}")
        return outcomes

    def test_data_recipes_compile_and_guarded_ones_import(self):
        outcomes = self.census(DATA, lambda path: lambda: importlib.import_module(f"observatory.cli.data.{path.stem}"))
        self.assertGreater(len(outcomes.get("imported", [])), 0)

    def test_transfer_attitude_imports_and_declares_an_entry(self):
        outcome = self.check(PACKAGE / "src/observatory/transfer_attitude.py", lambda: importlib.import_module("observatory.transfer_attitude"))
        print(f"transfer_attitude: {outcome}")

    def test_validators_compile_and_guarded_ones_import(self):
        outcomes = self.census(VALIDATE, lambda path: lambda: load_script_module(path, VALIDATE))
        self.assertGreater(len(outcomes.get("imported", [])), 0)

    def test_native_diagnostics_compile(self):
        # native diagnostics are Kit script-editor payloads with top-level bodies; compiling proves syntax without running Kit work
        outcomes = self.census(NATIVE, lambda path: lambda: None)
        self.assertEqual(sorted(outcomes), ["compiled"])


if __name__ == "__main__":
    unittest.main()
