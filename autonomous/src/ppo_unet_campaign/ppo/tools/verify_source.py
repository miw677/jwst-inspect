"""Check source integrity and syntax without importing simulation or ML packages."""
from __future__ import annotations

import ast
import hashlib
import json
from pathlib import Path


def main() -> None:
    root = Path(__file__).resolve().parents[1]
    manifest = json.loads((root / "SOURCE_MAP.json").read_text(encoding="utf-8"))
    checked = 0
    python_count = 0
    for row in manifest["files"]:
        path = (root / row["path"]).resolve()
        if not path.is_relative_to(root) or not path.is_file():
            raise ValueError(f"Missing or unsafe source path: {row['path']}")
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        if digest != row["sha256"] or path.stat().st_size != row["bytes"]:
            raise ValueError(f"Source bytes changed: {row['path']}")
        if path.suffix == ".py":
            ast.parse(path.read_text(encoding="utf-8-sig"), filename=row["path"])
            python_count += 1
        checked += 1
    print(json.dumps({"source_hashes_verified": checked, "Python_files_parsed": python_count,
                      "models_imported": False, "simulation_or_network_executed": False}))


if __name__ == "__main__":
    main()
