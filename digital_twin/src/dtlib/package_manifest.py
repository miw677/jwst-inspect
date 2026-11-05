"""Build and atomically write exact release-package manifests."""

from __future__ import annotations

import csv
from pathlib import Path
from typing import Any

from . import acceptance, run

FIELDS = ("path", "role", "bytes", "sha256", "source", "license", "retrieved_at_utc", "intended_use")


def build_rows(
    root: Path,
    manifest: Path,
    provenance: dict[str, Any],
    *,
    produced_by_run: str,
    created_at_utc: str,
) -> list[dict[str, Any]]:
    """Enumerate every package file except the designated manifest."""
    rows = []
    for path in sorted(root.rglob("*")):
        if not path.is_file() or path == manifest:
            continue
        relative = path.relative_to(root)
        role = relative.parts[0] if len(relative.parts) > 1 else "root"
        rows.append(
            {
                "path": str(relative),
                "role": role,
                "bytes": path.stat().st_size,
                "sha256": run.sha256_file(path),
                **acceptance.provenance_row(
                    role,
                    provenance,
                    produced_by_run=produced_by_run,
                    created_at_utc=created_at_utc,
                ),
            }
        )
    return rows


def write_rows(path: Path, rows: list[dict[str, Any]]) -> Path:
    """Write one exact-schema manifest atomically."""
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(FIELDS))
        writer.writeheader()
        writer.writerows(rows)
    temporary.replace(path)
    return path
