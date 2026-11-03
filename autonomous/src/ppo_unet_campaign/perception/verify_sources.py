"""Check that the vendored historical algorithms retain their exact executed bytes."""
import hashlib
import json
from pathlib import Path

from bundle_tools import contained_file


def main() -> None:
    root = Path(__file__).resolve().parent
    catalog = json.loads((root / "SOURCE-CATALOG.json").read_text(encoding="utf-8"))
    if catalog["schema"] != "ppo-unet-source-catalog-v1":
        raise ValueError("Unexpected source catalog")
    paths = [row["path"] for row in catalog["files"]]
    if len(paths) != len(set(paths)):
        raise ValueError("Duplicate source inventory path")
    for row in catalog["files"]:
        path = contained_file(root, {"path": row["path"], "sha256": row["sha256"]})
        if not row["byte_preserved"] or path.stat().st_size != row["bytes"]:
            raise ValueError(f"Changed historical source: {row['path']}")
    print(json.dumps({"frozen_files": len(paths), "all_source_bytes_match": True,
                      "catalog_sha256": hashlib.sha256((root / "SOURCE-CATALOG.json").read_bytes()).hexdigest(),
                      "training_rendering_inference_performed": False}))


if __name__ == "__main__":
    main()
