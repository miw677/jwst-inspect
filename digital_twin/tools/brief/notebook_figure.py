"""Extract one figure from an executed proof notebook by the comment that opens its cell, with a sidecar naming the notebook, cell and digests."""

from __future__ import annotations

import argparse
import base64
import hashlib
import json
from pathlib import Path


def sha256(path: Path) -> str:
    """The sha256 of a file."""
    return hashlib.sha256(path.read_bytes()).hexdigest()


def figure(notebook: Path, comment: str, index: int) -> tuple[int, bytes]:
    """The cell number and PNG bytes of the index-th figure in the cell whose first comment line contains the text."""
    cells = json.loads(notebook.read_text())["cells"]
    for number, cell in enumerate(cells):
        if cell["cell_type"] != "code":
            continue
        lines = [line for line in "".join(cell["source"]).splitlines() if line.startswith("#")]
        if not lines or comment not in lines[0]:
            continue
        images = [output["data"]["image/png"] for output in cell.get("outputs", []) if "image/png" in output.get("data", {})]
        if index >= len(images):
            raise SystemExit(f"cell {number} holds {len(images)} figures; index {index} requested")
        return number, base64.b64decode(images[index])
    raise SystemExit(f"no code cell in {notebook} opens with a comment containing {comment!r}")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--notebook", type=Path, required=True)
    parser.add_argument("--comment", required=True, help="text in the first comment line of the cell")
    parser.add_argument("--index", type=int, default=0, help="figure within the cell")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    print(f"[NBFIG] start notebook={args.notebook} comment={args.comment!r} index={args.index}", flush=True)
    number, data = figure(args.notebook, args.comment, args.index)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    tmp = args.out.with_suffix(".tmp.png")
    tmp.write_bytes(data)
    tmp.replace(args.out)
    sidecar = {
        "schema": "jwst-brief-notebook-figure-v1",
        "notebook": str(args.notebook),
        "notebook_sha256": sha256(args.notebook),
        "cell": number,
        "comment": args.comment,
        "index": args.index,
        "figure": args.out.name,
        "figure_sha256": sha256(args.out),
        "bytes": len(data),
    }
    args.out.with_suffix(".sidecar.json").write_text(json.dumps(sidecar, indent=2) + "\n")
    print(f"[NBFIG] wrote {args.out} cell={number} bytes={len(data)} sha={sidecar['figure_sha256'][:12]}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
