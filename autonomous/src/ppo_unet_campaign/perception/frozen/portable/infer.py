"""Infer native-resolution class IDs with an explicitly hash-pinned release manifest."""
import argparse
import json
from pathlib import Path

from inference import Segmenter, sha


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--manifest-sha256", required=True)
    parser.add_argument("--image", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    segmenter = Segmenter(args.manifest, args.manifest_sha256, args.device)
    import numpy as np
    from PIL import Image
    with Image.open(args.image) as image:
        rgb = np.array(image.convert("RGB"), copy=True)
    result = segmenter.observe(rgb)
    args.output.mkdir(parents=True)
    target = args.output / "component_ids.png"
    Image.fromarray(result.pop("ids")).save(target)
    result.update(input_sha256=sha(args.image), output={"path": target.name, "sha256": sha(target)})
    (args.output / "observation.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result), flush=True)


if __name__ == "__main__":
    main()
