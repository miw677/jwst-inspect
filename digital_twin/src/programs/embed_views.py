"""Image embeddings for the render regression suite: the pooled feature vector of a pinned ResNet-50 for every listed view, computed on the granted device, with one ledger record per batch.

Runs in the torch environment inside the allocation. The weights load from a local file whose sha256 is checked against the pin before any image is embedded; nothing is downloaded.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

LEDGER_SCHEMA = "render-regression-embedding-ledger-v1"
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 22), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True, help="JSON list of {key, path} naming each view's rgb .npy")
    parser.add_argument("--weights", type=Path, required=True, help="local ResNet-50 state dict")
    parser.add_argument("--weights-sha256", required=True, help="pinned digest of the weights file")
    parser.add_argument("--short-side", type=int, required=True, help="short side in pixels the frame is resized to before the network")
    parser.add_argument("--batch", type=int, required=True, help="views per forward pass")
    parser.add_argument("--precision", choices=("fp32", "tf32"), default="fp32", help="fp32 turns off TF32 for convolutions and matmuls; tf32 leaves the build's defaults")
    parser.add_argument("--out", type=Path, required=True, help="npz of keys and embeddings")
    parser.add_argument("--ledger", type=Path, required=True, help="jsonl ledger, one record per batch")
    parser.add_argument("--region-mask", type=Path, default=None, help="boolean .npy of the frame size; pixels outside it are filled with the normalisation mean, so they reach the network as zero")
    parser.add_argument("--crop", default="", help="x0,y0,x1,y1 window applied to every frame (and the mask) before the resize; empty keeps the frame")
    args = parser.parse_args(argv)

    import torch
    import torch.nn.functional as F
    import torchvision

    started = time.perf_counter()
    digest = sha256_file(args.weights)
    if digest != args.weights_sha256:
        raise SystemExit(f"weights {args.weights} sha256 {digest} does not match the pin {args.weights_sha256}")
    if not torch.cuda.is_available():
        raise SystemExit("no CUDA device is visible to the embedding step; it runs inside the allocation")
    device = torch.device("cuda")
    if args.precision == "fp32":
        torch.backends.cudnn.allow_tf32 = False
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.set_float32_matmul_precision("highest")
    precision = {"requested": args.precision, "cudnn_allow_tf32": bool(torch.backends.cudnn.allow_tf32), "matmul_allow_tf32": bool(torch.backends.cuda.matmul.allow_tf32), "float32_matmul_precision": torch.get_float32_matmul_precision()}
    torch.manual_seed(int(os.environ.get("DT_SEED", "50")))
    model = torchvision.models.resnet50(weights=None)
    model.load_state_dict(torch.load(args.weights, map_location="cpu", weights_only=True))
    model.fc = torch.nn.Identity()
    model.eval().to(device)
    mean = torch.tensor(IMAGENET_MEAN, device=device).view(1, 3, 1, 1)
    std = torch.tensor(IMAGENET_STD, device=device).view(1, 3, 1, 1)
    entries = json.loads(args.manifest.read_text(encoding="utf-8"))
    crop = tuple(int(v) for v in args.crop.split(",")) if args.crop else None
    if crop is not None and (len(crop) != 4 or crop[2] <= crop[0] or crop[3] <= crop[1]):
        raise SystemExit(f"crop {args.crop} is not x0,y0,x1,y1 with x1>x0 and y1>y0")
    region = None
    region_record = {"mask": None, "mask_sha256": None, "crop": list(crop) if crop else None}
    if args.region_mask is not None:
        region_host = np.load(args.region_mask)
        if region_host.dtype != bool or region_host.ndim != 2:
            raise SystemExit(f"region mask {args.region_mask} is {region_host.dtype} with {region_host.ndim} dims; a 2-D boolean array is required")
        region = torch.from_numpy(region_host).to(device)
        region_record.update(mask=str(args.region_mask), mask_sha256=sha256_file(args.region_mask), mask_shape=list(region_host.shape), mask_fraction=float(region_host.mean()))
    print(f"[EMBED start] views={len(entries)} weights={args.weights.name} sha256={digest[:16]} short_side={args.short_side} batch={args.batch} precision={precision} torch={torch.__version__} torchvision={torchvision.__version__} device={torch.cuda.get_device_name(0)} region_mask={region_record['mask_sha256'][:16] if region is not None else 'none'} crop={crop or 'none'}", flush=True)
    keys, vectors = [], []
    args.ledger.parent.mkdir(parents=True, exist_ok=True)
    with args.ledger.open("a", encoding="utf-8") as ledger:
        for start in range(0, len(entries), args.batch):
            batch = entries[start : start + args.batch]
            t0 = time.perf_counter()
            tensors, inputs = [], []
            for entry in batch:
                path = Path(entry["path"])
                frame = np.load(path)
                rgb = frame[..., :3].astype(np.float32)
                if frame.shape[-1] == 4:
                    # premultiply alpha onto black, as the pixel metrics do
                    rgb = np.clip(np.rint(rgb * (frame[..., 3:4].astype(np.float32) / 255.0)), 0, 255)
                image = torch.from_numpy(rgb / 255.0).permute(2, 0, 1).unsqueeze(0).to(device)
                if region is not None:
                    if tuple(region.shape) != tuple(image.shape[-2:]):
                        raise SystemExit(f"region mask {tuple(region.shape)} does not match frame {tuple(image.shape[-2:])} of {path}")
                    image = torch.where(region, image, mean.to(image.dtype))
                if crop is not None:
                    image = image[..., crop[1] : crop[3], crop[0] : crop[2]]
                h, w = image.shape[-2:]
                scale = args.short_side / min(h, w)
                image = F.interpolate(image, size=(round(h * scale), round(w * scale)), mode="bilinear", align_corners=False, antialias=True)
                tensors.append((image - mean) / std)
                inputs.append({"key": entry["key"], "path": str(path), "sha256": sha256_file(path), "shape": list(frame.shape)})
            with torch.inference_mode():
                features = torch.cat([model(t) for t in tensors], dim=0).double().cpu().numpy()
            keys.extend(e["key"] for e in batch)
            vectors.append(features)
            record = {
                "schema": LEDGER_SCHEMA,
                "endpoint": "local torchvision.models.resnet50 forward",
                "model": "resnet50",
                "weights": str(args.weights),
                "weights_sha256": digest,
                "parameters": {"short_side": args.short_side, "batch": len(batch), "precision": precision, "normalisation": {"mean": IMAGENET_MEAN, "std": IMAGENET_STD}, "interpolation": "bilinear antialias", "head": "identity after global average pool", "region": region_record},
                "inputs": inputs,
                "outputs": {"dimensions": int(features.shape[1]), "norms": [float(np.linalg.norm(v)) for v in features]},
                "device": torch.cuda.get_device_name(0),
                "torch": torch.__version__,
                "torchvision": torchvision.__version__,
                "elapsed_s": round(time.perf_counter() - t0, 4),
            }
            ledger.write(json.dumps(record) + "\n")
            print(f"[EMBED batch] views={start + len(batch)}/{len(entries)} dims={features.shape[1]} elapsed_s={record['elapsed_s']}", flush=True)
    embeddings = np.concatenate(vectors, axis=0) if vectors else np.zeros((0, 2048))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    temporary = args.out.with_name(args.out.stem + ".tmp.npz")
    np.savez(temporary, keys=np.array(keys), embeddings=embeddings)
    temporary.replace(args.out)
    print(f"[EMBED done] views={len(keys)} out={args.out} ledger={args.ledger} peak_mib={torch.cuda.max_memory_allocated() / 2**20:.0f} elapsed_s={time.perf_counter() - started:.1f}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
