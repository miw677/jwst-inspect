"""The viewpoint policy's image features of Christian's 192 views: each segmenter's (and the labels' own) mask features.

For each of his views (poses_atlas192.jsonl from make_poses.py, his atlas order), the image render_set.py wrote
(frames/atlas<k>/<IMAGE>) is segmented by every given checkpoint as in flight (G2_benchmark Segmenter, full native
frame), and atlas.mask_features (the policy's single feature owner) turns each mask into 24 numbers: the share of the
frame and the image centroid of each of the 8 families. "truth" adds the features of the render's own labels
(component_ids.png): the perfect-segmentation reference. Writes an npz with features__<name>__<variant> (192, 24)
for cnav_policy.py, merging into an existing file so several variants (raster, pt) and models share one.
With --dr CONFIG --draw K the models read draw K of a training run's photometric randomization of each image instead
(cnav_dr.py: our DR images, as the policy's randomized training variants; the labels, so "truth", are unchanged), and
the npz records the draw under dr__<variant>.

Usage (jwst-base python; PYTHONPATH: a checkout's autonomous/src/jwst_code with the viewpoint policy, and this folder):
  python cnav_features.py POSES_ATLAS192 FRAMES OUT.npz NAME=CHECKPOINT ... --variant raster [--image rgb_raster.png]
         [--truth] [--device cuda] [--dr RUN_CONFIG.json --draw K [--dr-seed 50] [--examples DIR]]
"""
import argparse
import json
import os
from pathlib import Path

import numpy as np
from PIL import Image


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("poses", type=Path)
    parser.add_argument("frames", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("models", nargs="*", help="NAME=CHECKPOINT")
    parser.add_argument("--variant", required=True)
    parser.add_argument("--image", default="rgb_raster.png")
    parser.add_argument("--truth", action="store_true", help="add the labels' own features as model 'truth'")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--dr", type=Path, metavar="CONFIG",
                        help="a G2_benchmark run's config.json: segment draw --draw of its photometric randomization "
                             "of each image (cnav_dr.py) instead of the image itself")
    parser.add_argument("--draw", type=int, default=0, help="which draw of the randomization (with --dr)")
    parser.add_argument("--dr-seed", type=int, default=50, help="the randomization's seed (with --dr)")
    parser.add_argument("--examples", type=Path, help="with --dr: write the first 3 views' randomized images here")
    args = parser.parse_args()
    import torch
    from autonomous.viewpoint_policy.atlas import CLASSES, mask_features
    from G2_benchmark.dataset.images import decode_rgb
    from G2_benchmark.models.infer import Segmenter, require_device

    if args.device == "cpu" and os.environ.get("SLURM_CPUS_PER_TASK"):
        torch.set_num_threads(int(os.environ["SLURM_CPUS_PER_TASK"]))
    rows = [json.loads(line) for line in open(args.poses, encoding="utf-8")]
    views = [row["view_id"] for row in rows]
    if [row["atlas_view"] for row in rows] != list(range(len(rows))):
        raise SystemExit("poses are not in his atlas order")
    # Our scorer ids: family k of CLASSES is id k (1..8); every other id (background, inspector, 255) is no family.
    out = dict(np.load(args.out)) if args.out.exists() else {}
    if args.truth:
        feats = []
        for view in views:
            labels = json.loads((args.frames / view / "component_labels.json").read_text(encoding="utf-8"))
            ids = np.asarray(Image.open(args.frames / view / "component_ids.png"))
            mapped = np.zeros(ids.shape, dtype=np.uint8)
            for k, name in enumerate(CLASSES, start=1):
                mapped[ids == labels["class_ids"][name]] = k
            feats.append(mask_features(mapped))
        out[f"features__truth__{args.variant}"] = np.stack(feats)
        print(f"truth/{args.variant}: {len(feats)} views", flush=True)
    device = require_device(args.device)
    randomizer = None
    if args.dr is not None:
        from cnav_dr import Randomizer, family_ids
        randomizer = Randomizer(args.dr, seed=args.dr_seed)
        if args.examples:
            args.examples.mkdir(parents=True, exist_ok=True)
    elif args.examples:
        raise SystemExit("--examples needs --dr")

    def image(v: int, view: str) -> np.ndarray:
        rgb = decode_rgb(args.frames / view / args.image)
        if randomizer is None:
            return rgb
        rgb = randomizer.randomize(rgb, family_ids(args.frames / view), args.draw, v)
        if args.examples and v < 3:
            Image.fromarray(rgb).save(args.examples / f"{view}_{args.variant}.png")
        return rgb

    segmenters = {}
    for spec in args.models:
        name, path = spec.split("=", 1)
        segmenter = Segmenter.from_checkpoint(path, device)
        to_scorer = np.zeros(256, dtype=np.uint8)
        for k, family in enumerate(CLASSES, start=1):
            to_scorer[segmenter.names.index(family)] = k
        segmenters[name] = (segmenter, to_scorer, path)
    feats = {name: [] for name in segmenters}
    if segmenters:                       # every model reads the same image of each view (one randomization draw)
        for v, view in enumerate(views):
            rgb = image(v, view)
            for name, (segmenter, to_scorer, _) in segmenters.items():
                feats[name].append(mask_features(to_scorer[segmenter(rgb)["mask"]]))
    for name, (_, _, path) in segmenters.items():
        out[f"features__{name}__{args.variant}"] = np.stack(feats[name])
        print(f"{name}/{args.variant}: {len(feats[name])} views from {path}", flush=True)
    if randomizer is not None:
        record = {**randomizer.record(), "draw": args.draw, "variant": args.variant, "image": args.image,
                  "frames": str(args.frames)}
        out[f"dr__{args.variant}"] = np.frombuffer(json.dumps(record).encode(), dtype=np.uint8)
        if args.examples:
            (args.examples / f"{args.variant}.json").write_text(json.dumps(record, indent=1), encoding="utf-8")
    tmp = args.out.with_name(args.out.name + ".tmp.npz")
    np.savez(tmp, **out)
    os.replace(tmp, args.out)
    print("wrote", args.out, sorted(out), flush=True)


if __name__ == "__main__":
    main()
