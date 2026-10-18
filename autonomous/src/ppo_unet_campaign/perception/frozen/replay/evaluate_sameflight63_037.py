"""Score a frozen U-net checkpoint on paired native-resolution development RGB/GT."""
import argparse
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import sys
import time


def sha(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def load_file(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def persist(path, value):
    pending = path.with_suffix(path.suffix + ".pending")
    pending.write_text(json.dumps(value, indent=2, allow_nan=False), encoding="utf-8")
    pending.replace(path)


def bound_file(root, record):
    path = (root / record["path"]).resolve()
    path.relative_to(root.resolve())
    if sha(path) != record["sha256"]:
        raise ValueError(f"Input hash mismatch: {path.name}")
    return path


def paired_gaps(rt, pt, classes):
    def difference(a, b):
        return a - b if a is not None and b is not None else None
    return {"mIoU_core": difference(rt["mIoU_core"], pt["mIoU_core"]),
            "mIoU_all": difference(rt["mIoU_all"], pt["mIoU_all"]),
            "per_class_IoU": {name: difference(rt["per_class"].get(name, {}).get("IoU"), pt["per_class"].get(name, {}).get("IoU")) for name in classes}}


def main():
    parser = argparse.ArgumentParser()
    for key in ("pairs", "trainer", "metrics", "contract", "checkpoint", "output"):
        parser.add_argument("--" + key, type=Path, required=True)
    parser.add_argument("--checkpoint-sha256", required=True)
    parser.add_argument("--img-w", type=int, default=int(os.getenv("PAIR_MODEL_IMG_W", "1920")))
    parser.add_argument("--img-h", type=int, default=int(os.getenv("PAIR_MODEL_IMG_H", "1080")))
    parser.add_argument("--model-env", action="append", default=[], metavar="KEY=VALUE")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--evaluation-gate", type=Path, required=True)
    parser.add_argument("--evaluation-gate-sha256", required=True)
    parser.add_argument("--model-id", required=True)
    args = parser.parse_args()
    from case_eval_gate_sameflight037 import verify
    verify(args, "score")
    if args.output.exists():
        raise FileExistsError(args.output)
    if sha(args.checkpoint) != args.checkpoint_sha256:
        raise ValueError("Checkpoint differs from the selected frozen checkpoint")
    paired = json.loads(args.pairs.read_text())
    if not paired.get("completed") or paired.get("dataset_role") != "descriptive_same_flight":
        raise ValueError("A completed explicitly descriptive showcase paired-render manifest is required")
    if args.img_w % 8 or args.img_h % 8:
        raise ValueError("U-net input dimensions must be divisible by eight")
    args.output.mkdir(parents=True)
    root = args.pairs.resolve().parent
    configured = dict(DATASET=str(args.output.resolve()), OUT=str(args.output.resolve()), SPLITS="", B3_MANIFEST="",
                      CONTRACT_PATH=str(args.contract.resolve()), TAXONOMY="group2", DATASET_LAYOUT="factory",
                      MODEL="unet", MLFLOW_ENABLED="0", RESUME="0", IMG_W=str(args.img_w), IMG_H=str(args.img_h),
                      AMP="off", TF32="0", CUDNN_BENCHMARK="0", CHANNELS_LAST="0", DEV_ONLY="1")
    for assignment in args.model_env:
        key, value = assignment.split("=", 1)
        if key in configured:
            raise ValueError(f"Model environment cannot override evaluator contract field {key}")
        configured[key] = value
    for key in ("UNET_NORM", "UNET_GROUPS", "GN_GROUPS", "NORM", "EMA_DECAY", "EMA_ENABLED"):
        os.environ.pop(key, None)
    os.environ.update(configured)
    sys.path.insert(0, str(args.trainer.resolve().parent))
    M = load_file("metrics", args.metrics)
    PB = load_file("paired_eval_perception_baseline", args.trainer)
    import numpy as np
    import torch
    from PIL import Image, __version__ as pillow_version
    import torch.nn.functional as F

    if args.device != "cuda" or not torch.cuda.is_available():
        raise RuntimeError("Campaign image/tensor evaluation requires an owned CUDA GPU allocation")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    net = PB.UNet(PB.NUM_CLASSES).float()
    weights = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    if not isinstance(weights, dict) or not all(isinstance(value, torch.Tensor) for value in weights.values()):
        raise ValueError("Expected inference-compatible raw state_dict, not resume/optimizer checkpoint")
    net.load_state_dict(weights, strict=True)
    net.to(args.device).eval()
    del weights
    classes = dict(PB.NAME2ID)
    id2name = {value: name for name, value in classes.items()}
    if sorted(id2name) != list(range(PB.NUM_CLASSES)) or classes.get("background") != 0:
        raise ValueError("Model class table must be contiguous with background ID zero")
    receipt = {"schema": "unet-frozen-flight-paired-evaluation-v1", "completed": False,
               "dataset_role": "descriptive_same_flight", "metric": paired["metric"], "arms": paired["arms"],
               "paired_manifest_sha256": sha(args.pairs), "pose_manifest_sha256": paired["pose_manifest_sha256"],
               "checkpoint_sha256": sha(args.checkpoint), "trainer_sha256": sha(args.trainer),
               "metrics_sha256": sha(args.metrics), "contract_sha256": sha(args.contract), "script_sha256": sha(__file__),
               "preprocessing": {"input": [args.img_w, args.img_h], "RGB": "PIL.convert RGB, PIL.resize default matching trainer SegDS, float32 /255, CHW",
                                 "logits": "float32, bilinear to native GT dimensions, align_corners=False, then argmax",
                                 "GT": "native uint8 family IDs remapped by family NAME; never resized", "AMP": False, "TF32": False},
               "classes": classes, "core_classes": list(PB.CORE_CLASSES),
               "scoring_policy": "Canonical shared metrics.summarize; background excluded from means; union-zero classes omitted; zero-GT-support false-positive classes score zero; GT ignore255 excluded",
               "independence": "One prospectively qualified chosen video trace; descriptive replay, not independent adaptation selection; repeats excluded; no population confidence interval",
               "model_environment": {key: value for key, value in configured.items() if key not in ("DATASET", "OUT", "CONTRACT_PATH")},
               "normalization_modules": {name: type(module).__name__ for name, module in net.named_modules() if isinstance(module, (torch.nn.BatchNorm2d, torch.nn.GroupNorm))},
               "runtime": {"torch": torch.__version__, "numpy": np.__version__, "Pillow": pillow_version,
                           "GPU": torch.cuda.get_device_name(), "CUDA": torch.version.cuda}, "frames": []}
    persist(args.output / "paired-evaluation.json", receipt)
    totals = {arm: M.Confusion(PB.NUM_CLASSES) for arm in ("rt", "pt")}
    started = time.monotonic()
    try:
        with torch.no_grad():
            for frame in paired["frames"]:
                frame_started = time.monotonic()
                gt_meta = frame["shared_GT"]
                label_path = bound_file(root, gt_meta["files"]["component_labels"])
                target_path = bound_file(root, gt_meta["files"]["component_gt"])
                labels = json.loads(label_path.read_text())
                source_ids = labels["class_ids"]
                if labels["ignore_id"] != 255 or not set(source_ids).issubset(classes):
                    raise ValueError("GT/model family vocabulary mismatch; explicit reviewed remapping required")
                target_image = np.asarray(Image.open(target_path))
                if target_image.dtype != np.uint8 or target_image.ndim != 2:
                    raise ValueError("Expected native uint8 family-ID target")
                target_raw = torch.as_tensor(np.array(target_image, copy=True), device=args.device, dtype=torch.long)
                target = torch.full_like(target_raw, 255)
                for name, source_id in source_ids.items():
                    target[target_raw == source_id] = classes[name]
                known = (target_raw == 255)
                for source_id in source_ids.values():
                    known |= target_raw == source_id
                if not bool(known.all()):
                    raise ValueError("GT contains unknown numeric family IDs")
                valid = target != 255
                row = {"pair_id": frame["pair_id"], "capture_index": frame["capture_index"], "repetition": frame["repetition"],
                       "primary": frame["repetition"] == 0, "source_GT_sha256": gt_meta["files"]["component_gt"]["sha256"],
                       "valid_pixels": int(valid.sum()), "ignore_pixels": int((~valid).sum()), "arms": {}}
                folder = args.output / f"capture_{frame['capture_index']:06d}_repeat{frame['repetition']}"
                folder.mkdir()
                for arm in ("rt", "pt"):
                    arm_meta = frame["arms"][arm]
                    image_path = bound_file(root, {"path": arm_meta["rgb"], "sha256": arm_meta["rgb_sha256"]})
                    with Image.open(image_path) as source_image:
                        native_size = source_image.size
                        image = source_image.convert("RGB")
                        if image.size != (args.img_w, args.img_h):
                            image = image.resize((args.img_w, args.img_h))
                        x = torch.from_numpy(np.array(image, dtype=np.float32) / 255.0).permute(2, 0, 1)[None].to(args.device)
                    if native_size != (target.shape[1], target.shape[0]):
                        raise ValueError("Native RGB and shared GT dimensions differ")
                    logits = net(x).float()
                    if tuple(logits.shape[-2:]) != tuple(target.shape):
                        logits = F.interpolate(logits, size=tuple(target.shape), mode="bilinear", align_corners=False)
                    pred = logits.argmax(1)[0]
                    counts = torch.bincount(target[valid] * PB.NUM_CLASSES + pred[valid], minlength=PB.NUM_CLASSES ** 2)
                    conf = M.Confusion(PB.NUM_CLASSES)
                    conf.m = counts.reshape(PB.NUM_CLASSES, PB.NUM_CLASSES).cpu().tolist()
                    summary = M.summarize(conf, id2name, PB.CORE_CLASSES)
                    prediction = folder / f"prediction_{arm}.png"
                    Image.fromarray(pred.to(torch.uint8).cpu().numpy()).save(prediction)
                    row["arms"][arm] = {"input_sha256": arm_meta["rgb_sha256"], "confusion_truth_rows_prediction_columns": conf.m,
                        "summary": summary, "support_px_all_classes": {name: conf.support(cid) for name, cid in classes.items()},
                        "prediction": prediction.relative_to(args.output).as_posix(), "prediction_sha256": sha(prediction)}
                    if row["primary"]:
                        totals[arm].merge(conf)
                    del x, logits, pred, counts
                rt, pt = (row["arms"][arm]["summary"] for arm in ("rt", "pt"))
                row["paired_delta_mIoU_core_rt_minus_pt"] = rt["mIoU_core"] - pt["mIoU_core"] if rt["mIoU_core"] is not None and pt["mIoU_core"] is not None else None
                row["paired_gaps_rt_minus_pt"] = paired_gaps(rt, pt, classes)
                row["core_classes_scored_equal"] = rt["core_classes_missing"] == pt["core_classes_missing"]
                row["wall_s"] = time.monotonic() - frame_started
                persist(folder / "scores.json", row)
                receipt["frames"].append(row)
                receipt["wall_s"] = time.monotonic() - started
                persist(args.output / "paired-evaluation.json", receipt)
                print(json.dumps({"phase": "paired_inference_complete", "pair_id": row["pair_id"], "repeat": row["repetition"],
                                  "frames_done": len(receipt["frames"]), "frames_total": len(paired["frames"]), "wall_s": receipt["wall_s"]}), flush=True)
        pooled = {arm: M.summarize(totals[arm], id2name, PB.CORE_CLASSES) for arm in totals}
        receipt.update(completed=True, pooled=pooled,
                       pooled_confusion={arm: totals[arm].m for arm in totals},
                       pooled_support_px={arm: {name: totals[arm].support(cid) for name, cid in classes.items()} for arm in totals},
                       primary_pair_count=sum(row["primary"] for row in receipt["frames"]),
                       pooled_gap_mIoU_core=pooled["rt"]["mIoU_core"] - pooled["pt"]["mIoU_core"] if pooled["rt"]["mIoU_core"] is not None and pooled["pt"]["mIoU_core"] is not None else None,
                       pooled_core_classes_scored_equal=pooled["rt"]["core_classes_missing"] == pooled["pt"]["core_classes_missing"],
                       pooled_gaps_rt_minus_pt=paired_gaps(pooled["rt"], pooled["pt"], classes),
                       wall_s=time.monotonic() - started, peak_cuda_allocated_bytes=torch.cuda.max_memory_allocated())
        primary = {row["pair_id"]: row for row in receipt["frames"] if row["primary"]}
        receipt["repeat_render_sensitivity"] = [
            {"pair_id": row["pair_id"], "repetition": row["repetition"],
             "core_IoU_repeat_minus_primary": {
                 arm: row["arms"][arm]["summary"]["mIoU_core"] - primary[row["pair_id"]]["arms"][arm]["summary"]["mIoU_core"]
                 if row["arms"][arm]["summary"]["mIoU_core"] is not None and primary[row["pair_id"]]["arms"][arm]["summary"]["mIoU_core"] is not None else None
                 for arm in ("rt", "pt")}}
            for row in receipt["frames"] if not row["primary"]]
        persist(args.output / "paired-evaluation.json", receipt)
    except BaseException as exc:
        receipt.update(error=f"{type(exc).__name__}: {exc}", wall_s=time.monotonic() - started)
        persist(args.output / "paired-evaluation.json", receipt)
        raise


if __name__ == "__main__":
    main()
