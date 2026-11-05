#!/usr/bin/env python3
"""G2-06 first Group 3 inference adapter: one frozen development checkpoint, one RGB frame in, one
component observation out.

This is the model-loading and inference half of the G2-23 perception-to-action interface. Chi Chun's
typed interface wraps the dict this module returns into the mission packet; Gwen's observation-to-belief
adapter consumes it. The adapter never reads per-frame ground-truth labels, sidecars or simulator truth:
its only input is the image, so the output carries `privilege_profile: sensor_conditioned` like
observation_contract_v1. Constructing it imports the trainer module for its class table and network, with the
training-only environment (DATASET, SPLITS, B3_MANIFEST, layout) overridden first, so an inherited
training environment cannot reach it.

A package names its network in `release.json` (`model`: unet, the default, or deeplabv3_r50) and may pin
each checkpoint's SHA-256 under `pins.seed_<k>_checkpoint`; a pinned digest that does not match the file
refuses construction. The scene-v1 MVP package carries no `model` key and loads as before; the v2
DeepLabV3-R50 pilot (benchmark/releases/scene_v2_deeplab) is the first package that uses the switch. A
package may also carry `scope_card`, which replaces the v1 scope block in every observation.

    from observation_adapter import PerceptionAdapter
    adapter = PerceptionAdapter()                       # frozen MVP package, seed 1, GPU when present
    adapter = PerceptionAdapter(V2_PACKAGE, seed=1)     # v2 DeepLabV3-R50 pilot (release.json: model=deeplabv3_r50)
    obs = adapter.observe(rgb_uint8_hxwx3, image_id="rgb_rt_0042", acquired_at=t_capture)
    obs["status"]            # valid | low_confidence | invalid | not_available
    obs["hypotheses"]        # per component family: area_fraction, mean_confidence, bbox_xyxy_px
    obs["mask"]              # HxW uint8 family ids at the input's resolution (include_mask=True)

Conventions shared with observation_contract_v1: `confidence_definition` is
`uncalibrated_model_score` (softmax maxima, not calibrated probabilities); boxes are `bbox_xyxy_px` with
inclusive minimum and exclusive maximum; a missing image is `not_available` and a malformed or
content-floor-failing image is `invalid`, each with a reason, and neither raises. `model_id` and
`model_revision` identify the checkpoint by package release and a 12-character SHA-256 prefix; the full
`checkpoint_sha256` travels in every observation so a logged belief can be traced to the exact weights.

Scope, which travels in every observation under `scope`: the checkpoints are the development-only B6
seeds of the scene-v1 MVP (D-chuang-011), trained on scene v1.1 renders whose primary-mirror pixels were
labelled as structure (D-cseo-003) and whose materials rendered near-white. They do not transfer to the
v2 scene (test mIoU_core 0.38 -> 0.19 on identical poses) and must not be used on Roman. The pilot of Oct
9 is integration evidence, not an effectiveness claim.

CLI, for a quick look or a fixture:  python observation_adapter.py rgb_rt_0042.png [--seed 2] [--mask out.png]
"""
import argparse
import hashlib
import importlib.util
import json
import os
import sys
import time
from datetime import datetime, timezone

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
DEFAULT_PACKAGE = "/data/shared/datasets/benchmark_scene_v1_mvp_20261003"
CONTENT_FLOOR = 0.005          # the capture validator's RT content floor: share of pixels that are not black
LOW_CONFIDENCE_MEAN = 0.5      # frame-mean softmax maximum below this reports low_confidence
STATUS = ("valid", "low_confidence", "invalid", "not_available")
MODEL_TAGS = {"unet": "unet", "deeplabv3_r50": "deeplabv3-r50"}   # release.json `model` -> model_id token
SCOPE = {
    "development_only": True,
    "training_scene": "jwst_inspect_scene_v1_1, job 8470 RT renders (D-chuang-010 split)",
    "known_defects": ["v1.1 primary-mirror pixels were labelled mirror_backplane_support -> structure (D-cseo-003); the mirror family is unreliable",
                      "v1.1 materials rendered near-white; the models do not transfer to scene v2 (test mIoU_core 0.38 -> 0.19 on identical poses)"],
    "do_not_use_on": ["scene v2 renders", "Roman renders (G2-25 quarantine)", "any claim of calibrated confidence"],
}


def _utc(ts=None):
    """ISO-8601 UTC string for a POSIX timestamp, or now."""
    return datetime.fromtimestamp(ts, tz=timezone.utc).isoformat(timespec="milliseconds") if ts is not None else datetime.now(timezone.utc).isoformat(timespec="milliseconds")


def _sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def load_trainer(package, taxonomy="group2", renderer="rt", img=(1920, 1080), model="unet"):
    """Import the trainer module by path with the package's frozen contract as its class table.

    The trainer reads its knobs from the environment at import, so the import is isolated in a fresh
    module object and the environment is set first. Only the class table, UNet and colour helpers are
    used; no dataset is indexed.
    """
    # Training-only knobs are overridden, never inherited: the trainer probes DATASET, SPLITS and
    # B3_MANIFEST at import, and an inherited training environment must not reach the adapter.
    for k in ("B3_MANIFEST", "MODEL", "RESUME"):
        os.environ.pop(k, None)
    os.environ.update(MODEL=model, CONTRACT_PATH=os.path.join(package, "frozen", "semantic_contract", "semantic_labels_v1.json"), TAXONOMY=taxonomy, RENDERER=renderer,
                      MLFLOW_ENABLED="0", IMG_W=str(img[0]), IMG_H=str(img[1]), DEV_ONLY="1", SPLITS="", DATASET_LAYOUT="factory",
                      DATASET=os.path.join(package, "dataset"))
    spec = importlib.util.spec_from_file_location("perception_baseline_for_adapter", os.path.join(HERE, "perception_baseline.py"))
    mod = importlib.util.module_from_spec(spec)
    sys.path.insert(0, HERE)
    spec.loader.exec_module(mod)
    return mod


class PerceptionAdapter:
    """Frozen component-segmentation model with a sensor-conditioned observation interface."""

    def __init__(self, package=DEFAULT_PACKAGE, seed=1, device=None, content_floor=CONTENT_FLOOR, low_confidence_mean=LOW_CONFIDENCE_MEAN):
        self.package = package
        self.seed = int(seed)
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.content_floor = content_floor
        self.low_confidence_mean = low_confidence_mean
        scoring = json.load(open(os.path.join(package, "frozen", "scoring_profile", "scoring.json")))
        release = json.load(open(os.path.join(package, "release.json")))
        self.model = release.get("model", "unet")
        if self.model not in MODEL_TAGS:
            raise ValueError(f"release.json model {self.model!r} is not one of {sorted(MODEL_TAGS)}")
        self.scope = release.get("scope_card", SCOPE)
        w, h = (int(v) for v in scoring["img"].split("x"))
        self.input_size = (w, h)
        self.pb = load_trainer(package, scoring["taxonomy"], scoring["renderer"], (w, h), self.model)
        self.classes = {int(i): n for n, i in self.pb.NAME2ID.items()}
        self.core_classes = list(self.pb.CORE_CLASSES)
        # The trainer writes every best checkpoint as unet_best.pt whatever the network; packages keep that name.
        ckpt = os.path.join(package, "frozen", f"seed_{self.seed}_checkpoint", release.get("checkpoint_file", "unet_best.pt"))
        self.checkpoint = ckpt
        self.checkpoint_sha256 = _sha256(ckpt)
        pinned = release.get("pins", {}).get(f"seed_{self.seed}_checkpoint", {}).get("sha256")
        if pinned and pinned != self.checkpoint_sha256:
            raise ValueError(f"checkpoint {ckpt} sha256 {self.checkpoint_sha256} != release.json pin {pinned}")
        if self.model == "unet":
            self.net = self.pb.UNet(self.pb.NUM_CLASSES)
        else:  # the checkpoint carries the whole network, so the backbone needs no weights file at inference
            self.net = self.pb.DeepLabR50(self.pb.NUM_CLASSES, weights="random_init")
        self.net.load_state_dict(torch.load(ckpt, map_location="cpu"))
        self.net.to(self.device).eval()
        self.model_id = f"g2-06-{MODEL_TAGS[self.model]}-{scoring['taxonomy']}-{scoring['renderer']}-seed{self.seed}"
        self.model_revision = f"{release['release_id']}:{self.checkpoint_sha256[:12]}"
        self.class_table_digest = scoring.get("class_table_digest")

    # ----------------------------------------------------------------- observations
    def _skeleton(self, image_id, acquired_at, arrived_at):
        return {
            "observation_kind": "component_segmentation", "contract_hint": "observation_contract_v1 conventions; component estimate pending G2-23 typed interface",
            "privilege_profile": "sensor_conditioned", "source_image_id": image_id,
            "acquired_at": _utc(acquired_at) if acquired_at is not None else None, "arrived_at": _utc(arrived_at), "emitted_at": None, "inference_ms": None,
            "model": self.model, "model_id": self.model_id, "model_revision": self.model_revision, "checkpoint_sha256": self.checkpoint_sha256,
            "checkpoint_path": self.checkpoint, "class_table_digest": self.class_table_digest,
            "class_table": {str(i): n for i, n in sorted(self.classes.items())}, "core_classes": self.core_classes,
            "confidence_definition": "uncalibrated_model_score", "status": None, "valid": False, "reason": None,
            "input": None, "hypotheses": {}, "frame_mean_confidence": None, "scope": self.scope,
        }

    def _finish(self, obs, status, reason=None, t0=None):
        obs["status"] = status
        obs["valid"] = status in ("valid", "low_confidence")
        obs["reason"] = reason
        obs["emitted_at"] = _utc()
        obs["inference_ms"] = round((time.perf_counter() - t0) * 1000, 2) if t0 is not None else None
        return obs

    def observe(self, rgb, image_id, acquired_at=None, include_mask=False):
        """Turn one HxWx3 uint8 RGB frame into a component observation. Never raises on bad input."""
        arrived = time.time()
        obs = self._skeleton(image_id, acquired_at, arrived)
        if rgb is None:
            return self._finish(obs, "not_available", "no image")
        if not isinstance(rgb, np.ndarray) or rgb.ndim != 3 or rgb.shape[2] != 3 or rgb.dtype != np.uint8:
            return self._finish(obs, "invalid", f"expected HxWx3 uint8, got {getattr(rgb, 'shape', None)} {getattr(rgb, 'dtype', type(rgb).__name__)}")
        h, w = rgb.shape[:2]
        lit = float((rgb.max(axis=2) > 0).mean())
        obs["input"] = {"height": h, "width": w, "lit_fraction": round(lit, 5), "resized_to": None}
        if lit < self.content_floor:
            return self._finish(obs, "invalid", f"content floor: {lit:.4%} of pixels lit, floor {self.content_floor:.1%}")
        t0 = time.perf_counter()
        x = torch.from_numpy(np.array(rgb, copy=True)).permute(2, 0, 1).float().div_(255.0)[None]  # PIL arrays are read-only
        if (w, h) != self.input_size:
            x = torch.nn.functional.interpolate(x, size=(self.input_size[1], self.input_size[0]), mode="bilinear", align_corners=False)
            obs["input"]["resized_to"] = {"width": self.input_size[0], "height": self.input_size[1]}
        with torch.no_grad():
            logits = self.net(x.to(self.device)).float()
            if logits.shape[-2:] != (h, w):
                logits = torch.nn.functional.interpolate(logits, size=(h, w), mode="bilinear", align_corners=False)
            prob = torch.softmax(logits, 1)[0]
            conf, pred = prob.max(0)
        pred, conf = pred.cpu().numpy().astype(np.uint8), conf.cpu().numpy()
        obs["frame_mean_confidence"] = round(float(conf.mean()), 4)
        hyps = {}
        for cid, name in sorted(self.classes.items()):
            if cid == 0:
                continue
            m = pred == cid
            n = int(m.sum())
            if not n:
                continue
            ys, xs = np.nonzero(m)
            hyps[name] = {"present": True, "area_px": n, "area_fraction": round(n / (h * w), 6), "mean_confidence": round(float(conf[m].mean()), 4),
                          "bbox_xyxy_px": [int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1], "core_class": name in self.core_classes}
        obs["hypotheses"] = hyps
        if include_mask:
            obs["mask"] = pred
        status = "low_confidence" if obs["frame_mean_confidence"] < self.low_confidence_mean else "valid"
        return self._finish(obs, status, None, t0)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("image", help="RGB PNG to observe")
    ap.add_argument("--package", default=DEFAULT_PACKAGE)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--mask", help="write the family-id mask here as PNG")
    a = ap.parse_args(argv)
    from PIL import Image
    rgb = np.asarray(Image.open(a.image).convert("RGB"))
    adapter = PerceptionAdapter(a.package, a.seed)
    obs = adapter.observe(rgb, image_id=os.path.splitext(os.path.basename(a.image))[0], acquired_at=os.path.getmtime(a.image), include_mask=bool(a.mask))
    if a.mask:
        Image.fromarray(obs.pop("mask")).save(a.mask)
    print(json.dumps(obs, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
