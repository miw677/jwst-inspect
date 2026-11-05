"""The live wrapper: one camera frame in, one component observation out, in the record shape Group 2's own adapter
documents (card 2.2; Group 3, 2026-11-04).

Group 2's `observation_adapter.PerceptionAdapter.observe(rgb, image_id, acquired_at, include_mask)` returns a dict
with a status (`valid`, `low_confidence`, `invalid`, `not_available`), the model's identity, the input's size and lit
fraction, one hypothesis per component family present (area, area fraction, mean confidence, bounding box, whether it
is a core class) and, on request, the family-id mask. `LiveSegmenter` returns the same shape over any checkpoint our
loader opens (`G2_benchmark.models.checkpoints.load_checkpoint`: Group 2's six originals re-saved, or our fine-tuned
contenders), so their code and ours can be swapped behind one interface. Rules kept from their adapter: the image is
the only input (no truth, no sidecars); a missing image is `not_available`, a malformed or nearly black image is
`invalid`, each with a reason, and neither raises; confidence is the uncalibrated softmax maximum; boxes are
`bbox_xyxy_px` with an exclusive maximum. Differences, stated in the record: the image is resized to the checkpoint's
input resolution when it differs, and the logits are brought back to the input size, as theirs does; `scope` carries
the checkpoint's own provenance instead of a fixed statement. torch and the G2_benchmark inference helpers are
imported only when a model is loaded, so importing this module costs nothing in a flight that does not use it.

The five-line check (one of Group 2's delivery-format-B frames against its ground-truth mask):

    python -m interface.group2.live_wrapper check --checkpoint <best.pt> --frame <step>/rgb_rt.png \\
        --truth <step>/component_ids.png [--mask out.png] [--device cpu]
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

STATUS = ("valid", "low_confidence", "invalid", "not_available")
CONTENT_FLOOR = 0.005          # Group 2's capture validator floor: share of pixels that are not black
LOW_CONFIDENCE_MEAN = 0.5      # frame-mean softmax maximum below this reports low_confidence
OBSERVATION_KIND = "component_segmentation"
CONTRACT_HINT = "observation_contract_v1 conventions; the record shape of Group 2's observation_adapter.PerceptionAdapter"


def _utc(ts=None) -> str:
    moment = datetime.fromtimestamp(ts, tz=timezone.utc) if ts is not None else datetime.now(timezone.utc)
    return moment.isoformat(timespec="milliseconds")


def _sha256(path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def hypotheses_from(mask: np.ndarray, confidence: np.ndarray, names, core_names) -> dict:
    """One entry per family present in the mask: pixels, fraction, mean confidence, box, core flag (background left out)."""
    h, w = mask.shape
    out = {}
    for cid, name in enumerate(names):
        if cid == 0:
            continue
        where = mask == cid
        n = int(where.sum())
        if not n:
            continue
        ys, xs = np.nonzero(where)
        out[name] = {"present": True, "area_px": n, "area_fraction": round(n / (h * w), 6),
                     "mean_confidence": round(float(confidence[where].mean()), 4),
                     "bbox_xyxy_px": [int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1],
                     "core_class": name in core_names}
    return out


class LiveSegmenter:
    """A checkpoint our loader opens, behind Group 2's observation interface."""

    def __init__(self, net, meta: dict, *, checkpoint_path=None, device="cuda", content_floor=CONTENT_FLOOR,
                 low_confidence_mean=LOW_CONFIDENCE_MEAN):
        import torch
        from G2_benchmark.models.taxonomy import CORE_NAMES, class_table

        self.torch = torch
        self.device = torch.device(device)
        self.net = net.to(self.device).eval()
        self.meta = meta
        table = class_table(meta["classes"])
        self.names = table["names"]
        self.core_names = list(table.get("core_names", CORE_NAMES))
        self.resolution = tuple(int(v) for v in meta["input"]["resolution"])        # (width, height)
        self.logit_bias = meta.get("logit_bias")
        self.content_floor = content_floor
        self.low_confidence_mean = low_confidence_mean
        self.checkpoint_path = str(checkpoint_path) if checkpoint_path else None
        self.checkpoint_sha256 = _sha256(checkpoint_path) if checkpoint_path else None
        self.model_id = f"g3-{meta.get('model', 'checkpoint')}"
        self.model_revision = f"{meta.get('schema', 'checkpoint')}:{(self.checkpoint_sha256 or 'unsaved')[:12]}"

    @classmethod
    def from_checkpoint(cls, path, device="cuda", **kw) -> "LiveSegmenter":
        from G2_benchmark.models.checkpoints import load_checkpoint

        net, meta = load_checkpoint(path)
        return cls(net, meta, checkpoint_path=path, device=device, **kw)

    # ----------------------------------------------------------------- the record
    def _skeleton(self, image_id, acquired_at, arrived_at) -> dict:
        return {
            "observation_kind": OBSERVATION_KIND, "contract_hint": CONTRACT_HINT, "privilege_profile": "sensor_conditioned",
            "source_image_id": image_id, "acquired_at": _utc(acquired_at) if acquired_at is not None else None,
            "arrived_at": _utc(arrived_at), "emitted_at": None, "inference_ms": None,
            "model_id": self.model_id, "model_revision": self.model_revision, "checkpoint_sha256": self.checkpoint_sha256,
            "checkpoint_path": self.checkpoint_path, "class_table_digest": None,
            "class_table": {str(i): n for i, n in enumerate(self.names)}, "core_classes": list(self.core_names),
            "confidence_definition": "uncalibrated_model_score", "status": None, "valid": False, "reason": None,
            "input": None, "hypotheses": {}, "frame_mean_confidence": None,
            "scope": {"provenance": self.meta.get("provenance"), "input_contract": self.meta.get("input"),
                      "note": "the checkpoint's own provenance; see Group 2's model cards for the originals' limits"},
        }

    def _finish(self, obs: dict, status: str, reason=None, t0=None) -> dict:
        obs["status"] = status
        obs["valid"] = status in ("valid", "low_confidence")
        obs["reason"] = reason
        obs["emitted_at"] = _utc()
        obs["inference_ms"] = round((time.perf_counter() - t0) * 1000, 2) if t0 is not None else None
        return obs

    def observe(self, rgb, image_id, acquired_at=None, include_mask=False) -> dict:
        """One HxWx3 uint8 RGB frame -> one component observation. Never raises on bad input."""
        from G2_benchmark.models.infer import eval_precision, logits_at, to_tensor

        torch = self.torch
        obs = self._skeleton(image_id, acquired_at, time.time())
        if rgb is None:
            return self._finish(obs, "not_available", "no image")
        if not isinstance(rgb, np.ndarray) or rgb.ndim != 3 or rgb.shape[2] != 3 or rgb.dtype != np.uint8:
            return self._finish(obs, "invalid", f"expected HxWx3 uint8, got {getattr(rgb, 'shape', None)} "
                                                f"{getattr(rgb, 'dtype', type(rgb).__name__)}")
        h, w = rgb.shape[:2]
        lit = float((rgb.max(axis=2) > 0).mean())
        obs["input"] = {"height": h, "width": w, "lit_fraction": round(lit, 5), "resized_to": None}
        if lit < self.content_floor:
            return self._finish(obs, "invalid", f"content floor: {lit:.4%} of pixels lit, floor {self.content_floor:.1%}")
        t0 = time.perf_counter()
        x = to_tensor(np.ascontiguousarray(rgb), self.device)
        if (w, h) != self.resolution:
            x = torch.nn.functional.interpolate(x, size=(self.resolution[1], self.resolution[0]), mode="bilinear",
                                                align_corners=False)
            obs["input"]["resized_to"] = {"width": self.resolution[0], "height": self.resolution[1]}
        with torch.no_grad(), eval_precision():
            logits = logits_at(self.net, x, (h, w), self.logit_bias)
            confidence, pred = torch.softmax(logits, 1).max(1)
        mask = pred[0].to(torch.uint8).cpu().numpy()
        confidence = confidence[0].float().cpu().numpy()
        obs["frame_mean_confidence"] = round(float(confidence.mean()), 4)
        obs["hypotheses"] = hypotheses_from(mask, confidence, self.names, self.core_names)
        if include_mask:
            obs["mask"] = mask
        status = "low_confidence" if obs["frame_mean_confidence"] < self.low_confidence_mean else "valid"
        return self._finish(obs, status, None, t0)


# ========================================================================================================
# THE FIVE-LINE CHECK: LOAD, PREDICT ONE OF GROUP 2'S FRAMES, SCORE IT AGAINST ITS TRUTH
# ========================================================================================================
def iou_per_class(pred: np.ndarray, truth: np.ndarray, names, ignore=255) -> dict:
    """IoU per family over valid truth pixels; a family with no truth and no prediction is left out."""
    valid = truth != ignore
    out = {}
    for cid, name in enumerate(names):
        p, t = (pred == cid) & valid, (truth == cid) & valid
        union = int((p | t).sum())
        if union:
            out[name] = round(int((p & t).sum()) / union, 4)
    return out


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="The live wrapper's check: one frame through a checkpoint, scored against its truth.")
    sub = parser.add_subparsers(dest="command", required=True)
    check = sub.add_parser("check")
    check.add_argument("--checkpoint", required=True)
    check.add_argument("--frame", required=True, help="an rgb_rt.png or rgb_pt.png of a delivery-format-B step")
    check.add_argument("--truth", help="the step's component_ids.png (family ids), for the IoU")
    check.add_argument("--mask", help="write the predicted family-id mask here (PNG)")
    check.add_argument("--device", default="cuda")
    args = parser.parse_args(argv)
    from PIL import Image

    model = LiveSegmenter.from_checkpoint(args.checkpoint, device=args.device)
    rgb = np.asarray(Image.open(args.frame).convert("RGB"))
    obs = model.observe(rgb, Path(args.frame).stem, include_mask=True)
    mask = obs.pop("mask", None)
    if args.mask is not None and mask is not None:
        Image.fromarray(mask).save(args.mask)
    if args.truth and mask is not None:
        truth = np.asarray(Image.open(args.truth))
        obs["iou_against_truth"] = iou_per_class(mask, truth, model.names)
    print(json.dumps(obs, indent=1, default=str))
    return 0 if obs["valid"] else 1


if __name__ == "__main__":
    sys.exit(main())
