"""Train the landmark detector on generated FAST frames (tools/make_dataset.py).

Loss = iteration-2 recipe: foreground/background-normalised heatmap MSE (Gaussian
sigma 1.25 cells) + 0.05 visibility BCE + 1.0 visible-head spatial Gaussian CE
(log-softmax over all cells per head, / log(H*W)).
Augmentation (photometric only, so labels stay exact): gain x U[0.6,1.5],
gamma U[0.8,1.25], Gaussian noise sigma U[0,4] levels, 30% light blur.
--aug-shadow P (29 Oct): with probability P, soft random shadow blobs (darken 30-90%) and, with
probability P/2, 1-3 soft glow spots; stand-ins for flood shadows and bloom the FAST raster lacks.
Selection: best DEV median pixel error among visible heads with confidence >= 0.3.

Usage: /root/isaacpy.sh tools/train_detector.py <out_dir> <shard_dir>... --init data/detector.ts
          [--minutes 90 | --steps N] [--batch 8] [--lr 1e-3] [--workers 10]
"""
import argparse
import json
import math
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F
from PIL import Image, ImageFilter

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from oa.detector import Detector  # noqa: E402  (decode)
from oa.detector_model import CompactLandmarks, init_from_torchscript  # noqa: E402

W, H = 1232, 1028


def shadow_glow(x, p, big_glow=False):
    """Image-space stand-ins for what the raster lacks: soft shadow blobs and glow spots."""
    _, hh, ww = x.shape
    if random.random() < p:
        g = torch.rand(1, 1, random.randint(3, 9), random.randint(3, 9))
        m = F.interpolate(g, size=(hh, ww), mode="bicubic", align_corners=False)[0]
        m = torch.clamp((m - random.uniform(0.35, 0.75)) * random.uniform(4, 14) + 0.5, 0, 1)
        x = x * (1 - random.uniform(0.3, 0.9) * m)
    if random.random() < p / 2:
        yy, xx = torch.meshgrid(torch.arange(hh, dtype=torch.float32), torch.arange(ww, dtype=torch.float32), indexing="ij")
        for _ in range(random.randint(1, 3)):
            cy, cx = random.uniform(0, hh), random.uniform(0, ww)
            sg = random.uniform(20, 320 if big_glow else 140)
            col = torch.tensor([1.0, random.uniform(0.75, 1.0), random.uniform(0.5, 1.0)])[:, None, None]
            x = x + random.uniform(0.1, 0.7 if big_glow else 0.5) * col * torch.exp(-((yy - cy) ** 2 + (xx - cx) ** 2) / (2 * sg * sg))
    return torch.clamp(x, 0, 1)


class Frames(torch.utils.data.Dataset):
    def __init__(self, rows, augment, shadow_p=0.0, big_glow=False):
        self.rows, self.augment, self.shadow_p, self.big_glow = rows, augment, shadow_p, big_glow

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        r = self.rows[i]
        im = Image.open(r["path"]).convert("RGB")
        if self.augment and random.random() < 0.3:
            im = im.filter(ImageFilter.GaussianBlur(radius=random.uniform(0.4, 1.2)))
        x = torch.from_numpy(np.asarray(im, dtype=np.uint8).copy()).permute(2, 0, 1).float() / 255.0
        if self.augment:
            if self.shadow_p:
                x = shadow_glow(x, self.shadow_p, self.big_glow)
            x = torch.clamp(x * random.uniform(0.6, 1.5), 0, 1) ** random.uniform(0.8, 1.25)
            s = random.uniform(0, 4) / 255.0
            if s > 0:
                x = torch.clamp(x + torch.randn_like(x) * s, 0, 1)
        uv = torch.tensor(r["uv_px"], dtype=torch.float32)
        vis = torch.tensor(r["visible"], dtype=torch.float32)
        return x, uv, vis


def targets(uv, vis, hh, ww, device):
    yy, xx = torch.meshgrid(torch.arange(hh, device=device), torch.arange(ww, device=device), indexing="ij")
    cx = uv[:, :, 0, None, None] * ww / W; cy = uv[:, :, 1, None, None] * hh / H
    g = torch.exp(-0.5 * (((xx[None, None] + 0.5 - cx) / 1.25) ** 2 + ((yy[None, None] + 0.5 - cy) / 1.25) ** 2))
    return g * vis[:, :, None, None]


def loss_fn(heat, vlog, uv, vis):
    hh, ww = heat.shape[-2:]
    tgt = targets(uv, vis, hh, ww, heat.device)
    err = (torch.sigmoid(heat) - tgt) ** 2
    fg = (err * tgt).sum() / tgt.sum().clamp_min(1.0)
    bg = (err * (1 - tgt)).sum() / (1 - tgt).sum().clamp_min(1.0)
    vbce = F.binary_cross_entropy_with_logits(vlog, vis)
    B, L = heat.shape[:2]
    logp = F.log_softmax(heat.reshape(B, L, -1).float(), dim=-1)
    tn = tgt.reshape(B, L, -1)
    tn = tn / tn.sum(-1, keepdim=True).clamp_min(1e-8)
    ce = -(tn * logp).sum(-1) / math.log(hh * ww)
    m = vis > 0.5
    ce = ce[m].mean() if m.any() else heat.sum() * 0
    return fg + bg + 0.05 * vbce + 1.0 * ce, {"fg": float(fg), "bg": float(bg), "vis": float(vbce), "ce": float(ce)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out"); ap.add_argument("shards", nargs="+")
    ap.add_argument("--init", default="data/detector.ts"); ap.add_argument("--minutes", type=float, default=90)
    ap.add_argument("--steps", type=int, default=0, help="budget and LR schedule by update count instead of time "
                    "(R2P matched pairs, 31 Oct: equal updates in both domains)")
    ap.add_argument("--batch", type=int, default=8); ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--workers", type=int, default=10); ap.add_argument("--seed", type=int, default=20261029)
    ap.add_argument("--landmarks", type=int, default=98, help="train the first N landmark heads (98 = landmarks-v4)")
    ap.add_argument("--aug-shadow", type=float, default=0.0, help="probability of shadow/glow augmentation")
    ap.add_argument("--big-glow", action="store_true", help="v2: glows up to 320 px and amplitude 0.7")
    ap.add_argument("--finetune-ts", action="store_true",
                    help="fine-tune the --init TorchScript detector itself (keeps its exact architecture)")
    a = ap.parse_args()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    random.seed(a.seed); np.random.seed(a.seed); torch.manual_seed(a.seed)
    rows = []
    for sd in a.shards:
        for line in open(Path(sd) / "labels.jsonl"):
            r = json.loads(line); r["path"] = str(Path(sd) / r["image"]); rows.append(r)
    rows.sort(key=lambda r: r["path"])   # same frame order for matched FAST/PT datasets (same seed -> same order)
    train = [r for r in rows if r["split"] == "TRAIN"]; dev = [r for r in rows if r["split"] == "DEV"]
    random.Random(0).shuffle(dev); dev = dev[:400]      # mixed across shards (plain and randomized)
    L = a.landmarks if a.landmarks else len(rows[0]["visible"])
    for r in rows:   # landmarks-v5 rows 0..97 are landmarks-v4 unchanged
        r["uv_px"] = r["uv_px"][:L]; r["visible"] = r["visible"][:L]
    print(f"train {len(train)} dev {len(dev)} landmarks {L}", flush=True)
    dev_ = "cuda"
    if a.finetune_ts:
        model = torch.jit.load(a.init, map_location=dev_)
        for prm in model.parameters():
            prm.requires_grad_(True)
    else:
        model = CompactLandmarks(L)
        if a.init:
            init_from_torchscript(model, a.init)
    model = model.to(dev_).to(memory_format=torch.channels_last)
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=1e-4)
    total_s = a.minutes * 60
    sched = lambda frac: 0.5 * (1 + math.cos(math.pi * min(1.0, frac)))  # noqa: E731
    dl = torch.utils.data.DataLoader(Frames(train, True, a.aug_shadow, a.big_glow), batch_size=a.batch, shuffle=True, num_workers=a.workers,
                                     drop_last=True, persistent_workers=True, prefetch_factor=4)
    dl_dev = torch.utils.data.DataLoader(Frames(dev, False), batch_size=4, num_workers=4)
    t0 = time.time(); step = 0; best = float("inf"); hist = []
    epoch = 0
    done = lambda: step >= a.steps if a.steps else time.time() - t0 >= total_s  # noqa: E731
    while not done():
        epoch += 1; model.train(); losses = []
        for x, uv, vis in dl:
            frac = step / a.steps if a.steps else (time.time() - t0) / total_s
            if frac >= 1:
                break
            for g in opt.param_groups:
                g["lr"] = a.lr * max(0.02, sched(frac))
            x = x.to(dev_, non_blocking=True).to(memory_format=torch.channels_last)
            uv, vis = uv.to(dev_), vis.to(dev_)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                heat, vlog = model(x)
            loss, parts = loss_fn(heat.float(), vlog.float(), uv, vis)
            opt.zero_grad(set_to_none=True); loss.backward(); opt.step()
            losses.append(float(loss)); step += 1
            if step % 200 == 0:
                print(f"step {step} loss {np.mean(losses[-200:]):.4f} {parts} lr {opt.param_groups[0]['lr']:.2e} "
                      f"{(time.time() - t0) / 60:.1f} min", flush=True)
        # DEV
        model.eval(); errs = []; tp = fp = fn = 0
        with torch.inference_mode():
            for x, uv, vis in dl_dev:
                heat, vlog = model(x.to(dev_).to(memory_format=torch.channels_last))
                for b in range(x.shape[0]):
                    d = Detector.decode(heat[b:b + 1].float(), vlog[b:b + 1].float(), W, H)
                    v = vis[b].numpy() > 0.5; c = d["confidence"] >= 0.3
                    e = np.linalg.norm(d["uv_px"] - uv[b].numpy(), axis=1)
                    errs.extend(e[v & c].tolist()); tp += int((v & c).sum()); fp += int((~v & c).sum()); fn += int((v & ~c).sum())
        med = float(np.median(errs)) if errs else float("inf")
        rec = {"epoch": epoch, "step": step, "train_loss": float(np.mean(losses)) if losses else None,
               "dev_px_median": med, "dev_px_p90": float(np.percentile(errs, 90)) if errs else None,
               "dev_frac_gt8px": float(np.mean(np.array(errs) > 8)) if errs else None,
               "recall": tp / max(1, tp + fn), "false_pos_per_frame": fp / max(1, len(dev)), "minutes": (time.time() - t0) / 60}
        hist.append(rec); print(json.dumps(rec), flush=True)
        (out / "history.json").write_text(json.dumps(hist, indent=1))
        score = med + 20 * rec["dev_frac_gt8px"] if errs else float("inf")
        if score < best:
            best = score
            if a.finetune_ts:
                model.eval(); torch.jit.save(model.cpu(), str(out / "detector.ts")); model.to(dev_)
            else:
                torch.save(model.state_dict(), out / "best-state.pt")
    if not a.finetune_ts:
        model = CompactLandmarks(L); model.load_state_dict(torch.load(out / "best-state.pt", map_location="cpu"))
        model.eval(); torch.jit.script(model).save(str(out / "detector.ts"))
    print("saved", out / "detector.ts", flush=True)


if __name__ == "__main__":
    main()
