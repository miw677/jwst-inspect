"""Apply the small, reviewable campaign delta to the pinned PR187 prerequisite."""
from pathlib import Path
import hashlib

ROOT = Path(__file__).resolve().parent
source = ROOT / 'pr187_perception_baseline.py'
s = source.read_text(encoding='utf-8')

def replace(old, new):
    global s
    assert s.count(old) == 1, (old[:100], s.count(old))
    s = s.replace(old, new)

replace('import datetime as dt', 'import copy\nimport datetime as dt')
replace('CUDNN_BENCHMARK = knob("CUDNN_BENCHMARK", "0") == "1"', '''CUDNN_BENCHMARK = knob("CUDNN_BENCHMARK", "0") == "1"
# Campaign controls: screens cannot open test labels/images, including audits.
SCREEN_MANIFEST = knob("SCREEN_MANIFEST", "")  # {"train": [frame IDs], "val": [frame IDs]}
RUN_STAGE = knob("RUN_STAGE", "screen")        # screen | final
FINAL_EVAL_SPLIT = knob("FINAL_EVAL_SPLIT", "val")  # test requires final + full data
EMA_DECAY = knob("EMA_DECAY", 0.0, float)      # 0 disables; otherwise fixed optimizer-step decay
UNET_NORM = knob("UNET_NORM", "batch")         # batch | group
GN_GROUPS = knob("GN_GROUPS", 8, int)
SELECT_WEIGHTS = knob("SELECT_WEIGHTS", "raw") # independently prespecified raw | ema
if RUN_STAGE not in ("screen", "final") or FINAL_EVAL_SPLIT not in ("val", "test"):
    raise SystemExit("RUN_STAGE must be screen|final and FINAL_EVAL_SPLIT val|test")
if FINAL_EVAL_SPLIT == "test" and (RUN_STAGE != "final" or SCREEN_MANIFEST or TRAIN_FRACTION != 1):
    raise SystemExit("Test evaluation requires RUN_STAGE=final, full TRAIN_FRACTION, and no screen manifest")
if not 0 <= EMA_DECAY < 1 or SELECT_WEIGHTS not in ("raw", "ema"):
    raise SystemExit("EMA_DECAY must be in [0,1); SELECT_WEIGHTS raw|ema")
if SELECT_WEIGHTS == "ema" and EMA_DECAY == 0:
    raise SystemExit("SELECT_WEIGHTS=ema requires EMA_DECAY>0")
if UNET_NORM not in ("batch", "group") or GN_GROUPS < 1:
    raise SystemExit("UNET_NORM must be batch|group; GN_GROUPS >=1")
if SCREEN_MANIFEST and TRAIN_FRACTION != 1:
    raise SystemExit("SCREEN_MANIFEST and TRAIN_FRACTION cannot both select training frames")''')
replace('def index_dataset():', 'def index_dataset(payload_checks=True):')
replace('return _roman_guard(index_episodes())', 'return _roman_guard(index_episodes()) if payload_checks else index_episodes()')
replace('return _roman_guard(index_factory())', 'return _roman_guard(index_factory()) if payload_checks else index_factory()')
replace('def conv(i, o):\n    return nn.Sequential(nn.Conv2d(i, o, 3, padding=1), nn.BatchNorm2d(o), nn.ReLU(inplace=True),\n                         nn.Conv2d(o, o, 3, padding=1), nn.BatchNorm2d(o), nn.ReLU(inplace=True))', '''def conv(i, o):
    def norm():
        if UNET_NORM == "batch":
            return nn.BatchNorm2d(o)
        if o % GN_GROUPS:
            raise SystemExit(f"GN_GROUPS={GN_GROUPS} does not divide channels={o}")
        return nn.GroupNorm(GN_GROUPS, o)
    return nn.Sequential(nn.Conv2d(i, o, 3, padding=1), norm(), nn.ReLU(inplace=True),
                         nn.Conv2d(o, o, 3, padding=1), norm(), nn.ReLU(inplace=True))


def accumulation_denominator(batch_index, n_batches, accum_steps):
    """1-based batch index; average batch-mean losses within the actual window.

    For BATCH=1 this is also the example mean. BATCH>1 retains the reference
    equal-microbatch weighting (the last short minibatch is not reweighted).
    """
    start = ((batch_index - 1) // accum_steps) * accum_steps
    return min(accum_steps, n_batches - start)


class ModelEMA:
    """Detached eval copy updated only after successful optimizer steps.

    Same fixed decay for floating parameters AND floating buffers (BN running
    means/variances). Integer buffers, including BN num_batches_tracked, copy
    the current raw value. No BN recalibration, warmup or raw-model mutation.
    """
    def __init__(self, model, decay):
        self.model = copy.deepcopy(model).eval().requires_grad_(False)
        self.decay = decay
        self.updates = 0

    @torch.no_grad()
    def update(self, model):
        raw = model.state_dict()
        for key, value in self.model.state_dict().items():
            current = raw[key].detach()
            if value.is_floating_point():
                value.mul_(self.decay).add_(current, alpha=1 - self.decay)
            else:
                value.copy_(current)
        self.updates += 1


def select_campaign_items(items):
    """Choose exact IDs before any label/provenance audit; tests stay unopened."""
    available = {sp: [x for x in items if x[3] == sp] for sp in ("train", "val", "test")}
    if SCREEN_MANIFEST:
        manifest = json.load(open(SCREEN_MANIFEST))
        if not {"train", "val"}.issubset(manifest) or "test" in manifest:
            raise SystemExit("SCREEN_MANIFEST requires train and val arrays; test selection is forbidden")
        if set(map(str, manifest["train"])) & set(map(str, manifest["val"])):
            raise SystemExit("Train and validation screen IDs overlap")
        for split in ("train", "val"):
            ids = [str(x).zfill(4) for x in manifest[split]]
            if not ids or len(ids) != len(set(ids)):
                raise SystemExit(f"Empty or duplicate {split} screen IDs")
            table = {os.path.basename(x[0]).rsplit("_", 1)[-1].split(".")[0]: x for x in available[split]}
            missing = sorted(set(ids) - set(table))
            if missing:
                raise SystemExit(f"Screen IDs absent from published {split}: {missing[:10]}")
            available[split] = [table[key] for key in ids]
    if FINAL_EVAL_SPLIT != "test":
        available["test"] = []
    return available["train"], available["val"], available["test"]


def validation_record(score, summary, frame_confusions):
    conf = M.Confusion(NUM_CLASSES)
    for frame in frame_confusions:
        conf.merge(frame)
    return {"mIoU_core_selection": score, **summary, "confusion": conf.m,
            "confusion_axes": "rows=truth,cols=prediction", "frames": len(frame_confusions)}''')
replace('LR_SCHEDULE, str(WARMUP_EPOCHS), str(ACCUM_STEPS), CLASS_WEIGHTS, AUG, backbone_label()]', '''LR_SCHEDULE, str(WARMUP_EPOCHS), str(ACCUM_STEPS), CLASS_WEIGHTS, AUG, backbone_label(),
             str(EPOCHS), str(TRAIN_FRACTION), str(CLASS_WEIGHT_FRAMES), str(DATASET_SEED),
             str(TRAIN_FRAC), str(VAL_FRAC), str(EMA_DECAY), UNET_NORM, str(GN_GROUPS),
             SELECT_WEIGHTS, RUN_STAGE, FINAL_EVAL_SPLIT,
             hashlib.sha256(open(SCREEN_MANIFEST, "rb").read()).hexdigest() if SCREEN_MANIFEST else "full",
             hashlib.sha256(open(__file__, "rb").read()).hexdigest(), dataset_fingerprint(items)]''')
replace('def save_checkpoint(path, net, opt, epoch, best, fp, history):', 'def save_checkpoint(path, net, opt, epoch, best, fp, history, ema=None, scaler=None):')
replace('"optimizer": opt.state_dict() if opt is not None else None,', '''"optimizer": opt.state_dict() if opt is not None else None,
        "ema": ema.model.state_dict() if ema is not None else None,
        "ema_updates": ema.updates if ema is not None else 0,
        "scaler": scaler.state_dict() if scaler is not None else None,''')
replace('def load_checkpoint(path, net, opt, dev, fp):', 'def load_checkpoint(path, net, opt, dev, fp, ema=None, scaler=None):')
replace('net.load_state_dict(ck["model"])', '''net.load_state_dict(ck["model"])
    if ema is not None:
        if ck.get("ema") is None:
            raise SystemExit("EMA resume state missing")
        ema.model.load_state_dict(ck["ema"])
        ema.updates = int(ck["ema_updates"])
    if scaler is not None and ck.get("scaler"):
        scaler.load_state_dict(ck["scaler"])''')
replace('items = index_dataset()', 'items = index_dataset(payload_checks=False)')
replace('''tr = [x for x in items if x[3] == "train"]; va = [x for x in items if x[3] == "val"]
    te = [x for x in items if x[3] == "test"]
    train_full = len(tr)
    tr = train_subset(tr, TRAIN_FRACTION)''', '''indexed_counts = {sp: sum(x[3] == sp for x in items) for sp in ("train", "val", "test")}
    train_full = indexed_counts["train"]
    tr, va, te = select_campaign_items(items)
    tr = train_subset(tr, TRAIN_FRACTION)
    items = _roman_guard(tr + va + te)
    if ROMAN_QUARANTINE:
        raise SystemExit("Roman quarantine frames cannot train or select a checkpoint")
    if not va:
        raise SystemExit("A nonempty independent validation split is required")
    manifest = dict(source_commit="ef756010d2ef9de8eda5308c72dae6ace8fd937d",
                    indexed_counts=indexed_counts, final_eval_split=FINAL_EVAL_SPLIT,
                    run_stage=RUN_STAGE, test_payloads_accessed=FINAL_EVAL_SPLIT == "test",
                    screen_manifest=SCREEN_MANIFEST or None,
                    train_ids=[os.path.basename(x[0]) for x in tr],
                    val_ids=[os.path.basename(x[0]) for x in va],
                    ema_decay=EMA_DECAY, ema_buffers="average_float_copy_integer",
                    unet_norm=UNET_NORM, gn_groups=GN_GROUPS, select_weights=SELECT_WEIGHTS)
    json.dump(manifest, open(os.path.join(OUT, "run_manifest.json"), "w"), indent=2)''')
replace('''best = -1.0
    start_ep, history = 0, []''', '''ema = ModelEMA(net, EMA_DECAY) if EMA_DECAY > 0 and MODEL != "null" else None
    _amp_dt = amp_dtype() if dev == "cuda" else None
    _scaler = torch.amp.GradScaler("cuda") if _amp_dt is torch.float16 else None
    best = -1.0
    start_ep, history = 0, []''')
replace('start_ep, best, history = load_checkpoint(ckpt_last, net, opt, dev, fp)', 'start_ep, best, history = load_checkpoint(ckpt_last, net, opt, dev, fp, ema, _scaler)')
replace('''    _amp_dt = amp_dtype() if dev == "cuda" else None
    # fp16 needs loss scaling to stop small gradients flushing to zero. bf16 carries fp32's
    # exponent range and does not.
    _scaler = torch.amp.GradScaler("cuda") if _amp_dt is torch.float16 else None
''', '''    # Completed optimizer updates, not microbatches or scheduled attempts.
    optimizer_steps = history[-1]["optimizer_steps_total"] if history else 0
    best_by_view = {view: max((h["validation"][view]["mIoU_core_selection"] for h in history
                              if view in h.get("validation", {})), default=-1.0)
                    for view in ("raw", "ema")}
''')
replace('_opt_step = ep * _steps_per_epoch', '_opt_step = optimizer_steps\n        _epoch_step_start = optimizer_steps\n        _attempted_steps = 0')
replace('_do_step = (_bi % ACCUM_STEPS == 0) or (_bi == _n_batches)', '_do_step = (_bi % ACCUM_STEPS == 0) or (_bi == _n_batches)\n            _denominator = accumulation_denominator(_bi, _n_batches, ACCUM_STEPS)')
assert s.count('loss / ACCUM_STEPS') == 3
s = s.replace('loss / ACCUM_STEPS', 'loss / _denominator')
replace('''                if _scaler is None:
                    opt.step()
                else:
                    _scaler.step(opt); _scaler.update()
                opt.zero_grad(set_to_none=True)
                _opt_step += 1''', '''                _attempted_steps += 1
                _succeeded = True
                if _scaler is None:
                    opt.step()
                else:
                    old_scale = _scaler.get_scale()
                    _scaler.step(opt); _scaler.update()
                    _succeeded = _scaler.get_scale() >= old_scale
                opt.zero_grad(set_to_none=True)
                if _succeeded:
                    _opt_step += 1
                    optimizer_steps += 1
                    if ema is not None:
                        ema.update(net)''')
replace('loss_ep = tot / max(1, len(tr) // BATCH)', 'loss_ep = tot / max(1, _n_batches)')
replace('miou = evaluate(net, dl(va, False, True) if va else dl(tr, False, True), dev)', '''raw_score, raw_summary, raw_frames = evaluate(net, dl(va, False, True), dev, full=True)
        validation = {"raw": validation_record(raw_score, raw_summary, raw_frames)}
        if ema is not None:
            ema_score, ema_summary, ema_frames = evaluate(ema.model, dl(va, False, True), dev, full=True)
            validation["ema"] = validation_record(ema_score, ema_summary, ema_frames)
        miou = validation[SELECT_WEIGHTS]["mIoU_core_selection"]''')
replace('"eval_seconds": round(eval_wall, 2)})', '''"eval_seconds": round(eval_wall, 2), "validation": validation,
                        "optimizer_steps_epoch": optimizer_steps - _epoch_step_start,
                        "optimizer_steps_attempted_epoch": _attempted_steps,
                        "optimizer_steps_total": optimizer_steps,
                        "ema_updates": ema.updates if ema is not None else 0,
                        "lr_last": opt.param_groups[0]["lr"], "lr_next": lr_at(_opt_step)})
        with open(os.path.join(OUT, "epoch_metrics.jsonl"), "a") as log_file:
            log_file.write(json.dumps(history[-1]) + "\\n")
        for view, record in validation.items():
            if record["mIoU_core_selection"] > best_by_view[view]:
                best_by_view[view] = record["mIoU_core_selection"]
                weights = net if view == "raw" else ema.model
                torch.save(weights.state_dict(), os.path.join(OUT, f"unet_best_{view}.pt"))''')
replace('''            torch.save(net.state_dict(), os.path.join(OUT, "unet_best.pt"))
        # Every completed epoch''', '''            selected_net = net if SELECT_WEIGHTS == "raw" else ema.model
            torch.save(selected_net.state_dict(), os.path.join(OUT, "unet_best.pt"))
            json.dump(dict(epoch=ep + 1, view=SELECT_WEIGHTS, val_mIoU_core=best,
                           norm=UNET_NORM, ema_decay=EMA_DECAY, run_fingerprint=fp),
                      open(os.path.join(OUT, "selection.json"), "w"), indent=2)
        # Every completed epoch''')
replace('save_checkpoint(ckpt_last, net, opt, ep + 1, best, fp, history)', 'save_checkpoint(ckpt_last, net, opt, ep + 1, best, fp, history, ema, _scaler)')
replace('''    t_final = time.perf_counter()
    if MODEL != "null":''', '''    if interrupted:
        log("Interrupted: no final evaluation; completed epochs remain resumable")
        json.dump(dict(interrupted=True, per_epoch=history, test_evaluated=False),
                  open(os.path.join(OUT, "throughput.json"), "w"), indent=2)
        tk.end()
        return 2
    t_final = time.perf_counter()
    if MODEL != "null":''')
replace('test_miou, summary, frame_confs = evaluate(net, dl(te, False, True) if te else dl(va, False, True), dev, full=True)', '''evaluation_items = te if FINAL_EVAL_SPLIT == "test" else va
    if not evaluation_items:
        raise SystemExit(f"Empty final evaluation split: {FINAL_EVAL_SPLIT}")
    test_miou, summary, frame_confs = evaluate(net, dl(evaluation_items, False, True), dev, full=True)''')
replace('latency = measure_latency(net, dl(te if te else va, False), dev, LATENCY_FRAMES)', 'latency = measure_latency(net, dl(va, False), dev, LATENCY_FRAMES)')
replace('''        "development_only": DEV_ONLY,
        "amp": AMP,''', '''        "development_only": DEV_ONLY,
        "run_stage": RUN_STAGE, "final_eval_split": FINAL_EVAL_SPLIT,
        "test_evaluated": FINAL_EVAL_SPLIT == "test", "ema_decay": EMA_DECAY,
        "unet_norm": UNET_NORM, "select_weights": SELECT_WEIGHTS,
        "optimizer_steps_total": optimizer_steps,
        "amp": AMP,''')
replace('test_mIoU=test_miou, per_class_IoU=per_class', 'evaluation_split=FINAL_EVAL_SPLIT, evaluation_mIoU=test_miou,\n                   test_mIoU=test_miou if FINAL_EVAL_SPLIT == "test" else None, per_class_IoU=per_class')
replace('f"- Test mIoU: {test_miou:.4f}', 'f"- {FINAL_EVAL_SPLIT} mIoU: {test_miou:.4f}')
replace('held = [it for it in items if it[3] != "train"]', 'held = evaluation_items')
replace('tk.metrics({"test_mIoU": test_miou, "test_mIoU_core": summary["mIoU_core"] or 0.0,\n                "test_mIoU_all": summary["mIoU_all"] or 0.0,', 'tk.metrics({f"{FINAL_EVAL_SPLIT}_mIoU": test_miou, f"{FINAL_EVAL_SPLIT}_mIoU_core": summary["mIoU_core"] or 0.0,\n                f"{FINAL_EVAL_SPLIT}_mIoU_all": summary["mIoU_all"] or 0.0,')
replace('log(f"DONE test_mIoU={test_miou:.4f}', 'log(f"DONE {FINAL_EVAL_SPLIT}_mIoU={test_miou:.4f}')
replace('classes absent from the test split', 'classes absent from the final evaluation split')
replace('''    if ci and not ci["reliable"]:
        log(f"NOTE: {ci['note']}")''', '''    if ci:
        ci["evaluation_split"] = FINAL_EVAL_SPLIT
        if ci.get("note"):
            ci["note"] = ci["note"].replace("test frames", f"{FINAL_EVAL_SPLIT} frames")
    if ci and not ci["reliable"]:
        log(f"NOTE: {ci['note']}")''')
replace('''            pred = logits.argmax(1).cpu().numpy()
            tgt = y.numpy()
            for i in range(tgt.shape[0]):
                fc = M.Confusion(NUM_CLASSES).update(pred[i], tgt[i])''', '''            pred = logits.argmax(1)
            tgt = y.to(dev, non_blocking=PIN_MEMORY)
            for i in range(tgt.shape[0]):
                fc = device_confusion(pred[i], tgt[i], NUM_CLASSES)''')
replace('def evaluate(net, loader, dev, full=False):', '''def device_confusion(pred, target, num_classes):
    """Exact shared-metric confusion counts; per-pixel arithmetic stays on device.

    Only the small CxC integer count table crosses to the CPU. Validity follows
    metrics.Confusion.update exactly, including ignored/out-of-range labels.
    """
    if pred.shape != target.shape:
        raise ValueError(f"pred {pred.shape} and target {target.shape} differ")
    valid = ((target >= 0) & (target < num_classes) &
             (pred >= 0) & (pred < num_classes))
    indices = target[valid].to(torch.int64) * num_classes + pred[valid].to(torch.int64)
    counts = torch.bincount(indices.reshape(-1), minlength=num_classes * num_classes)
    conf = M.Confusion(num_classes)
    conf.m = counts.reshape(num_classes, num_classes).cpu().tolist()
    return conf


def evaluate(net, loader, dev, full=False):''')
output = ROOT / 'perception_baseline.py'
compile(s, str(output), 'exec')
output.write_text(s, encoding='utf-8', newline='\n')
print('source_sha256', hashlib.sha256(source.read_bytes()).hexdigest())
print('output_sha256', hashlib.sha256(output.read_bytes()).hexdigest())
