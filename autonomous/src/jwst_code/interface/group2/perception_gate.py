"""Opt-in perception-gated dwell: the frozen Group 2 segmenter reads this arm's own capture image and gates one dwell.

Off by default. Only `--perception-gate SPEC_JSON --perception-stream {realtime,pathtraced}` on the native launcher
creates a PerceptionGate; without them nothing here is imported by a flight. The gate runs Group 2's frozen
DeepLabV3-R50 through G2_benchmark's own loader (checkpoints.load_original via score.ModelSpec) and preprocessing
(images.decode_rgb, infer.prepare, infer.to_tensor, infer.logits_at) at batch 1 on the granted device, inside the
flight process. observe() receives two image paths and never the frame record, which carries the true state.

Navigation, pointing, phase and where a dwell can apply stay truth: this is an oracle-navigation reference with one
perception-gated dwell decision. Every capture writes one ledger row (both images' hashes, class pixels, mask hash
and PNG, target fraction, decision) so the R2P harness can replay each decision from artifacts alone.
"""
from __future__ import annotations

from contextlib import contextmanager
import hashlib
import io
import json
import math
import os
from pathlib import Path
import platform
import time

from interface.group2 import perception_gate_rule as rule

SPEC_SCHEMA = "group3-perception-gate-spec-v1"
LEDGER_SCHEMA = "group3-perception-gate-ledger-v1"
LEDGER_FILE = "perception_gate.jsonl"
MASKS_DIR = "perception_gate_masks"
POLICY_INPUTS_FILE = "policy_inputs.jsonl"
# --perception-stream value -> (capture record key of the acting image, key of the other renderer's image)
STREAM_KEYS = {"realtime": ("realtime_rgb", "pathtraced_rgb"), "pathtraced": ("pathtraced_rgb", "realtime_rgb")}
STREAMS = tuple(STREAM_KEYS)
# the three base modules the harness pins by sha256, relative to the jwst_code root
MODULE_FILES = (
    "interface/group2/perception_gate.py", "interface/group2/perception_gate_rule.py",
    "interface/group2/perception_gated_controller.py",
)
# the G2_benchmark sub-packages whose sources shape a mask, the set the harness's offline scorer hashes
G2_CODE_FOLDERS = ("models", "dataset", "eval", "capture")
SPEC_KEYS = (
    "schema", "model", "class_names", "target_families", "excluded_families", "theta", "max_dwell_captures",
    "enforce", "counterfactual", "device", "batch_size", "cudnn_deterministic", "mask_png_compress",
)
MODEL_KEYS = ("kind", "model", "variant", "model_id", "input_mode", "checkpoint", "checkpoint_sha256", "classes")
# Optional spec keys, absent in every spec the harness wrote before 2026-11-04 (card 2.3 of the roadmap): archive_masks
# also writes each predicted mask beside the image it was made from, inside the capture archive's step folder, as
# predicted_<stream>.png, so a delivery carries truth and prediction side by side; pairs.csv is not touched.
OPTIONAL_SPEC_KEYS = ("archive_masks",)
PNG_COMPRESS_LEVELS = range(10)
NAVIGATION_SOURCE = "truth"
DECISION_INPUTS = "own image via pinned model plus the gate's own previous decision"
PROJECT_ROOT = Path(__file__).resolve().parents[2]
_MIB = 2 ** 20


def requested(args) -> bool:
    """True when either gate flag was given; both are argparse.SUPPRESS, so a default flight carries neither."""
    return hasattr(args, "perception_gate") or hasattr(args, "perception_stream")


def load_spec(path) -> tuple[dict, str]:
    """Read a gate spec written by the R2P harness and return it with the sha256 of its bytes; refuse a malformed one."""
    path = Path(path).expanduser()
    if not path.is_file():
        raise ValueError(f"--perception-gate {path}: no spec file there")
    data = path.read_bytes()
    try:
        spec = json.loads(data)
    except ValueError as exc:
        raise ValueError(f"--perception-gate {path}: not JSON ({exc})") from exc
    if not isinstance(spec, dict) or spec.get("schema") != SPEC_SCHEMA:
        found = spec.get("schema") if isinstance(spec, dict) else type(spec).__name__
        raise ValueError(f"--perception-gate {path}: schema {found!r}, expected {SPEC_SCHEMA!r}")
    if missing := [key for key in SPEC_KEYS if key not in spec]:
        raise ValueError(f"--perception-gate {path}: spec lacks {missing}")
    model = spec["model"]
    if not isinstance(model, dict) or (absent := [key for key in MODEL_KEYS if key not in model]):
        raise ValueError(f"--perception-gate {path}: model block lacks {absent if isinstance(model, dict) else MODEL_KEYS}")
    classes = model["classes"]
    names = [name for name, _value in sorted(classes.items(), key=lambda item: item[1])]
    if sorted(classes.values()) != list(range(len(classes))) or spec["class_names"] != names:
        raise ValueError(f"--perception-gate {path}: class_names {spec['class_names']} do not list the class table "
                         f"{classes} by id")
    target, excluded = list(spec["target_families"]), list(spec["excluded_families"])
    if not target or set(target) & set(excluded) or sorted(set(target) | set(excluded)) != sorted(names):
        raise ValueError(f"--perception-gate {path}: target {target} and excluded {excluded} families must split "
                         f"the classes {names} with at least one target")
    theta = spec["theta"]
    if isinstance(theta, bool) or not isinstance(theta, (int, float)) or not math.isfinite(theta):
        raise ValueError(f"--perception-gate {path}: theta {theta!r} is not a finite number")
    cap = spec["max_dwell_captures"]
    if isinstance(cap, bool) or not isinstance(cap, int) or cap < 1:
        raise ValueError(f"--perception-gate {path}: max_dwell_captures {cap!r} must be an integer of at least 1")
    for key in ("enforce", "counterfactual", "cudnn_deterministic"):
        if not isinstance(spec[key], bool):
            raise ValueError(f"--perception-gate {path}: {key} {spec[key]!r} must be true or false")
    if spec["batch_size"] != 1:
        raise ValueError(f"--perception-gate {path}: batch_size {spec['batch_size']!r}; the gate scores one image at a time")
    if spec["mask_png_compress"] not in PNG_COMPRESS_LEVELS:
        raise ValueError(f"--perception-gate {path}: mask_png_compress {spec['mask_png_compress']!r} is not 0..9")
    if "archive_masks" in spec and not isinstance(spec["archive_masks"], bool):
        raise ValueError(f"--perception-gate {path}: archive_masks {spec['archive_masks']!r} must be true or false")
    return spec, hashlib.sha256(data).hexdigest()


def archive_mask_path(image_path, stream: str) -> Path:
    """Where the opt-in copy of a predicted mask goes: beside the capture image, in the archive's step folder."""
    return Path(image_path).parent / f"predicted_{stream}.png"


def check_class_table(spec: dict) -> None:
    """Hold the spec's class table to Group 2's taxonomy rules (ids 0..9, background 0, inspector 9, core classes).

    This checks the table's shape only, not that it is the frozen model's own class order: an original checkpoint
    carries no class table, so the R2P harness takes the table from Group 2's contract and pins that source in its plan.
    """
    from G2_benchmark.models import taxonomy

    try:
        taxonomy.class_table(spec["model"]["classes"])
    except ValueError as exc:
        raise ValueError(f"--perception-gate: the spec's class table breaks Group 2's taxonomy rules: {exc}") from exc


def check_checkpoint(spec: dict) -> None:
    """Refuse a spec whose checkpoint file is absent or no longer hashes to the sha256 the spec names."""
    model = spec["model"]
    path = Path(model["checkpoint"]).expanduser()
    if not path.is_file():
        raise ValueError(f"--perception-gate: the spec's checkpoint {path} is not a file")
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(_MIB), b""):
            digest.update(block)
    if digest.hexdigest() != model["checkpoint_sha256"]:
        raise ValueError(f"--perception-gate: checkpoint {path} hashes to {digest.hexdigest()}, the spec names "
                         f"{model['checkpoint_sha256']}")


def require_gate_settings(args, run_config, save_intervals) -> dict | None:
    """Refuse a gated flight whose images the gate could not read or the harness could not audit.

    The launcher calls it before Kit starts and the adapter again for every flight, so a later flight of a streamed
    session is held to the same rules. save_intervals is the storage module's SAVE_INTERVALS, passed in so this module
    imports nothing of the capture. Besides the flags and the run configuration it checks the spec's shape, its class
    table against Group 2's taxonomy rules, its checkpoint's sha256 and, once the run id fixes the output folder, that
    neither ledger is already there. Only the device's availability and the model's own load (torch) are refused
    after Kit starts. Returns the loaded spec, or None when neither gate flag was given.
    """
    if not requested(args):
        return None
    spec_path, stream = getattr(args, "perception_gate", None), getattr(args, "perception_stream", None)
    if not spec_path or not stream:
        raise ValueError("--perception-gate and --perception-stream are given together or not at all; detected "
                         f"--perception-gate={spec_path!r} --perception-stream={stream!r}")
    if stream not in STREAM_KEYS:
        raise ValueError(f"--perception-stream {stream!r} is not one of {STREAMS}")
    if args.controller != "scripted":
        raise ValueError(f"--perception-gate wraps the Scripted law only; detected controller {args.controller!r}")
    for name in ("bc_dataset_dir", "flight_experiment"):
        if getattr(args, name, ""):
            raise ValueError(f"--perception-gate refuses --{name.replace('_', '-')}: a gated flight is never a "
                             "demonstration or experiment run")
    if not run_config:
        raise ValueError("--perception-gate needs the resolved run configuration")
    if not getattr(args, "group2_factory_root", ""):
        raise ValueError("--perception-gate needs automatic capture: no Group 2 Factory root is configured "
                         "(capture disabled or a non-group1 scene)")
    capture = run_config["capture"]
    if capture.get("option") != "optionA":
        raise ValueError(f"--perception-gate needs capture.option 'optionA', detected {capture.get('option')!r}")
    if capture.get("semantic_gt"):
        raise ValueError("--perception-gate refuses capture.semantic_gt true: no label may be reachable in the flight")
    cadence = int(args.group2_capture_every)
    if getattr(args, "legacy_capture_storage", False):
        interval = save_intervals.get(args.group2_save_mode)
        source = f"save mode {args.group2_save_mode}"
    else:
        interval = cadence if capture.get("archive") else None
        source = f"capture.archive {capture.get('archive')!r}"
    if interval is None or cadence % int(interval):
        raise ValueError(f"--perception-gate needs every assessed capture archived: capture every {cadence} steps "
                         f"against archive interval {interval} ({source})")
    for name in ("observation_delay_steps", "command_delay_steps"):
        if getattr(args, name, 0):
            raise ValueError(f"--perception-gate refuses --{name.replace('_', '-')} {getattr(args, name)}: the "
                             "decision-to-command timing is audited only without delays")
    if getattr(args, "u2_handoff", False):
        raise ValueError("--perception-gate refuses --u2-handoff: the U2 recorder is not part of the gated flight")
    spec, digest = load_spec(spec_path)
    check_class_table(spec)
    check_checkpoint(spec)
    if getattr(args, "run_id", "") and getattr(args, "out_dir", ""):
        # with a run id the output folder is final; both ledgers are opened exclusive, so a reused folder fails here
        taken = [name for name in (LEDGER_FILE, POLICY_INPUTS_FILE) if (Path(args.out_dir).expanduser() / name).exists()]
        if taken:
            raise ValueError(f"--perception-gate: {args.out_dir} already holds {taken}; a gated flight writes new ledgers")
    print(f"perception gate settings accepted spec={spec_path} sha256={digest[:16]} stream={stream} "
          f"enforce={spec['enforce']} theta={spec['theta']} model={spec['model']['model_id']}", flush=True)
    return spec


def module_hashes() -> dict[str, str]:
    """sha256 of the gate, rule and wrapper modules, keyed by path relative to the jwst_code root."""
    return {name: hashlib.sha256((PROJECT_ROOT / name).read_bytes()).hexdigest() for name in MODULE_FILES}


class PerceptionGate:
    """Score each capture's two images with the frozen model and hold the dwell decision in force until the next one."""

    def __init__(self, spec_path, out_dir, stream: str):
        """Load the spec and the model on its device without moving torch's global RNG, then open the ledger."""
        self.spec_path = Path(spec_path).expanduser().resolve()
        self.spec, self.spec_sha256 = load_spec(self.spec_path)
        if stream not in STREAM_KEYS:
            raise ValueError(f"perception stream {stream!r} is not one of {STREAMS}")
        spec = self.spec
        self.stream = stream
        self.image_key, self.counterfactual_key = STREAM_KEYS[stream]
        self.counterfactual_stream = next(name for name in STREAMS if name != stream)
        self.enforce, self.counterfactual = spec["enforce"], spec["counterfactual"]
        self.theta, self.max_streak = float(spec["theta"]), int(spec["max_dwell_captures"])
        self.classes = dict(spec["model"]["classes"])
        self.target_families = list(spec["target_families"])
        self.out_dir = Path(out_dir).expanduser().resolve()
        self.ledger_path = self.out_dir / LEDGER_FILE
        self.masks_dir = self.out_dir / MASKS_DIR
        self.archive_masks = bool(self.spec.get("archive_masks", False))
        self.episode = self.step = None
        self._streak, self._current, self._ledger, self.rows = 0, None, None, 0
        started = time.monotonic()
        self._load_model()
        self.identity = self._identity()
        self.out_dir.mkdir(parents=True, exist_ok=True)
        self._ledger = self.ledger_path.open("x", encoding="utf-8")
        self._write({"type": "header", **self.identity})
        print(f"perception gate ready model={self.model_spec.model_id} device={self.device} stream={stream} "
              f"enforce={self.enforce} counterfactual={self.counterfactual} theta={self.theta} "
              f"cap={self.max_streak} ledger={self.ledger_path} load_s={time.monotonic() - started:.1f}", flush=True)

    def _load_model(self) -> None:
        """Build the original through G2_benchmark's hash-checked loader inside fork_rng and place it on the device."""
        import numpy
        import torch

        from G2_benchmark.dataset import images
        from G2_benchmark.eval import score
        from G2_benchmark.models import checkpoints, infer

        self.np, self.torch, self.images, self.infer, self.checkpoints = numpy, torch, images, infer, checkpoints
        model = self.spec["model"]
        check_class_table(self.spec)
        try:
            self.device = infer.require_device(self.spec["device"])
        except SystemExit as exc:
            raise RuntimeError(f"perception gate device {self.spec['device']!r}: {exc}") from exc
        # build_original draws an untrained network from torch's global RNG, which the flight's reset draws from too
        forked = [] if self.device.type != "cuda" else [
            self.device.index if self.device.index is not None else torch.cuda.current_device()]
        with torch.random.fork_rng(devices=forked):
            self.model_spec = score.ModelSpec(
                model["model_id"], model["model"], model["variant"], model["input_mode"], Path(model["checkpoint"]),
                model["checkpoint_sha256"], kind=model["kind"],
            )
            self.model_spec.net = checkpoints.load_original(model["kind"], Path(model["checkpoint"]),
                                                            model["checkpoint_sha256"])
            self.net = self.model_spec.load(self.device)

    def _identity(self) -> dict:
        """The deterministic record of what scored the images: equal for every arm of one plan on one card."""
        import PIL
        import torchvision

        torch = self.torch
        if self.device.type == "cuda":
            index = self.device.index if self.device.index is not None else torch.cuda.current_device()
            device = {"type": "cuda", "name": torch.cuda.get_device_name(index),
                      "total_memory_mib": torch.cuda.get_device_properties(index).total_memory // _MIB}
        else:
            device = {"type": self.device.type, "name": platform.processor() or platform.machine(),
                      "total_memory_mib": None}
        model = self.spec["model"]
        return {
            "schema": LEDGER_SCHEMA, "spec_path": str(self.spec_path), "spec_sha256": self.spec_sha256,
            "stream": self.stream, "image_key": self.image_key, "counterfactual_key": self.counterfactual_key,
            "enforce": self.enforce, "counterfactual": self.counterfactual, "theta": self.theta,
            "max_dwell_captures": self.max_streak, "model_id": model["model_id"], "input_mode": model["input_mode"],
            "checkpoint_sha256": model["checkpoint_sha256"], "classes": self.classes,
            "target_families": self.target_families, "excluded_families": list(self.spec["excluded_families"]),
            "frameworks": {
                "python": platform.python_version(), "torch": str(torch.__version__),
                "torchvision": str(torchvision.__version__), "cuda": torch.version.cuda,
                "cudnn": torch.backends.cudnn.version(), "numpy": self.np.__version__, "pillow": PIL.__version__,
            },
            "device": device, "batch_size": 1, "precision": "fp32_tf32",
            "cudnn_deterministic": self.spec["cudnn_deterministic"],
            "g2_code_sha256": self.checkpoints.code_hashes(*G2_CODE_FOLDERS), "module_sha256": module_hashes(),
            "navigation_source": NAVIGATION_SOURCE, "decision_inputs": DECISION_INPUTS,
            "ledger_path": str(self.ledger_path), "masks_dir": str(self.masks_dir),
        }

    def runtime_record(self, policy_inputs_path) -> dict:
        """The manifest's runtime.perception_gate block."""
        return {**self.identity, "policy_inputs_path": str(policy_inputs_path)}

    # ---- Episode and step boundaries -------------------------------------------------------------
    def begin_episode(self, episode: int) -> None:
        """Clear the decision in force and the dwell streak; nothing carries across episodes."""
        self.episode, self.step, self._streak, self._current = episode, None, 0, None

    def begin_step(self, episode: int, step: int) -> None:
        """Record the control step the wrapper's next call belongs to."""
        if episode != self.episode:
            raise RuntimeError(f"perception gate: step {step} of episode {episode} before that episode began "
                               f"(current episode {self.episode})")
        self.step = step

    def step_context(self) -> tuple:
        """The (episode, control step) of the action being chosen."""
        return self.episode, self.step

    def current(self) -> dict | None:
        """The decision in force, the capture step it came from and that capture's acting image sha256."""
        return None if self._current is None else dict(self._current)

    # ---- The only call that sees capture data ----------------------------------------------------
    def observe(self, episode, control_step, frame_id, acting_image, counterfactual_image) -> dict:
        """Score this capture's acting image (and the other renderer's image, logged only) and decide the dwell."""
        if episode != self.episode or control_step != self.step:
            raise RuntimeError(f"perception gate: capture at episode {episode} step {control_step} outside the "
                               f"current step (episode {self.episode} step {self.step})")
        streak_before = self._streak
        acting = self._assess(Path(acting_image), self.stream, episode, control_step)
        decision, streak_after = rule.gate_decision(acting["target_fraction"], self.theta, streak_before,
                                                    self.max_streak)
        acting["decision"] = decision
        counterfactual = None
        if self.counterfactual:
            counterfactual = self._assess(Path(counterfactual_image), self.counterfactual_stream, episode, control_step)
            counterfactual["decision"] = rule.gate_decision(counterfactual["target_fraction"], self.theta,
                                                            streak_before, self.max_streak)[0]
        self._streak = streak_after
        self._current = {"decision": decision, "evidence_step": control_step, "image_sha256": acting["image_sha256"]}
        reserved = (self.torch.cuda.max_memory_reserved(self.device) / _MIB) if self.device.type == "cuda" else None
        row = {
            "type": "capture", "episode_id": episode, "control_step": control_step, "frame_id": frame_id,
            "acting": acting, "counterfactual": counterfactual, "theta": self.theta, "streak_before": streak_before,
            "streak_after": streak_after, "enforce": self.enforce, "cuda_max_reserved_mib": reserved,
        }
        self._write(row)
        self.rows += 1
        print(f"perception gate episode={episode} step={control_step} frame={frame_id} stream={self.stream} "
              f"fraction={acting['target_fraction']:.6f} theta={self.theta} decision={decision} "
              f"counterfactual={None if counterfactual is None else counterfactual['decision']} "
              f"streak={streak_before}->{streak_after} inference_s={acting['inference_s']:.3f}", flush=True)
        return row

    def _assess(self, path: Path, stream: str, episode, control_step) -> dict:
        """Hash, decode, prepare and segment one PNG exactly as the offline scorer does, and write its mask PNG."""
        torch, infer, np = self.torch, self.infer, self.np
        data = path.read_bytes()
        rgb = self.images.decode_rgb(io.BytesIO(data))
        height, width = int(rgb.shape[0]), int(rgb.shape[1])
        prepared = infer.prepare(rgb, self.model_spec.input_mode)
        started = time.perf_counter()
        with self._precision():
            x = infer.to_tensor(prepared, self.device)
            logits = infer.logits_at(self.net, x, (height, width), self.model_spec.logit_bias)
            if logits.shape[1] != len(self.classes):
                raise ValueError(f"perception gate: the model returns {logits.shape[1]} logit channels for "
                                 f"{len(self.classes)} classes")
            mask = logits.argmax(1).to(torch.uint8)[0]
            counts = torch.bincount(mask.reshape(-1).long(), minlength=len(self.classes))
            if self.device.type == "cuda":
                torch.cuda.synchronize(self.device)
            class_px = [int(value) for value in counts.cpu().tolist()]
            mask = np.ascontiguousarray(mask.cpu().numpy())
        elapsed = time.perf_counter() - started
        relative = Path(MASKS_DIR) / f"episode_{episode}" / f"step_{int(control_step):08d}" / f"{stream}.png"
        file_sha256 = self._write_mask(mask, self.out_dir / relative)
        archived = None
        if self.archive_masks:
            archived = archive_mask_path(path, stream)
            self._write_mask(mask, archived)
            archived = str(archived)
        return {
            "stream": stream, "image_path": str(path), "image_sha256": hashlib.sha256(data).hexdigest(),
            "image_bytes": len(data), "width": width, "height": height, "class_px": class_px,
            "pixels": int(mask.size), "mask_sha256": hashlib.sha256(mask.tobytes()).hexdigest(),
            "mask_file": relative.as_posix(), "mask_file_sha256": file_sha256, "archive_mask_file": archived,
            "target_fraction": rule.target_fraction(class_px, self.classes, self.target_families),
            "inference_s": round(elapsed, 6),
        }

    @contextmanager
    def _precision(self):
        """G2_benchmark's eval_precision with cuDNN's deterministic mode as the spec sets it, every flag restored."""
        torch = self.torch
        saved = torch.backends.cudnn.deterministic
        torch.backends.cudnn.deterministic = bool(self.spec["cudnn_deterministic"])
        try:
            with self.infer.eval_precision(False):
                yield
        finally:
            torch.backends.cudnn.deterministic = saved

    def _write_mask(self, mask, target: Path) -> str:
        """Write one mode-L mask PNG through a temporary file and return the file's sha256."""
        from PIL import Image

        target.parent.mkdir(parents=True, exist_ok=True)
        temporary = target.with_name(f".{target.name}.{os.getpid()}.tmp")
        with temporary.open("xb") as handle:
            Image.fromarray(mask).save(handle, format="PNG", compress_level=int(self.spec["mask_png_compress"]))
        os.replace(temporary, target)
        return hashlib.sha256(target.read_bytes()).hexdigest()

    def _write(self, row: dict) -> None:
        """Append one ledger row and flush it, so a stopped flight keeps every decision it acted on."""
        self._ledger.write(json.dumps(row, sort_keys=True, allow_nan=False) + "\n")
        self._ledger.flush()

    def close(self) -> None:
        """Close the ledger; the model is released with the process."""
        if self._ledger is not None and not self._ledger.closed:
            self._ledger.close()
            print(f"perception gate closed ledger={self.ledger_path} captures={self.rows}", flush=True)
