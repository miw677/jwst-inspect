"""Manifest-pinned component segmentation; no trainer imports, dataset reads or downloads."""
import hashlib
import json
from pathlib import Path

import numpy as np
from PIL import Image, __version__ as pillow_version
import torch
import torch.nn.functional as F

import unet_model
from unet_model import UNet, validate_architecture

SCHEMA = "unet-portable-inference-v1"
CLASS_IDS = {"background": 0, "mirror": 1, "structure": 2, "sunshield": 3, "bus": 4,
             "solar_array": 5, "antenna": 6, "sensor": 7, "mli": 8, "inspector": 9}
PREPROCESSING = {"input_width": 1920, "input_height": 1080, "color": "RGB", "dtype": "float32",
                 "scale": "divide_by_255", "RGB_resize": "PIL_default_RGB_bicubic",
                 "layout": "NCHW", "AMP": False, "TF32": False,
                 "model_memory_format": "contiguous; CHANNELS_LAST=0",
                 "input_memory_format": "HWC-derived NCHW strides, matching paired evaluator; no channels_last conversion",
                 "native_logits_resize": "bilinear_align_corners_false_before_argmax"}


def exact_json(a, b):
    return json.dumps(a, sort_keys=True) == json.dumps(b, sort_keys=True)


def sha(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def checked_file(root, record):
    if set(record) != {"path", "sha256"} or len(record["sha256"]) != 64:
        raise ValueError("Malformed file identity")
    relative = Path(record["path"])
    if relative.is_absolute() or ".." in relative.parts or ":" in record["path"] or "\\" in record["path"]:
        raise ValueError("Only contained portable relative paths are accepted")
    path = (root / relative).resolve()
    path.relative_to(root)
    if not path.is_file() or sha(path) != record["sha256"]:
        raise ValueError(f"Missing or modified package file: {record['path']}")
    return path


def taxonomy_ids(contract):
    raw = contract.get("classes")
    if not isinstance(raw, dict) or not all("group2_mask" in meta for meta in raw.values()):
        raise ValueError("Expected the frozen Group2 semantic family contract")
    order = sorted(raw.items(), key=lambda item: item[1]["id"])
    families = list(dict.fromkeys(meta["group2_mask"] for _, meta in order))
    return {"background": 0, **{name: i + 1 for i, name in enumerate(families)}}


def verify_package(manifest_path, expected_manifest_sha256):
    manifest_path = Path(manifest_path).resolve()
    if len(expected_manifest_sha256) != 64 or sha(manifest_path) != expected_manifest_sha256:
        raise ValueError("Manifest does not match its external immutable SHA256 pin")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    required = {"schema", "model_id", "architecture", "class_ids", "core_classes", "taxonomy_version",
                "ignore", "preprocessing", "files", "parameter_count", "constructor_parity"}
    if set(manifest) != required or manifest["schema"] != SCHEMA:
        raise ValueError("Unsupported or incomplete inference manifest")
    validate_architecture(manifest["architecture"])
    if not exact_json(manifest["class_ids"], CLASS_IDS) or manifest["core_classes"] != ["sunshield", "mirror", "bus"]:
        raise ValueError("Class IDs or core-class contract differs")
    if manifest["taxonomy_version"] != "jwst-component-families-v1" or not exact_json(manifest["preprocessing"], PREPROCESSING):
        raise ValueError("Taxonomy or preprocessing differs from the supported recipe")
    if manifest["ignore"] != {"target_id": 255, "model_emits_ignore": False, "meaning": "GT-only unlabelled pixels excluded from scoring; predictions emit only class IDs 0..9"}:
        raise ValueError("Ignore policy differs")
    expected_files = {"weights", "trainer_source", "taxonomy", "selection_record", "model_code", "inference_code", "cli_code", "parity_receipt"}
    if set(manifest["files"]) != expected_files:
        raise ValueError("Incomplete package file inventory")
    root = manifest_path.parent
    files = {name: checked_file(root, item) for name, item in manifest["files"].items()}
    if files["model_code"] != Path(unet_model.__file__).resolve() or files["inference_code"] != Path(__file__).resolve():
        raise ValueError("Loaded runtime code is outside the pinned package")
    if taxonomy_ids(json.loads(files["taxonomy"].read_text())) != CLASS_IDS:
        raise ValueError("Semantic contract hash is pinned but its derived family IDs differ")
    parity = json.loads(files["parity_receipt"].read_text())
    key = manifest["files"]["trainer_source"]["sha256"]
    match = [row for row in parity.get("trainers", []) if row["trainer_sha256"] == key]
    if not parity.get("passed") or parity.get("model_code_sha256") != manifest["files"]["model_code"]["sha256"] or parity.get("inference_code_sha256") != manifest["files"]["inference_code"]["sha256"] or not match:
        raise ValueError("Missing parity evidence for the exact trainer/model source")
    if manifest["architecture"]["norm"] not in match[0]["norms_passed"] or manifest["constructor_parity"] != {"trainer_sha256": key, "receipt_sha256": manifest["files"]["parity_receipt"]["sha256"]}:
        raise ValueError("Constructor parity/config binding differs")
    return manifest, files


def prepare_rgb(rgb):
    if not isinstance(rgb, np.ndarray) or rgb.ndim != 3 or rgb.shape[2] != 3 or rgb.dtype != np.uint8 or min(rgb.shape[:2]) < 1:
        raise ValueError("Expected nonempty HxWx3 uint8 RGB")
    image = Image.fromarray(rgb).convert("RGB")
    if image.size != (1920, 1080):
        image = image.resize((1920, 1080))
    return torch.from_numpy(np.array(image, dtype=np.float32) / 255.0).permute(2, 0, 1)[None]


def native_ids(logits, native_shape):
    if tuple(logits.shape[-2:]) != tuple(native_shape):
        logits = F.interpolate(logits.float(), size=tuple(native_shape), mode="bilinear", align_corners=False)
    return logits.argmax(1)[0].to(torch.uint8)


class Segmenter:
    def __init__(self, manifest_path, manifest_sha256, device="cpu"):
        self.manifest, files = verify_package(manifest_path, manifest_sha256)
        self.manifest_sha256 = manifest_sha256
        self.device = torch.device(device)
        if self.device.type not in {"cpu", "cuda"} or (self.device.type == "cuda" and not torch.cuda.is_available()):
            raise ValueError("Select an available CPU or CUDA device")
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        torch.backends.cudnn.benchmark = False
        self.net = UNet(self.manifest["architecture"]).float()
        weights = torch.load(files["weights"], map_location="cpu", weights_only=True)
        if not isinstance(weights, dict) or not weights or not all(isinstance(value, torch.Tensor) for value in weights.values()):
            raise ValueError("Expected a plain inference state_dict, never optimizer/resume data")
        expected = self.net.state_dict()
        if set(weights) != set(expected) or any(weights[key].shape != value.shape or weights[key].dtype != value.dtype for key, value in expected.items()):
            raise ValueError("State_dict key, tensor shape or dtype differs from the explicit architecture")
        if any(not bool(torch.isfinite(value).all()) for value in weights.values() if value.is_floating_point()):
            raise ValueError("Nonfinite model weights")
        self.net.load_state_dict(weights, strict=True)
        if sum(param.numel() for param in self.net.parameters()) != self.manifest["parameter_count"]:
            raise ValueError("Parameter count differs from the architecture contract")
        self.net.to(self.device).eval()

    @torch.inference_mode()
    def observe(self, rgb):
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        x = prepare_rgb(rgb).to(self.device)
        with torch.autocast(device_type=self.device.type, enabled=False):
            logits = self.net(x).float()
            if not bool(torch.isfinite(logits).all()):
                raise ValueError("Nonfinite model logits")
            ids = native_ids(logits, rgb.shape[:2])
            counts = torch.bincount(ids.reshape(-1).long(), minlength=10).cpu().tolist()
        return {"ids": ids.cpu().numpy(), "class_ids": dict(self.manifest["class_ids"]),
                "pixel_count": {name: counts[cid] for name, cid in self.manifest["class_ids"].items()},
                "ignore": dict(self.manifest["ignore"]), "model_id": self.manifest["model_id"],
                "manifest_sha256": self.manifest_sha256, "weights_sha256": self.manifest["files"]["weights"]["sha256"],
                "native_resolution": [rgb.shape[1], rgb.shape[0]], "model_input": [1920, 1080],
                "runtime": {"torch": torch.__version__, "numpy": np.__version__, "Pillow": pillow_version,
                            "device": str(self.device), "input_tensor_stride": list(x.stride()),
                            "model_parameters_contiguous": all(param.is_contiguous() for param in self.net.parameters()),
                            "AMP": False, "TF32": False}}
