"""The MODEL knob of perception_baseline.py: the UNet and the DeepLabV3-ResNet50 control build, run forward
and backward on a small CPU tensor, and the pinned backbone weights are refused on a hash mismatch.

Run on the cpu partition: python -m unittest benchmark/tests/test_model_zoo.py
"""
import hashlib
import importlib.util
import os
import sys
import tempfile
import unittest

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
SRC = os.path.join(HERE, "..", "src", "perception", "perception_baseline.py")
PACKAGE = "/data/shared/datasets/benchmark_scene_v1_mvp_20261003"


_BASE_ENV = dict(os.environ)  # knobs are read at import; every load starts from the same environment


def load_trainer(model):
    os.environ.clear(); os.environ.update(_BASE_ENV)
    os.environ.update(MODEL=model, CONTRACT_PATH=os.path.join(PACKAGE, "frozen", "semantic_contract", "semantic_labels_v1.json"), TAXONOMY="group2",
                      RENDERER="rt", MLFLOW_ENABLED="0", DEV_ONLY="1", IMG_W="64", IMG_H="64", SPLITS="", DATASET_LAYOUT="factory", DATASET=os.path.join(PACKAGE, "dataset"))
    spec = importlib.util.spec_from_file_location(f"pb_{model}", SRC)
    mod = importlib.util.module_from_spec(spec)
    sys.path.insert(0, os.path.dirname(SRC))
    spec.loader.exec_module(mod)
    return mod


class ModelZoo(unittest.TestCase):
    def test_unet_forward_backward(self):
        pb = load_trainer("unet")
        net = pb.build_model(pb.NUM_CLASSES)
        x = torch.rand(1, 3, 64, 64)
        out = net(x)
        self.assertEqual(tuple(out.shape), (1, pb.NUM_CLASSES, 64, 64))
        out.mean().backward()

    def test_deeplab_builds_with_pinned_backbone(self):
        pb = load_trainer("deeplabv3_r50")
        if not os.path.exists(pb.BACKBONE_WEIGHTS):
            self.skipTest("shared backbone weights not present")
        net = pb.build_model(pb.NUM_CLASSES)
        self.assertEqual(net.backbone_sha256, pb.BACKBONE_SHA256)
        net.eval()
        with torch.no_grad():
            out = net(torch.rand(1, 3, 64, 64))
        self.assertEqual(tuple(out.shape), (1, pb.NUM_CLASSES, 64, 64))
        net.train()
        net(torch.rand(1, 3, 64, 64)).mean().backward()   # the B6 recipe trains at batch 1

    def test_deeplab_refuses_wrong_hash(self):
        pb = load_trainer("deeplabv3_r50")
        with tempfile.NamedTemporaryFile(suffix=".pth") as f:
            torch.save({"conv1.weight": torch.zeros(1)}, f.name)
            with self.assertRaises(SystemExit):
                pb.DeepLabR50(pb.NUM_CLASSES, weights=f.name, sha256="0" * 64)

    def test_deeplab_random_init_backbone(self):
        pb = load_trainer("deeplabv3_r50")
        net = pb.DeepLabR50(pb.NUM_CLASSES, weights="random_init")
        self.assertIsNone(net.backbone_sha256)
        self.assertEqual(tuple(net.eval()(torch.rand(1, 3, 64, 64)).shape), (1, pb.NUM_CLASSES, 64, 64))

    def test_unknown_model_refused(self):
        with self.assertRaises(SystemExit):
            load_trainer("resnet_segformer_whatever")


if __name__ == "__main__":
    unittest.main()
