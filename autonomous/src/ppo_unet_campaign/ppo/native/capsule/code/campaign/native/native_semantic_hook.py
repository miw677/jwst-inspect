"""Synchronous optional semantic controller; historical scoring remains separate."""
from pathlib import Path
import hashlib
import json
import sys
import time
import numpy as np


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


class NativeSemanticHook:
    def __init__(self, historical, output, semantic_root, perception_root, model, device='cpu'):
        semantic_root, perception_root = Path(semantic_root).resolve(), Path(perception_root).resolve()
        sys.path.insert(0, str(semantic_root))
        import semantic_adapter
        if Path(semantic_adapter.__file__).resolve().parent != semantic_root:
            raise RuntimeError('Semantic adapter import path mismatch')
        sys.path.insert(0, str(perception_root))
        import rgb_adapter
        if Path(rgb_adapter.__file__).resolve().parent != perception_root:
            raise RuntimeError('RGB adapter import path mismatch')
        self.module = semantic_adapter
        self.state = semantic_adapter.controller_copy(historical)
        import torch
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        self.adapter = rgb_adapter.FrozenRGBAdapter(model, device=device)
        assert not torch.backends.cuda.matmul.allow_tf32 and not torch.backends.cudnn.allow_tf32
        self.output = Path(output) / 'semantic-feedback'
        self.output.mkdir(exist_ok=False)
        self.binding = {
            'schema': 'native-semantic-feedback-hook-v1',
            'controller_observation_version': semantic_adapter.VERSION,
            'frozen_policy_numeric_layout': semantic_adapter.BASE_VERSION,
            'semantic_adapter_sha256': sha(semantic_adapter.__file__),
            'rgb_adapter_sha256': sha(rgb_adapter.__file__),
            'native_hook_sha256': sha(__file__),
            'model': model, 'device': device,
            'runtime_precision': {'cuda_matmul_allow_tf32': torch.backends.cuda.matmul.allow_tf32,
                'cudnn_allow_tf32': torch.backends.cudnn.allow_tf32, 'autocast_enabled': torch.is_autocast_enabled(),
                'semantic_precision': 'release FP32; unchanged preprocessing/dtype/resolution', 'PPO_device': 'cpu'},
            'timing': 'Synchronous inference while simulation is paused at the qualified capture state; no simulated sensor/inference delay model.',
            'historical_quality_scoring': 'Unchanged separate historical state; semantic controller only demotes quality-accepted samples lacking predicted foreground support.',
            'semantic_GT_consumed': False,
            'live_qualification': 'Prepared hook; successful import/build is not evidence of an actually flown mission.',
        }
        (self.output / 'binding.json').write_text(json.dumps(self.binding, indent=2), encoding='utf-8')

    def capture(self, historical, eligible, assessment, provenance, rgb, frame):
        if self.state.t_s != historical.t_s or self.state.last_view != historical.last_view:
            raise RuntimeError('Semantic controller is not synchronized to physical capture')
        frame_id = provenance['frame_id']
        started = time.monotonic()
        import torch
        assert not torch.backends.cuda.matmul.allow_tf32 and not torch.backends.cudnn.allow_tf32 and not torch.is_autocast_enabled()
        ids, prediction = self.adapter.observe(rgb, frame_id=frame_id, capture_time_s=historical.t_s)
        assert not torch.backends.cuda.matmul.allow_tf32 and not torch.backends.cudnn.allow_tf32 and not torch.is_autocast_enabled()
        prediction['source_png_sha256'] = frame['image_sha256']
        gated = self.module.gate_assessment(assessment, eligible, ids, prediction,
            points=historical.atlas.points, position=frame['camera_position_m'],
            rotation=frame['camera_to_world_rotation'], intrinsics=frame['intrinsics'],
            frame_id=frame_id, source_png_sha256=frame['image_sha256'], capture_time_s=historical.t_s)
        receipt = self.module.commit_controller_feedback(self.state, eligible, gated, provenance)
        index = int(frame['capture_index'])
        directory = self.output / f'{index:06d}'
        directory.mkdir(exist_ok=False)
        from PIL import Image
        Image.fromarray(ids).save(directory / 'predicted_component_ids.png')
        np.savez_compressed(directory / 'controller-assessment.npz', accepted=gated.accepted,
            uncertain=gated.uncertain, rejected=gated.rejected, quality=gated.quality,
            reason_codes=gated.reason_codes)
        result = {'prediction': prediction, 'gate': gated.diagnostics, 'controller_receipt': receipt,
            'capture_hook_wall_s': time.monotonic()-started, 'simulation_time_s': historical.t_s,
            'interpretation': 'Actual inference at a native capture only if this driver is executed; no correctness score enters the controller.'}
        (directory / 'receipt.json').write_text(json.dumps(result, indent=2), encoding='utf-8')
        return result

    def finish(self):
        result = {'binding': self.binding, 'controller_summary': self.state.summary()}
        (self.output / 'controller-result.json').write_text(json.dumps(result, indent=2), encoding='utf-8')
        return result
