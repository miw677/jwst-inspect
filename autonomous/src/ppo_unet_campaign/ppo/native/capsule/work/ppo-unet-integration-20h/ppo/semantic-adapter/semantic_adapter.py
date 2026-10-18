"""Opt-in prediction-only foreground support; never a semantic correctness test."""
import copy
import hashlib
import numpy as np

VERSION = 'full-jwst-predicted-foreground-supported-image-state-v1'
BASE_VERSION = 'full-jwst-measured-image-state-v3'
TAXONOMY = dict(background=0, mirror=1, structure=2, sunshield=3, bus=4,
                solar_array=5, antenna=6, sensor=7, mli=8, inspector=9)


def project_samples(points, position, rotation, intrinsics):
    """Exact original quality.py projection and np.rint sampling convention."""
    points = np.asarray(points, dtype=np.float64)
    position = np.asarray(position, dtype=np.float64)
    rotation = np.asarray(rotation, dtype=np.float64)
    if points.ndim != 2 or points.shape[1] != 3 or not np.isfinite(points).all():
        raise ValueError('Finite Nx3 known CAD samples required')
    if position.shape != (3,) or not np.isfinite(position).all():
        raise ValueError('Finite camera position required')
    if rotation.shape != (3, 3) or not np.isfinite(rotation).all() or not np.allclose(rotation.T@rotation, np.eye(3), atol=1e-5) or not np.isclose(np.linalg.det(rotation), 1, atol=1e-5):
        raise ValueError('Proper camera-to-world rotation required')
    fx, fy, cx, cy = [float(intrinsics[k]) for k in ('fx', 'fy', 'cx', 'cy')]
    if not np.isfinite([fx, fy, cx, cy]).all() or min(fx, fy) <= 0:
        raise ValueError('Valid intrinsics required')
    local = (points-position)@rotation
    depth = -local[:, 2]
    uv = np.column_stack([fx*local[:, 0]/np.maximum(depth, 1e-12)+cx,
                          -fy*local[:, 1]/np.maximum(depth, 1e-12)+cy])
    return uv, depth


def gate_assessment(original, eligible, predicted_ids, prediction, *, points,
                    position, rotation, intrinsics, frame_id, source_png_sha256,
                    capture_time_s):
    """Return a NEW CaptureAssessment for a separate controller ledger.

    No expected semantic class, GT, confidence or evaluator input is accepted.
    Original RGB/depth acceptance can only be removed, never granted.
    """
    original.validate(eligible)
    ids = np.asarray(predicted_ids)
    h, w = int(intrinsics['height']), int(intrinsics['width'])
    if ids.dtype != np.uint8 or ids.shape != (h, w) or np.any(ids > 9):
        raise ValueError('Native uint8 class IDs 0..9 required')
    if prediction.get('schema') != 'ppo-unet-rgb-observation-v1' or prediction.get('class_ids') != TAXONOMY:
        raise ValueError('Unsupported prediction contract/taxonomy')
    if prediction.get('frame_id') != frame_id or prediction.get('source_png_sha256') != source_png_sha256 or prediction.get('capture_time_s') != capture_time_s or prediction.get('native_resolution') != [w, h]:
        raise ValueError('Prediction/frame identity mismatch')
    pins = {
        '5eb346a8df1013a319d7eacef62c4b02be38e2f34e4b2688d80098dd29753dee': '626e3f3920924b360b56d0a353a79e40abdc5fe6276767bcd09a669cdc9ccce9',
        '5c1a62fc32c3bc896de16ebf579157271d21cdfdabb71923a13cfd2bf53a92bb':
            '2dcaafeaa698fb6800d5aab385d8e17c240e772228a43072c737678e7ba82036',
        'e8509b6b2f84c6efc8e4f44879716b539d7cf7dab549dc6be121928d1f3f0669':
            '3f1b02c2a008dd7fe46977ed4a6280692c9710d8a6510fcd002cb41cad2d203b'}
    if prediction.get('weights_sha256') not in pins or prediction.get('manifest_sha256') != pins[prediction['weights_sha256']]:
        raise ValueError('Unqualified frozen weights')
    counts = np.bincount(ids.ravel(), minlength=10)
    if prediction.get('component_pixel_count') != {name: int(counts[value]) for name, value in TAXONOMY.items()}:
        raise ValueError('Prediction mask/count mismatch')
    uv, depth = project_samples(points, position, rotation, intrinsics)
    if len(uv) != len(eligible):
        raise ValueError('CAD sample alignment mismatch')
    valid = (depth > 0) & (uv[:, 0] >= -.5) & (uv[:, 0] < w-.5) & (uv[:, 1] >= -.5) & (uv[:, 1] < h-.5)
    support = np.zeros(len(eligible), bool)
    indices = np.flatnonzero(valid)
    xy = np.rint(uv[indices]).astype(np.int64)
    inside = (xy[:, 0] >= 0) & (xy[:, 0] < w) & (xy[:, 1] >= 0) & (xy[:, 1] < h)
    indices, xy = indices[inside], xy[inside]
    values = ids[xy[:, 1], xy[:, 0]]
    support[indices] = (values >= 1) & (values <= 8)
    removed = original.accepted & ~support
    accepted = original.accepted & support
    uncertain = original.uncertain | removed
    rejected = original.rejected.copy()
    quality = original.quality.copy()
    reasons = original.reason_codes.astype(np.int32, copy=True)
    reasons[removed] = 100
    diagnostics = dict(schema=VERSION, base_observation_version=BASE_VERSION,
        foreground_supported_accepted_samples=int(accepted.sum()),
        unsupported_accepted_moved_to_uncertain=int(removed.sum()),
        prediction_frame_id=frame_id, source_png_sha256=source_png_sha256,
        weights_sha256=prediction['weights_sha256'],
        prediction_mask_sha256=hashlib.sha256(ids.tobytes()).hexdigest(),
        inference_wall_s=prediction.get('inference_wall_s'),
        interpretation='Predicted foreground support only; no semantic correctness or confidence claim. Known CAD/navigation projection; original RGB/depth quality remains separately scored.',
        reason_codes={'predicted_foreground_unsupported': 100})
    return type(original)(accepted, uncertain, rejected, quality, reasons, diagnostics).validate(eligible)


def controller_copy(historical_state):
    """Create explicitly versioned semantic state; never mutate historical state."""
    if historical_state.observation_version != BASE_VERSION:
        raise ValueError('Unsupported historical observation')
    state = copy.deepcopy(historical_state)
    state.observation_version = VERSION
    state.image_observation_version = VERSION
    return state


def commit_controller_feedback(controller_state, eligible, assessment, provenance):
    """Commit on an explicitly separate state after caller's physical sync.

    Caller must call sync/arrive/sync_capture_readiness on BOTH ledgers using
    the same actual navigation state. Native ImageTaskState enforces freshness.
    Historical state must receive the original assessment independently.
    """
    if controller_state.observation_version != VERSION or assessment.diagnostics.get('schema') != VERSION:
        raise ValueError('Explicit semantic controller state/assessment required')
    receipt = controller_state.capture_feedback(eligible, assessment, provenance)
    receipt['image_observation_version'] = VERSION
    receipt['historical_quality_score_preserved'] = True
    return receipt
