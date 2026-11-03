"""Small shared contract for measured image feedback; no policy or planner logic."""
from dataclasses import dataclass
from typing import Any
import numpy as np

CONTRACT_VERSION = 'jwst-observed-image-evidence-v1'


@dataclass
class CaptureAssessment:
    accepted: np.ndarray
    uncertain: np.ndarray
    rejected: np.ndarray
    quality: np.ndarray
    reason_codes: np.ndarray
    diagnostics: dict[str, Any]

    def validate(self, geometric_eligible):
        """Require a complete disjoint partition of measured eligible samples."""
        eligible = np.asarray(geometric_eligible)
        if eligible.ndim != 1 or eligible.dtype != np.bool_:
            raise ValueError('geometric_eligible must be a one-dimensional boolean mask')
        masks = (self.accepted, self.uncertain, self.rejected)
        for mask in masks:
            if not isinstance(mask, np.ndarray) or mask.dtype != np.bool_ or mask.shape != eligible.shape:
                raise ValueError('assessment masks must be boolean arrays matching eligibility')
        count = sum(mask.astype(np.uint8) for mask in masks)
        if not np.array_equal(count, eligible.astype(np.uint8)):
            raise ValueError('assessment masks must partition actual geometric eligibility')
        quality = np.asarray(self.quality)
        if quality.shape != eligible.shape or not np.isfinite(quality).all() or ((quality < 0) | (quality > 1)).any():
            raise ValueError('quality must be finite per-sample values in [0,1]')
        if np.asarray(self.reason_codes).shape != eligible.shape:
            raise ValueError('reason_codes must match the sample array')
        if not isinstance(self.diagnostics, dict):
            raise ValueError('diagnostics must be a dictionary')
        return self


def validate_capture_provenance(provenance):
    """Check essential provenance without pretending this validates image content."""
    required = ('source', 'image_sha256', 'frame_id', 'mission_time_s',
                'camera_position_m', 'camera_rotation', 'assessment_version')
    missing = [key for key in required if key not in provenance]
    if missing:
        raise ValueError('Missing capture provenance: ' + ', '.join(missing))
    if provenance['source'] not in ('native_live_rgb', 'cached_render_training'):
        raise ValueError('Unknown capture source')
    digest = provenance['image_sha256']
    if not isinstance(digest, str) or len(digest) != 64 or any(c not in '0123456789abcdef' for c in digest):
        raise ValueError('Invalid image SHA256')
    if not np.isfinite(provenance['mission_time_s']) or provenance['mission_time_s'] < 0:
        raise ValueError('Invalid mission timestamp')
    for key, shape in (('camera_position_m', (3,)), ('camera_rotation', (3, 3))):
        value = np.asarray(provenance[key])
        if value.shape != shape or not np.isfinite(value).all():
            raise ValueError('Invalid ' + key)
    rotation = np.asarray(provenance['camera_rotation'])
    if not np.allclose(rotation.T @ rotation, np.eye(3), atol=1e-5) or not np.isclose(np.linalg.det(rotation), 1., atol=1e-5):
        raise ValueError('Camera rotation must be a proper orthonormal rotation')
    if not isinstance(provenance['frame_id'], (str, int)) or provenance['frame_id'] == '':
        raise ValueError('Missing frame identity')
    if not isinstance(provenance['assessment_version'], str) or not provenance['assessment_version']:
        raise ValueError('Missing assessment version')
    return provenance
