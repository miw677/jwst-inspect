"""Apply evidenced camera age limits without claiming physical sensor calibration."""
import copy
import hashlib
import json
from pathlib import Path
import re


def nonnegative(value, name):
    if type(value) is not int or value < 0:
        raise ValueError(f'{name} must be a nonnegative integer')
    return value


def sourced_value(row, *, evidence_root=None):
    """Verify the exact JSON field supplying a declared setting."""
    if set(row) != {'value', 'source', 'evidence', 'pointer', 'units', 'reason'}:
        raise ValueError('Setting needs a value, source, evidence, pointer, units and reason')
    if row['source'] not in ('measured', 'protocol', 'derived') or not isinstance(row['reason'], str) or not row['reason'].strip():
        raise ValueError('Setting source or rationale is invalid')
    if evidence_root is None:
        path = Path(row['evidence']['path'])
    else:
        checksum = row['evidence']['sha256']
        if not isinstance(checksum, str) or re.fullmatch(r'[0-9a-f]{64}', checksum) is None:
            raise ValueError('Portable setting evidence needs a SHA-256 identity')
        root = Path(evidence_root).resolve()
        path = root/checksum
        if path.is_symlink() or not path.resolve().is_relative_to(root):
            raise ValueError('Portable setting evidence escapes its bundle')
    with path.open('rb') as stream:
        checksum = hashlib.file_digest(stream, 'sha256').hexdigest()
    if checksum != row['evidence']['sha256']:
        raise ValueError('Setting evidence checksum mismatch')
    value = json.loads(path.read_text())
    pointer = row['pointer']
    if not isinstance(pointer, str) or not pointer.startswith('/'):
        raise ValueError('Setting requires a JSON pointer')
    for key in pointer.split('/')[1:]:
        key = key.replace('~1', '/').replace('~0', '~')
        value = value[int(key)] if isinstance(value, list) else value[key]
    if type(value) is not type(row['value']) or value != row['value'] or value is None:
        raise ValueError('Setting value differs from its evidence')
    json.dumps(row, allow_nan=False)
    return copy.deepcopy(row)


class CameraTimingPolicy:
    """Keep causal availability and declared alignment-age limits explicit."""

    def __init__(self, document, *, evidence_root=None):
        if set(document) != {'schema', 'camera_id', 'clock', 'max_age_ns', 'alignment_budget_ns', 'qualification'} or document['schema'] != 'g2_camera_timing_policy_v1':
            raise ValueError('Unknown camera timing policy')
        if document['qualification'] != 'declared_benchmark_policy':
            raise ValueError('Camera timing policy cannot claim physical calibration')
        clock = document['clock']
        if set(clock) != {'domain', 'epoch', 'reset_id'} or clock['domain'] != 'simulation' or any(not isinstance(clock[key], str) or not clock[key].strip() for key in ('epoch', 'reset_id')):
            raise ValueError('Camera policy requires an explicit native clock/reset')
        if not isinstance(document['camera_id'], str) or not document['camera_id'].strip():
            raise ValueError('Camera policy needs a camera identity')
        for name in ('max_age_ns', 'alignment_budget_ns'):
            row = document[name]
            if row is None and name == 'alignment_budget_ns':
                continue
            row = sourced_value(row, evidence_root=evidence_root)
            if row['units'] != 'ns':
                raise ValueError('Camera timing limits must use ns')
            nonnegative(row['value'], name)
        self._document = copy.deepcopy(document)

    @property
    def document(self):
        return copy.deepcopy(self._document)

    def select(self, capture, decision_ns, *, clock, camera_id, require_alignment=True):
        """Mask missing, invalid, future, stale and misaligned observations."""
        nonnegative(decision_ns, 'decision_ns')
        if type(require_alignment) is not bool:
            raise ValueError('Camera alignment requirement must be explicit boolean')
        policy = self._document
        if clock != policy['clock'] or camera_id != policy['camera_id']:
            raise ValueError('Camera timing policy belongs to a different camera or clock')
        alignment = policy['alignment_budget_ns']
        if require_alignment and alignment is None:
            raise ValueError('Camera alignment budget is unresolved')
        age, status = None, 'missing'
        if capture is not None:
            times = [nonnegative(capture[key], key) for key in ('acquisition_ns', 'arrival_ns', 'ready_ns')]
            if times != sorted(times) or type(capture['valid']) is not bool:
                raise ValueError('Camera acquisition, arrival and readiness are invalid')
            age = decision_ns - times[0]
            status = ('future' if times[-1] > decision_ns else 'invalid' if not capture['valid'] else
                      'stale' if age > policy['max_age_ns']['value'] else
                      'alignment_exceeded' if alignment is not None and age > alignment['value'] else 'available')
        return {'valid': status == 'available', 'status': status, 'age_ns': age,
                'alignment_budget_declared': alignment is not None, 'sensor_latency_calibrated': False}
