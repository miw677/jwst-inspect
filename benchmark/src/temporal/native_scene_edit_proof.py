"""Prove invalidation using real edits on an isolated composition of the native scene."""
import hashlib
import os
from pathlib import Path
import time

from handoff import digest, install, load_json
from native_target_binding import inputs
from native_target_readback import NativeTargetReadback, check_interval
from static_scene_validation import StaticSceneValidation
from native_scene_review_proof import run as review_proof


def run(hook, output):
    """Compare changed-state validation with full scans on actual native USD layers."""
    from pxr import Gf, Sdf, Usd, UsdGeom
    from tqdm import tqdm
    output = Path(output)
    output.mkdir()
    (output/'cases').mkdir()
    live = hook.target_readback.stage
    root_text, session_text = live.GetRootLayer().ExportToString(), live.GetSessionLayer().ExportToString()
    session = Sdf.Layer.CreateAnonymous('g2-validation-proof.usda')
    session.ImportFromString(session_text)
    stage = Usd.Stage.Open(live.GetRootLayer(), session)
    stage.SetEditTarget(session)
    actual = NativeTargetReadback(stage, hook.target_readback.config_path, output)
    actual.static_scene.close()
    actual.static_scene = StaticSceneValidation(stage, mode='changes')
    oracle = StaticSceneValidation(stage, mode='full')
    cases, comparisons = [], []
    repeats = int(os.environ.get('G2_TARGET_COMPARE_READS', '20'))
    shift = float(os.environ.get('G2_TARGET_PROOF_SHIFT_M', '0.125'))
    if repeats <= 0 or not 0 < shift < float('inf'):
        raise ValueError('Invalid scene proof comparison count or motion stimulus')
    identity = {'schema': 'g2_scene_edit_proof_v1', 'usd_version': Usd.GetVersion(),
                'source_root_sha256': hashlib.sha256(root_text.encode()).hexdigest(),
                'source_session_sha256': hashlib.sha256(session_text.encode()).hexdigest(),
                'implementation_sha256': digest(__file__), 'validator_sha256': digest(Path(__file__).with_name('static_scene_validation.py')),
                'target_readback_sha256': digest(Path(__file__).with_name('native_target_readback.py')),
                'job': os.environ['SLURM_JOB_ID'], 'comparison_reads': repeats, 'motion_stimulus_m': shift}
    install(output/'identity.json', identity)

    def measure(full):
        start = time.monotonic_ns()
        try:
            if full:
                validation = oracle.check()
                value = {**actual._read_mount(), 'static_scene_validation': validation}
            else:
                value = actual.read()
            return {'accepted': True, 'value': value, 'wall_ns': time.monotonic_ns()-start}
        except ValueError as error:
            return {'accepted': False, 'error': str(error), 'wall_ns': time.monotonic_ns()-start}

    def check(case, rejected=False):
        before = actual.static_scene.revision
        baseline, changed = measure(True), measure(False)
        if baseline['accepted'] != (not rejected) or changed['accepted'] != baseline['accepted']:
            raise ValueError(f'Scene edit verdict differs case={case} full={baseline} changes={changed}')
        if changed['accepted'] and baseline['value']['world_from_asset'] != changed['value']['world_from_asset']:
            raise ValueError('Change-aware validation cached the live mount transform')
        path = output/f'{case}.usda'
        session.Export(str(path))
        row = {'case': case, 'full': baseline, 'changes': changed, 'revision': before,
               'session_sha256': digest(path), 'session_path': str(path)}
        cases.append(row)
        install(output/'cases'/f'{case}.json', row)
        print(f'Native scene edit case={case} accepted={changed["accepted"]} revision={before} path={path}', flush=True)
        return changed.get('value')

    try:
        original = check('initial')
        check('unchanged')
        for index in tqdm(range(repeats), desc='Unchanged native scene validation'):
            order = (True, False) if index % 2 == 0 else (False, True)
            pair = {str(full): measure(full) for full in order}
            if not all(row['accepted'] for row in pair.values()):
                raise ValueError('Unchanged scene comparison failed')
            comparisons.append({'index': index, 'full_ns': pair['True']['wall_ns'], 'changes_ns': pair['False']['wall_ns']})
        install(output/'comparison.json', comparisons)
        prim = stage.GetPrimAtPath(actual.prim_path)
        attr = prim.CreateAttribute('benchmark:validationProbe', Sdf.ValueTypeNames.Double, custom=True)
        attr.Set(shift)
        check('property_added')
        attr.Set(shift + shift)
        check('default_changed')
        sample_time = Usd.TimeCode(float(os.environ.get('G2_TARGET_PROOF_SAMPLE_TIME', '1.0')))
        attr.Set(shift, sample_time)
        check('time_sample_added', True)
        check('failed_validation_stays_invalid', True)
        attr.ClearAtTime(sample_time)
        check('time_sample_removed')
        session.SetTimeSample(attr.GetPath(), sample_time.GetValue(), shift)
        check('sdf_time_sample_added', True)
        prim.RemoveProperty(attr.GetName())
        check('animated_property_removed')
        child = stage.DefinePrim(prim.GetPath().AppendChild('ValidationProof'), 'Xform')
        child_attr = child.CreateAttribute('benchmark:validationProbe', Sdf.ValueTypeNames.Double, custom=True)
        child_attr.Set(shift, sample_time)
        check('animated_prim_added', True)
        child.SetActive(False)
        check('animated_prim_deactivated')
        child.SetActive(True)
        check('animated_prim_reactivated', True)
        stage.RemovePrim(child.GetPath())
        check('animated_prim_removed')
        sublayer = Sdf.Layer.CreateAnonymous('g2-validation-sublayer.usda')
        substage = Usd.Stage.Open(sublayer)
        subprim = substage.OverridePrim(prim.GetPath())
        subprim.CreateAttribute('benchmark:validationProbe', Sdf.ValueTypeNames.Double, custom=True).Set(shift, sample_time)
        sublayer.Export(str(output/'animated-sublayer.usda'))
        session.subLayerPaths.insert(0, sublayer.identifier)
        check('animated_sublayer_added', True)
        session.subLayerPaths.remove(sublayer.identifier)
        check('animated_sublayer_removed')
        UsdGeom.SetStageMetersPerUnit(stage, shift)
        check('stage_units_changed', True)
        UsdGeom.SetStageMetersPerUnit(stage, UsdGeom.GetStageMetersPerUnit(live))
        check('stage_units_restored')
        review = review_proof(stage, session, prim, actual, check, output, shift, sample_time)
        before = actual.read()
        translation = UsdGeom.Xformable(prim).AddTranslateOp(opSuffix='validationProof')
        translation.Set(Gf.Vec3d(shift, 0, 0))
        after = check('mount_moved')
        if before['world_from_asset'] == after['world_from_asset']:
            raise ValueError('Live target read did not detect the authored mount motion')
        frame = inputs(actual.config)[0][0]['frame']
        epoch = hook._epoch()
        try:
            check_interval(before, after, epoch, epoch, frame)
        except ValueError as error:
            if str(error) != 'Target moved during paired acquisition':
                raise
            install(output/'mount-motion.json', {'before': before, 'after': after, 'refused': True, 'error': str(error), 'epoch': epoch})
        else:
            raise ValueError('Paired capture guard accepted an actual USD target movement')
        actual.close()
        try:
            actual.read()
        except ValueError as error:
            if 'closed' not in str(error):
                raise
            install(output/'closed-validator.json', {'refused': True, 'error': str(error)})
        else:
            raise ValueError('Closed change listener allowed stale validation')
        if live.GetRootLayer().ExportToString() != root_text or live.GetSessionLayer().ExportToString() != session_text:
            raise ValueError('Scene edit proof modified the live native stage')
        if hook.target_readback._read_mount()['world_from_asset'] != original['world_from_asset']:
            raise ValueError('Isolated scene edits changed the flight mount')
        install(output/'cases.json', cases)
        install(output/'receipt.json', {**identity, 'passed': True, 'cases': len(cases),
                'refused_cases': sum(not row['changes']['accepted'] for row in cases), 'live_stage_unchanged': True,
                'mount_motion_refused': True, 'closed_validator_refused': True,
                'review_guards': review,
                'full_comparison_s': sum(row['full_ns'] for row in comparisons)/1e9,
                'changes_comparison_s': sum(row['changes_ns'] for row in comparisons)/1e9,
                'artifacts': {str(path.relative_to(output)): digest(path) for path in output.rglob('*') if path.is_file()}})
    except BaseException as error:
        install(output/'failure.json', {'error': repr(error), 'completed_cases': len(cases)})
        raise
    finally:
        actual.close()
        oracle.close()


def audit(native, output):
    """Bind successful real-edit proofs and their comparison records to each native arm."""
    roles = {}
    for role in load_json(Path(native)/'result.json')['arms']:
        root = Path(native)/role/'scene-edit-proof'
        receipt = load_json(root/'receipt.json')
        for key, name in (('implementation_sha256', 'native_scene_edit_proof.py'), ('validator_sha256', 'static_scene_validation.py'), ('target_readback_sha256', 'native_target_readback.py')):
            if receipt[key] != digest(Path(__file__).with_name(name)):
                raise ValueError('Native scene edit proof used another implementation')
        for name, checksum in receipt['artifacts'].items():
            if digest(root/name) != checksum:
                raise ValueError('Native scene edit proof artifact changed')
        cases = load_json(root/'cases.json')
        review = load_json(root/'review-guards.json')
        if review != receipt['review_guards'] or not review['passed'] or review['implementation_sha256'] != digest(Path(__file__).with_name('native_scene_review_proof.py')):
            raise ValueError('Native review guard evidence changed')
        comparisons = load_json(root/'comparison.json')
        if (not all(receipt[key] for key in ('passed', 'live_stage_unchanged', 'mount_motion_refused', 'closed_validator_refused'))
                or len(cases) != receipt['cases'] or len(comparisons) != receipt['comparison_reads']
                or any(row['full']['accepted'] != row['changes']['accepted'] for row in cases)):
            raise ValueError('Native scene edit proof has missing or differing verdicts')
        roles[role] = {'receipt_sha256': digest(root/'receipt.json'), 'cases': receipt['cases'],
                       'refused_cases': receipt['refused_cases'], 'comparison_reads': receipt['comparison_reads'],
                       'full_comparison_s': receipt['full_comparison_s'], 'changes_comparison_s': receipt['changes_comparison_s']}
    result = {'schema': 'g2_scene_edit_audit_v1', 'passed': True, 'roles': roles,
              'qualification': 'Real USD edits on isolated compositions of the native stage; no flight mutation or renderer cache'}
    Path(output).mkdir(parents=True, exist_ok=True)
    install(Path(output)/'receipt.json', result)
    return result
