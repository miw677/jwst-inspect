"""Exercise composition invalidation and stale-result refusals on native USD stages."""
from pathlib import Path

from handoff import digest, install
from static_scene_validation import StaticSceneValidation


def run(stage, session, prim, actual, check, output, shift, sample_time):
    """Retain real composition edits and explicitly injected listener failure evidence."""
    from pxr import Sdf, Usd
    output = Path(output)
    child = stage.DefinePrim(prim.GetPath().AppendChild('CompositionProof'), 'Xform')
    variants = child.GetVariantSets().AddVariantSet('validationProof')
    for name, animated in (('static', False), ('animated', True)):
        variants.AddVariant(name)
        variants.SetVariantSelection(name)
        with variants.GetVariantEditContext():
            attr = child.CreateAttribute('benchmark:compositionProbe', Sdf.ValueTypeNames.Double, custom=True)
            attr.Set(shift, sample_time if animated else Usd.TimeCode.Default())
    variants.SetVariantSelection('static')
    check('variant_static')
    variants.SetVariantSelection('animated')
    check('variant_animated', True)
    variants.SetVariantSelection('static')
    check('variant_restored')
    stage.RemovePrim(child.GetPath())
    layer_path = output/'composition-source.usda'
    source = Usd.Stage.CreateNew(str(layer_path))
    source_prim = source.DefinePrim('/CompositionProof', 'Xform')
    source.SetDefaultPrim(source_prim)
    attr = source_prim.CreateAttribute('benchmark:compositionProbe', Sdf.ValueTypeNames.Double, custom=True)
    attr.Set(shift, sample_time)
    source.GetRootLayer().Save()
    child = stage.DefinePrim(prim.GetPath().AppendChild('CompositionProof'), 'Xform')
    child.GetReferences().AddReference(str(layer_path))
    check('reference_animated', True)
    child.GetReferences().ClearReferences()
    check('reference_removed')
    child.GetPayloads().AddPayload(str(layer_path))
    stage.Load(child.GetPath())
    check('payload_loaded', True)
    stage.Unload(child.GetPath())
    check('payload_unloaded')
    stage.Load(child.GetPath())
    check('payload_reloaded', True)
    attr.ClearAtTime(sample_time)
    source.GetRootLayer().Save()
    check('payload_animation_removed')
    disk = Sdf.Layer.CreateAnonymous('g2-reload-edit.usda')
    disk.ImportFromString(source.GetRootLayer().ExportToString())
    disk.SetTimeSample(attr.GetPath(), sample_time.GetValue(), shift)
    disk.Export(str(layer_path))
    source.GetRootLayer().Reload(True)
    check('layer_reloaded_animated', True)
    stage.RemovePrim(child.GetPath())
    check('composition_removed')
    guards = {}

    def refuse(name, action, expected):
        try:
            action()
        except ValueError as error:
            if expected not in str(error):
                raise
            guards[name] = {'refused': True, 'error': str(error)}
            print(f'Native scene review guard={name} refused={True} error={error}', flush=True)
        else:
            raise ValueError(f'Native scene review accepted stale state: {name}')

    class EditingValidation(StaticSceneValidation):
        def _check_attribute(self, candidate):
            super()._check_attribute(candidate)
            if not getattr(self, 'edited', False):
                self.edited = True
                prim.CreateAttribute('benchmark:duringValidation', Sdf.ValueTypeNames.Double, custom=True).Set(shift)

    class FailingListener(StaticSceneValidation):
        def _record_changes(self, notice, sender):
            super()._record_changes(notice, sender)
            raise RuntimeError('Deliberate listener fault during real USD notice delivery')

    class FailingDuringValidation(FailingListener, EditingValidation):
        pass

    editing = EditingValidation(stage)
    failing = FailingListener(stage)
    revoked = StaticSceneValidation(stage)
    try:
        failing.check()
        revoked.check()
        refuse('edit_during_scan', editing.check, 'Scene changed while')
        refuse('listener_exception', failing.check, 'listener failed')
        prim.RemoveProperty('benchmark:duringValidation')
        during = FailingDuringValidation(stage)
        try:
            refuse('listener_failure_during_scan', during.check, 'listener failed')
        finally:
            during.close()
        revoked.listener.Revoke()
        refuse('listener_revoked', revoked.check, 'closed')
        prim.RemoveProperty('benchmark:duringValidation')
        check('in_validation_edit_removed')
        replacement_session = Sdf.Layer.CreateAnonymous('g2-reopened-proof.usda')
        replacement_session.ImportFromString(session.ExportToString())
        replacement = Usd.Stage.Open(stage.GetRootLayer(), replacement_session)
        actual.stage = replacement
        try:
            refuse('readback_stage_replaced', actual.read, 'stage replaced')
        finally:
            actual.stage = stage
        editing.stage = replacement
        refuse('validator_stage_replaced', editing.check, 'stage replaced')
        fresh = StaticSceneValidation(replacement)
        try:
            first = fresh.check()
            if first['mode'] != 'full' or first['prims'] <= 0 or first['attributes'] <= 0:
                raise ValueError('Reopened stage omitted its fresh full scan')
            guards['reopened_fresh_scan'] = first
        finally:
            fresh.close()
    finally:
        editing.close()
        failing.close()
        revoked.close()
    result = {'schema': 'g2_scene_review_proof_v1', 'passed': True, 'guards': guards,
              'implementation_sha256': digest(__file__),
              'qualification': 'Native composition edits; explicit fault injection uses actual USD notices and attribute traversal'}
    install(output/'review-guards.json', result)
    return result
