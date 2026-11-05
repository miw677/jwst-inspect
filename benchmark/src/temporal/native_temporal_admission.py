"""Bind pre-generation temporal enrollment before the real native application starts."""
import os

from handoff import install
from native_operating_profile import specification
from native_temporal import admit as admit_enrollment
from sensor_operating_profile import absolute_reference, read_operating_profile


def admit(args, admission):
    """Freeze source identities and the original split before executing any trajectory."""
    profile_path = os.environ['G2_OPERATING_PROFILE']
    profile = read_operating_profile(profile_path)
    if set(profile['roles']) != set(admission['protocol']['arms']) or admission['settings']['max_age_ns'] != profile['max_age_ns']['value']:
        raise ValueError('Temporal operating profile changed native roles or freshness')
    if absolute_reference(os.environ['G2_SENSOR_PROXY_PROFILE']) != profile['proxy_profile']:
        raise ValueError('Temporal proxy profile differs from enrollment')
    enrollment_path = os.environ['G2_TEMPORAL_ENROLLMENT']
    enrollment = admit_enrollment(enrollment_path, args.output, profile_path, admission)
    from handoff import digest
    if 'exposure' in enrollment:
        import native_exposure
        if getattr(args, 'exposure_adapter_sha256', None) != digest(native_exposure.__file__):
            raise ValueError('Exposure enrollment requires the registered native renderer adapter')
        if args.probe_steps is None and 'healthy_telemetry' not in enrollment:
            raise ValueError('Exposure full flight requires healthy telemetry realization; only a bounded native probe is admitted')
    elif getattr(args, 'exposure_adapter_sha256', None) is not None:
        raise ValueError('Native exposure adapter requires an exposure family enrollment')
    if 'healthy_telemetry' in enrollment:
        import native_healthy
        from healthy_realization import inputs
        if getattr(args, 'healthy_adapter_sha256', None) != digest(native_healthy.__file__):
            raise ValueError('Healthy enrollment requires the registered native telemetry adapter')
        inputs(enrollment)
    elif getattr(args, 'healthy_adapter_sha256', None) is not None:
        raise ValueError('Healthy native adapter requires prospective telemetry enrollment')
    if 'controls' in enrollment:
        from native_independent_controls import inputs
        inputs(enrollment)
    from native_operating_profile import __file__ as operating_source
    receipt = {'schema': 'g2_native_operating_admission_v1', 'profile': absolute_reference(profile_path),
               'specifications': {role: absolute_reference(specification(profile_path, profile, role)) for role in profile['roles']},
               'native_admission': absolute_reference(args.output/'admission.json'), 'probe_steps': args.probe_steps,
               'implementation_sha256': digest(operating_source), 'require_alignment': True,
               'temporal_enrollment': absolute_reference(enrollment_path),
               'qualification': 'Conditional benchmark timing policy with prospective development lineage; no detector or full-flight safety claim'}
    install(args.output/'operating-admission.json', receipt)
    print(f'Operating native temporal admission enrollment={enrollment_path} probe_steps={args.probe_steps}', flush=True)
    return receipt
