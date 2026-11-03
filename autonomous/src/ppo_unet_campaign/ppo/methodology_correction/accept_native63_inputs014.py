"""Join completed independent native63 checks; never render, infer or replay."""
from pathlib import Path
from datetime import datetime, timezone
import hashlib, json

HERE = Path(__file__).resolve().parent
NODE = HERE.parents[1] / 'perception/methodology-correction-001'

def read(path): return json.loads(Path(path).read_bytes())
def sha(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()
def ref(path):
    path = Path(path)
    return dict(path=str(path.resolve()), sha256=sha(path), bytes=path.stat().st_size)
def check_ref(value):
    path = Path(value['path'])
    assert path.is_file() and sha(path) == value['sha256']
    if 'bytes' in value: assert path.stat().st_size == value['bytes']

def main():
    output = HERE / 'I4-NATIVE63-INPUT-ACCEPTANCE-014.json'
    assert not output.exists()
    numeric = HERE / 'native161-independent014/ALL63-PT-NUMERIC-COMPLETE.json'
    n = read(numeric)
    assert all(n[k] is True for k in ['all63_PT_compact_complete',
        'all126_raw_arrays_complete', 'all63_original_camera_checks_pass',
        'all63_full_fixed_RGB_encodings_pass', 'first3_original_bytes_reused_verified'])
    raster = HERE / 'NATIVE63-RASTER-TECHNICAL-CHECK-014.json'
    r = read(raster)
    assert all(r[k] is True for k in ['all63_raster_original_camera_units_compact_checks_pass',
        'all189_raster_raw_arrays_pass', 'all63_full_raster_RGB_encodings_within_original_one_count'])
    assert [f['capture_index'] for f in r['frames']] == list(range(63))
    visual_paths = [HERE/name for name in [
        'NATIVE-PAIRED-FIRST40-IMAGE-REVIEW-014.json',
        'NATIVE-PAIRED-40-49-IMAGE-REVIEW-014.json',
        'NATIVE-PAIRED-50-59-IMAGE-REVIEW-014.json',
        'NATIVE-PAIRED-60-62-IMAGE-REVIEW-014.json']]
    frames = []
    for path in visual_paths:
        v = read(path)
        assert any(value is True and key.endswith('panels_visually_reviewed') for key,value in v.items())
        for key in ['sheet', 'source_sidecar']:
            if key in v: check_ref(v[key])
        for sheet in v.get('sheets', []):
            check_ref(sheet['sheet'] if 'sheet' in sheet else sheet)
        frames.extend(v['frames'])
    assert [f['capture_index'] for f in frames] == list(range(63))
    cohort = NODE / 'MISSION-COHORT-134.json'
    binding = read(HERE/'NATIVE63-COHORT-BINDING-014.json')
    assert sha(cohort) == binding['cohort_sha256'] == '355c3bfe3de4899b9435a3725b5c989f055879dcf0c25cd9533665a22cf73825'
    assert binding['all63_metadata_camera_intrinsic_body_joins_exact'] is True
    ptroot = NODE / 'mission138-aggregate/mission-pt134'
    rr = NODE / 'mission139-raster-compact/retained/mission-raster134'
    pm, rm = read(ptroot/'MANIFEST.json'), read(rr/'MANIFEST.json')
    assert len(pm['frames']) == len(rm['frames']) == 63
    assert pm['mission_cohort_sha256'] == rm['mission_cohort_sha256'] == sha(cohort)
    evidence = [numeric, raster, cohort, HERE/'NATIVE63-COHORT-BINDING-014.json',
        NODE/'MISSION-PT-PRODUCER-160.json', ptroot/'MANIFEST.json', rr/'MANIFEST.json', *visual_paths]
    for i, f in enumerate(frames):
        p, q = pm['frames'][i], rm['frames'][i]
        assert p['capture_index'] == q['capture_index'] == i
        for root, row, key, expected in [(ptroot,p,'rgb.png',f['PT_RGB_sha256']),
                (rr,q,'rgb.png',f['raster_RGB_sha256'])]:
            info = row['files'][key]
            assert info['sha256'] == expected and sha(root/info['path']) == expected
        assert r['frames'][i]['RGB_sha256'] == f['raster_RGB_sha256']
        compact = HERE/f'native161-independent014/compact/capture-{i:06d}.json'
        c = read(compact)
        assert c['actual_original_camera_check']['original_tolerances_pass'] is True
        assert sha(compact) == f['camera_compact_check_sha256']
        for key in ['HdrColor.npy', 'distance_to_camera.npy']:
            path = HERE/f'native161-independent014/raw/capture-{i:06d}-{key}.json'
            raw = read(path)
            assert raw['raw_sha256'] == p['files'][key]['sha256']
            if key == 'HdrColor.npy':
                assert raw['all_HDR_finite'] and raw['full_fixed_RGB_encoding_mismatch_channels'] == 0
            else:
                assert raw['all_foreground_depth_finite_positive'] is True
            evidence.append(path)
        evidence.append(compact)
    portability = []
    for i in [10,31,62]:
        path = HERE/f'NATIVE-RUNTIME-VIEW{i}-CHECK-014.json'
        feature = HERE/f'NATIVE-RUNTIME-VIEW{i}-FEATURE-REVIEW-014.json'
        p, v = read(path), read(feature)
        assert p['retained_pair_numeric_hard_gates_pass'] is True
        assert p['same_original_camera_join_verified'] is True
        assert v['plain_full_pair_sheet_reviewed'] is True
        assert v.get('all_visible_native_and_exact_model_RGB_gates_pass',
            v.get('all_visible_class_native_and_model_RGB_gates_pass')) is True
        check_ref(v['comparison'])
        portability.extend([ref(path),ref(feature)])
    result = dict(schema='i4-native63-paired-camera-input-acceptance-v1',
        utc=datetime.now(timezone.utc).isoformat(),
        decision='ACCEPT_ALL63_PAIRED_ORIGINAL_CAMERA_INPUTS_FOR_FIXED_TRACE_REPLAY',
        all63_pairs_accepted=True, capture_indices=list(range(63)),
        mission_cohort_sha256=sha(cohort),
        all_original_cameras_units_sources_profiles_raw_and_visual_checks_pass=True,
        no_pose_substitution_or_pixel_exclusions=True,
        same_camera_runtime_portability_views10_31_62_accepted=True,
        frames=[dict(capture_index=f['capture_index'],raster_RGB_sha256=f['raster_RGB_sha256'],
            pt_RGB_sha256=f['PT_RGB_sha256'],native_GT_mismatch_pixels=f['native_GT_mismatch_pixels']) for f in frames],
        native_GT_mismatch_pixels_total=sum(f['native_GT_mismatch_pixels'] for f in frames),
        evidence=[ref(p) for p in evidence], portability_evidence=portability,
        scope='Paired original63 input qualification for descriptive fixed-trace replay only; predictions and actor execution remain separate gates.',
        no_new_flight_or_navigation_gain=True, qualified_actor_replay_completed=False)
    output.write_text(json.dumps(result,indent=2,allow_nan=False)+'\n',encoding='utf-8')
    print(json.dumps(ref(output)))

if __name__ == '__main__': main()
