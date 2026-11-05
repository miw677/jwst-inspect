# %% [markdown]
# # A3a: what works, what still needs agreement
# This notebook schedules 30 fresh GPU-generated frames, validates their outputs,
# and then checks draft A3 contracts. Independent images are not sensor episodes.
# Think of a contract as a packing list: name each item, say who may see it,
# and say when it was measured. Passing this notebook checks the packing rules;
# it does not mean Group 3 has agreed to the contents.

# %%
# Load the branch implementation and record reproducible inputs.
import copy, hashlib, importlib.util, json, os, subprocess, unittest
from pathlib import Path
import pandas as pd
import jsonschema
from IPython.display import display, Markdown
from PIL import Image
repo = Path(os.environ['JWST_REPO'])
root = repo / 'benchmark'
fixtures = root / 'interface/fixtures/a3_draft.json'
spec = importlib.util.spec_from_file_location('a3draft', root/'src/validation/validate_a3_draft.py')
a3 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(a3)
g2_spec = importlib.util.spec_from_file_location('g2_16', root/'src/validation/validate_g2_16_contract.py')
g2 = importlib.util.module_from_spec(g2_spec)
g2_spec.loader.exec_module(g2)
def fixture(name): return json.loads(fixtures.read_text())[name]
print('Source commit:', subprocess.check_output(['git','rev-parse','HEAD'],cwd=repo,text=True).strip())
print('Slurm CPU job:', os.environ.get('SLURM_JOB_ID','local'))
results = []
def accepts(name, fn, value):
    result = fn(value)
    assert result['operational_ready'] is False
    results.append({'case':name,'expected':'accept draft','result':'PASS'})
def rejects(name, fn, value):
    try: fn(value)
    except (ValueError, jsonschema.ValidationError) as exc:
        results.append({'case':name,'expected':'reject','result':'PASS'})
        print(name + ': rejected — ' + str(exc).splitlines()[0])
    else: raise AssertionError(name + ': unexpectedly accepted')

# %% [markdown]
# ## 1. Field dictionary: labels on the boxes
# Every inventoried entry has columns for type, units, coordinate frame, provenance,
# availability and intended use; unresolved values remain explicit. This audits
# column coverage, not approval of meanings. The inventory explicitly excludes some writer extensions.

# %%
# Verify required dictionary columns; expose unresolved semantics.
inventory = json.loads((root/'interface/field_definition_inventory_v2_draft.json').read_text())
fields = inventory['fields']
columns = ['field','type','units','coordinate_frame','provenance','availability','intended_use']
assert all(all(k in row for k in columns) for row in fields)
unresolved = [{'field':row['field'],'unresolved_column':k,'placeholder':row.get('placeholder_display',{}).get(k,'Pending definition'),'decision':row['pending_decisions']} for row in fields for k in columns if row[k] in (None,'')]
assert all(row['decision'] for row in unresolved), 'Unexplained missing definition'
print('Unresolved definitions (acceptance gaps, not failed draft structure):')
with pd.option_context('display.max_colwidth', None):
    display(pd.DataFrame(unresolved))
print(inventory['scope'])
print('Inventoried typed entries:', len(fields))
display(pd.DataFrame(fields)[['field','units','coordinate_frame','definition_status']].head(10))
print('Entries carrying pending decisions:', sum(bool(row['pending_decisions']) for row in fields))
pending_rows = [{'field':row['field'],'pending_decision':decision} for row in fields for decision in row['pending_decisions']]
with pd.option_context('display.max_colwidth', None):
    display(pd.DataFrame(pending_rows))

# %% [markdown]
# ## 2. Fresh 30-frame Factory run
# The CPU notebook prepares a new bundle and schedules GPU rendering through
# the existing canonical launcher. The default scene, seed 50, 1080x1080
# resolution unless A3_INSPECTOR_SPEC selects the published native-resolution
# camera. That opt-in profile also applies sourced optics and exposure. RT/PT
# outputs are retained. Image-quality assessment is not run in this task.
# A new attempt is required by default. Explicit evidence-review mode reruns
# checks on a named completed 30-frame run and never claims a new render.

# %%
# Run the real preparation -> GPU generation -> nominal/schema validation path.
import sys
output = Path(os.environ['A3_SMOKE_OUTPUT']).resolve()
assert os.environ.get('SLURM_JOB_ID'), 'Execute in a CPU Slurm allocation'
roots_spec = importlib.util.spec_from_file_location('run_roots', root/'src/generation/run_roots.py')
run_roots = importlib.util.module_from_spec(roots_spec)
roots_spec.loader.exec_module(run_roots)
assert run_roots.refusal(output) is None, run_roots.refusal(output)
sys.path.insert(0, str(root/'src/experiments'))
from rgb_capture_study import run_trial
FRAMES = 30
review_attempt = os.environ.get('A3_REVIEW_ATTEMPT')
evidence_root = Path(review_attempt).resolve() if review_attempt else output
assert run_roots.refusal(evidence_root) is None, run_roots.refusal(evidence_root)
print('Attempt root:', output, '| evidence root:', evidence_root)
inspector_spec = os.environ.get('A3_INSPECTOR_SPEC')
resolution = '1080x1080'
if inspector_spec:
    import yaml
    spec_input = evidence_root/'fresh30/bundle/inspector_spec.yaml' if review_attempt else Path(inspector_spec)
    if review_attempt:
        hashes = json.loads((evidence_root/'fresh30/bundle/source_hashes.json').read_text())
        for name in ('inspector_spec.yaml','inspector_camera_mapping.json'):
            assert hashlib.sha256((evidence_root/'fresh30/bundle'/name).read_bytes()).hexdigest() == hashes[name], name
    published = yaml.safe_load(spec_input.read_text())
    resolution = 'x'.join(map(str,published['camera']['resolution_pixels']))
    print('Published inspector camera:',published['camera'])
parameters = {'frames':FRAMES,'resolution':resolution,'seed':50,
              'sun_scale':0.1,'fill_scale':0.05,'poll_seconds':20}
if inspector_spec:
    parameters['inspector_spec'] = inspector_spec
if review_attempt:
    if (evidence_root/'fresh30/result.json').exists():
        trial = json.loads((evidence_root/'fresh30/result.json').read_text())
    else:
        # Reattach only to an already-recorded job; do not submit a new render here.
        assert (evidence_root/'fresh30/job.json').exists()
        trial = run_trial(repo,evidence_root,'fresh30',{'enabled':True},parameters,check_image_quality=False)
    assert trial['parameters'] == parameters and trial['options'] == {'enabled':True}
    assert '|COMPLETED|0:0|' in trial['accounting']
    print('Evidence review only: no new render; original GPU job',trial['job_id'])
else:
    assert not (output/'fresh30').exists(), 'Use a new attempt; do not reuse prior frames'
    trial = run_trial(repo, output, 'fresh30', {'enabled':True}, parameters,check_image_quality=False)
assert trial['run'] is not None, 'GPU job failed; inspect fresh30/render.log'
run_path = Path(trial['run'])
dataset = run_path/'dataset'
assert trial['launch']['status'] == 'pass'
for name in ('nominal_validation.json','schema_validation.json'):
    report = json.loads((run_path/name).read_text())
    assert report['status'] == 'pass', (name,report)
    print(name + ': PASS')
print('GPU job:',trial['job_id'],'Run:',run_path)

# %% [markdown]
# ## 3. Every frame: completeness, hashes and observation-only packets
# Check 30 unique sequential frame IDs and checkpoint digests, not just a
# selected preview. Both renderers are checked as separate candidate inputs;
# this does not grant permission to use both in a deployed model. The launcher
# already checks schema and nominal depth/mask/box outputs for the batch.
# The candidate packet is built explicitly from RGB, so no answer-key fields
# are copied from Factory metadata. This is still a draft observation view.

# %%
# Validate every new frame and all checkpoint-listed payloads.
expected = {f'{i:04d}' for i in range(FRAMES)}
for prefix,suffix in [('frame_','.json'),('checkpoint_','.json'),('rgb_rt_','.png'),('rgb_pt_','.png')]:
    found = {p.name[len(prefix):-len(suffix)] for p in dataset.glob(prefix+'*'+suffix)}
    assert found == expected, (prefix,found ^ expected)
packets = []
payloads_checked = 0
for i in range(FRAMES):
    frame = json.loads((dataset/f'frame_{i:04d}.json').read_text())
    checkpoint = json.loads((dataset/f'checkpoint_{i:04d}.json').read_text())
    assert frame['frame_id'] == checkpoint['frame_id'] == i
    assert checkpoint['artifacts'], 'Checkpoint must list payloads'
    for name,digest in checkpoint['artifacts'].items():
        asset = (dataset/name).resolve()
        assert asset.is_relative_to(dataset.resolve())
        assert hashlib.sha256(asset.read_bytes()).hexdigest() == digest, name
        payloads_checked += 1
    for renderer in ('rt','pt'):
        sample = dataset/f'rgb_{renderer}_{i:04d}.png'
        with Image.open(sample) as image:
            width,height = image.size
            assert image.mode in ('RGB','RGBA') and (width,height)==tuple(map(int,parameters['resolution'].split('x')))
            encoding = 'rgb8' if image.mode=='RGB' else 'rgba8'
        packet = fixture('observation')
        packet['routing'].update(sample_id=run_path.name+f'/frame-{i:04d}',renderer=renderer)
        packet['model_inputs']['rgb'].update(asset_ref=sample.name,width=width,height=height,encoding=encoding)
        assert a3.validate_observation(packet)['operational_ready'] is False
        packets.append(packet)
(output/'fresh_observation_candidates.json').write_text(json.dumps(packets,indent=2)+'\n')
observation = packets[0]
sample = dataset/'rgb_rt_0000.png'
accepts('fresh RGB candidate packet',a3.validate_observation,observation)
print(f'{FRAMES} unique frames; {payloads_checked} checkpoint payload hashes; {len(packets)} candidate packets: PASS')
print(json.dumps(observation,indent=2))
with Image.open(sample) as image:
    preview = image.copy(); preview.thumbnail((500,500)); display(preview)
# Verify actual written optics and capture receipts against the pinned mapping.
if inspector_spec:
    import math
    mapping = json.loads((evidence_root/'fresh30/bundle/inspector_camera_mapping.json').read_text())
    assert mapping['source_sha256'] == hashlib.sha256((evidence_root/'fresh30/bundle/inspector_spec.yaml').read_bytes()).hexdigest()
    for i in range(FRAMES):
        record = json.loads((dataset/f'frame_{i:04d}.json').read_text())
        actual = record['cameras']['/World/CameraRig/Camera']['intrinsics']
        for key,wanted in mapping['usd'].items():
            values = wanted if isinstance(wanted,list) else [wanted]
            measured = actual[key] if isinstance(actual[key],list) else [actual[key]]
            assert len(values)==len(measured) and all(math.isclose(a,b,rel_tol=1e-5,abs_tol=1e-7) for a,b in zip(values,measured)), (i,key,measured,values)
        for renderer in ('rt','pt'):
            receipt = json.loads((dataset/f'rgb_{renderer}_{i:04d}_capture_settings.json').read_text())
            for phase in ('before_capture','after_capture'):
                for key,value in mapping['capture_settings'].items():
                    assert math.isclose(receipt[phase]['settings'][key],value,rel_tol=1e-5), (i,phase,key)
    print('Inspector reference optics/exposure verified on all 30 frames; flight mount integration remains pending.')
    display(pd.DataFrame([{'definition':key,'source_value':str(value)} for key,value in mapping['usd'].items()]))
for key in ('true_camera_pose','perfect_depth','semantic_labels','randomization_seed','new_sensor'):
    leaked = copy.deepcopy(observation); leaked['model_inputs'][key] = [1,2,3]
    rejects('forbidden input: '+key, a3.validate_observation, leaked)

# %% [markdown]
# ## 4. Timing: photographed, delivered, used
# Independent views remain untimed: unknown is null, not a made-up zero.
# The next timed example is invented test data: acquired at 1.000 s, arrived
# at 1.020 s, used at 1.030 s. Its 20 ms latency and 50 ms age limit are test
# numbers, not Group 3 requirements. Invalid timing must be rejected.

# %%
# Exercise accepted placeholders and explicit rejection cases.
independent = fixture('independent_views')
timed = fixture('temporal_sequence')
accepts('honest independent-view placeholders',a3.validate_temporal,independent)
accepts('authored timed fixture',a3.validate_temporal,timed)
print(json.dumps(independent,indent=2))
for name,key,value in [('wrong latency','latency_ns',0),('stale observation','max_age_ns',1),('invalid available channel','valid',False),('arrival after decision','arrival_time',{'sec':2,'nanosec':0})]:
    broken = copy.deepcopy(timed); broken['channels']['rgb'][key] = value
    rejects(name,a3.validate_temporal,broken)
broken = copy.deepcopy(independent); broken['channels']['rgb']['latency_ns'] = 0
rejects('invented timing for an unavailable sensor',a3.validate_temporal,broken)
# Generate visible timestamps for a proposed schedule, not for the independent images.
def stamp(value): return {'sec':value//1_000_000_000,'nanosec':value%1_000_000_000}
demo_sequence = []
for index in range(30):
    proposed = copy.deepcopy(timed)
    acquired = 1_000_000_000 + index*100_000_000
    proposed.update(step_index=index,decision_time=stamp(acquired+30_000_000))
    proposed['channels']['rgb'].update(acquisition_time=stamp(acquired),arrival_time=stamp(acquired+20_000_000))
    demo_sequence.append(proposed)
assert a3.validate_sequence(demo_sequence)['operational_ready'] is False
if inspector_spec:
    assert 10 <= published['camera']['maximum_rate_hz']
(output/'proposed_timing_sequence.json').write_text(json.dumps(demo_sequence,indent=2)+'\n')
print('30-step authored timing demo: proposed 10 Hz, 20 ms delay, 50 ms age bound. Not measured, approved, or attached to independent renders.')
display(pd.DataFrame([{'step':r['step_index'],'acquisition_s':a3.ns(r['channels']['rgb']['acquisition_time'])/1e9,'arrival_s':a3.ns(r['channels']['rgb']['arrival_time'])/1e9,'decision_s':a3.ns(r['decision_time'])/1e9} for r in demo_sequence]))
second = copy.deepcopy(timed); second['step_index'] = 1
second['decision_time']['nanosec'] += 100_000_000
for key in ('acquisition_time','arrival_time'): second['channels']['rgb'][key]['nanosec'] += 100_000_000
accepts('authored two-step sequence',a3.validate_sequence,[timed,second])
second['clock']['reset_id'] = 'different-clock-reset'
rejects('cross-reset sequence',a3.validate_sequence,[timed,second])
rejects('unapproved operational use',lambda _: a3.require_operational_contract(),None)
display(pd.DataFrame(results))

# %% [markdown]
# ### 4.1 G2-16 Interface Packet: Receiver Acceptance Pending
# Validate the measurement-owner-approved interface separately from the historical draft examples. Keep current independent renders untimed; the mission packet remains an authored contract fixture.

# %%
# Exercise the interface packet and retain its machine-readable readiness verdict.
mission_packet_path = root/'interface/fixtures/g2_16_example_mission_packet.json'
mission_packet = json.loads(mission_packet_path.read_text())
g2_verdict = g2.validate_packet(mission_packet)
assert g2_verdict['interface_valid'] is True
assert g2_verdict['operational_ready'] is False
print(f"G2-16 packet validation finished with status={g2_verdict['status']}, contract={g2_verdict['contract']}, interface_status={g2_verdict['interface_status']}, producer_status={g2_verdict['producer_status']}, receiver_status={g2_verdict['receiver_status']}, operational_status={g2_verdict['operational_status']}")
display(pd.DataFrame([{
    'image_id': mission_packet['camera_observation']['image_id'],
    'capture_time': mission_packet['camera_observation']['capture_time'],
    'pose_valid': mission_packet['pose_estimate']['valid'],
    'damage_count': len(mission_packet['damage_estimates']),
}]))

# %% [markdown]
# ## 5. Run the existing regression tests
# These tests provide draft-contract regression evidence. They do not replace
# Chi Chun's expanded measurement/corruption checks, Group 3 receiver
# integration or B1 repeatability.

# %%
# Fail notebook execution if any regression test fails.
suite = unittest.TestSuite([
    unittest.defaultTestLoader.discover(str(root/'tests'),pattern='test_a3_*.py'),
    unittest.defaultTestLoader.discover(str(root/"tests"),pattern="test_g2_16_*.py"),
    unittest.defaultTestLoader.discover(str(root/"tests"),pattern="test_a3b_*.py"),
])
run = unittest.TextTestRunner(verbosity=2).run(suite)
assert run.wasSuccessful() and run.testsRun >= 20
summary = {'draft_smoke_cases':len(results),'draft_smoke_passed':len(results), 'regression_tests':run.testsRun,'regression_passed':run.wasSuccessful(), 'generated_this_execution':not bool(review_attempt),'generation_evidence_root':str(evidence_root),'inspector_camera_spec':inspector_spec,'inspector_camera_verified':bool(inspector_spec),'authored_timing_steps':len(demo_sequence),'fresh_frames':FRAMES,'candidate_packets':len(packets),'checkpoint_payloads_verified':payloads_checked,'gpu_job':trial['job_id'],'generation_and_contract_checks':'pass','image_quality_checked':False,'g2_16_interface_valid':g2_verdict['interface_valid'],'interface_status':g2_verdict['interface_status'],'producer_status':g2_verdict['producer_status'],'receiver_status':g2_verdict['receiver_status'],'operational_status':g2_verdict['operational_status'],'group3_loader_integrated':False,'a3a_verdict':'Incomplete interface revision; Group 3 receiver acceptance remains pending'}
print(json.dumps(summary,indent=2))
output = Path(os.environ['A3_SMOKE_OUTPUT'])
(output/'smoke_summary.json').write_text(json.dumps(summary,indent=2)+'\n')
inputs = list((root/'interface').glob('*.json')) + [root/'interface/measurement_register_v1.yaml', fixtures, mission_packet_path] + [root/'src/validation/validate_a3_draft.py',root/'src/validation/validate_g2_16_contract.py',Path(__file__) if '__file__' in globals() else root/'notebooks/diagnostics/a3_contract_smoke.py',sample]
if inspector_spec:
    inputs += [evidence_root/'fresh30/bundle'/name for name in ('inspector_spec.yaml','inspector_camera_mapping.json','source_hashes.json')]
(output/'input_hashes.json').write_text(json.dumps({str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in inputs},indent=2)+'\n')

# %% [markdown]
# ## 6. A3a run verdict
# Image-quality assessment belongs to B2/G2-03 and is not run by this notebook.
# RGB generation, dimensions, output integrity and contract checks remain in scope.

# %%
# Record the contract/integration result without invoking any quality thresholds.
summary['a3a_smoke_status'] = 'pass'
summary['image_quality_gates_a3a'] = False
(output/'smoke_summary.json').write_text(json.dumps(summary,indent=2)+'\n')
print(json.dumps(summary,indent=2))
print('A3a smoke: PASS. Image-quality assessment was not run.')


# %% [markdown]
# ## 6.1 Provisional A3b handoff: what Group 3 receives
# Set A3B_HANDOFF_BUNDLE to the prepared sample directory to run this section.
# The images are available, but sensor timestamps and pose estimates are not.
# The temporal sidecar describes absence of a timed stream, not a missing image.
# We provide this proposal first; Group 3 can load it and request contract changes.
# This run is a producer self-check, not Group 3 acceptance or a timed mission.

# %%
# Reuse the handoff checker; keep its receipt outside the immutable package.
handoff_setting = os.environ.get('A3B_HANDOFF_BUNDLE')
summary['a3b_handoff_status'] = 'not_run'
if handoff_setting:
    handoff = Path(handoff_setting).resolve()
    manifest_path = handoff/'manifest.json'
    manifest_sha = hashlib.sha256(manifest_path.read_bytes()).hexdigest()
    expected_sha = os.environ.get('A3B_EXPECTED_MANIFEST_SHA256', manifest_sha)
    receipt_path = output/'a3b_producer_receipt.json'
    checker = root/'src/experiments/a3b_handoff.py'
    command = [sys.executable, str(checker), 'check', '--bundle', str(handoff),
               '--expected-manifest', expected_sha, '--receipt', str(receipt_path),
               '--purpose', 'producer_self_check']
    print('Starting ten-frame handoff self-check:', handoff)
    checked = subprocess.run(command, check=True, capture_output=True, text=True)
    print(checked.stdout)
    receipt = json.loads(receipt_path.read_text())
    assert receipt['status'] == 'pass' and receipt['frames_loaded'] == 10
    assert receipt['purpose'] == 'producer_self_check' and receipt['receiver_acceptance'] == 'pending'
    manifest = json.loads(manifest_path.read_text())
    handoff_samples = json.loads((handoff/'samples.json').read_text())
    source_map = json.loads((handoff/'source_mapping.json').read_text())
    calibration = json.loads((handoff/'calibration/inspector_camera_mapping.json').read_text())
    display(Markdown('**Ten real images; no invented sensor times.** Only decoded RGB pixels are candidate model input. Calibration, source IDs and audit records remain metadata.'))
    rows = []
    for item, origin in zip(handoff_samples, source_map['frames']):
        rgb = item['observation']['model_inputs']['rgb']
        rows.append({'source_frame': origin['frame_index'], 'image': rgb['asset_ref'],
                     'image_available': True,
                     'acquisition_time': 'Unknown (not recorded)' if item['temporal']['channels']['rgb']['acquisition_time'] is None else item['temporal']['channels']['rgb']['acquisition_time'],
                     'pose_estimate': 'not supplied', 'source_sha256': origin['image_sha256'][:12]})
    display(pd.DataFrame(rows))
    print('Pinned calibration source SHA256:', calibration['source_sha256'])
    display(pd.DataFrame([{'reference': 'published inspector camera',
                          'resolution': str(calibration['resolution']),
                          'flight_mount_applied': calibration['mount_applied_to_flight_body']}]))
    for item in handoff_samples[:3]:
        asset = handoff/'images'/item['observation']['model_inputs']['rgb']['asset_ref']
        with Image.open(asset) as image:
            thumbnail = image.copy()
            thumbnail.thumbnail((400, 320))
            display(thumbnail)
    display(pd.DataFrame([{'check': 'producer load/check', 'status': receipt['status'],
                          'actor': receipt['actor'], 'frames': receipt['frames_loaded'],
                          'files_verified': receipt['files_verified'],
                          'Group 3 receipt': 'pending', 'contract agreement': 'pending'}]))
    summary.update(a3b_handoff_status='pass', a3b_frames_loaded=receipt['frames_loaded'],
                   a3b_manifest_sha256=receipt['manifest_sha256'],
                   a3b_receipt=str(receipt_path), a3b_receiver_acceptance='pending')
    hashes_path = output/'input_hashes.json'
    hashes = json.loads(hashes_path.read_text())
    for path in (checker, manifest_path, receipt_path):
        hashes[str(path)] = hashlib.sha256(path.read_bytes()).hexdigest()
    hashes_path.write_text(json.dumps(hashes, indent=2)+'\n')
    print('Handoff self-check finished. Group 3 must run its own receiving check; agreement follows handoff.')
else:
    print('A3b handoff not run: set A3B_HANDOFF_BUNDLE to a prepared sample directory.')
_ = (output/'smoke_summary.json').write_text(json.dumps(summary, indent=2)+'\n')

# %% [markdown]
# ## 7. Verdict and ownership
# CPA A3a is the completion guide. Alignment references provide fuller
# descriptions: G2-01 Synthetic Schema v1; G2-16 Mission Measurements and
# Observation Privilege Specification. G2-03 Sensor Model and Output Validation
# Suite and G2-18 Temporal Sensor and Telemetry Dataset identify broader work
# owned by Chi Chun; their full acceptance is not silently added to A3a.
# **Incomplete G2-16 interface revision.** The interface structure is approved,
# the producer is fixture-only, receiver acceptance is pending and operational
# status is not ready. The notebook cannot claim that Group 3 invokes the
# validator until its receiving adapter produces a retained acceptance receipt.
#
# | Work | Status / owner |
# |---|---|
# | Fresh 30-frame generation, nominal/schema checks and A3 draft packets | See executed A3a summary; image quality not assessed |
# | Versioned draft schemas and basic rejecting fixtures | Implemented and smoke-tested |
# | Complete field semantics, including writer extensions | Crystal + Chi Chun reconciliation pending |
# | Allowed model channels and calibration | G2-16 v1 measurement-owner approved; Group 3 acceptance pending |
# | Clock, latency/age and missing-data behavior | G2-16 v1 measurement-owner approved; operating values remain scenario-configured and receiver acceptance pending |
# | Expanded rejection / measurement tests | Implemented in `test_g2_16_contract.py`; physical accuracy remains G2-03 |
# | Ten-frame provisional handoff producer self-check | Optional section 6.1; see executed result |
# | Group 3 receiving-side receipt and agreement | Pending; a producer check is not receiver acceptance |
# | Two independent 1,000-frame repeatability runs | B1, not demonstrated here |
#
# See `benchmark/docs/a3_contract_research.md` for primary sources and
# `benchmark/docs/a3a_acceptance_and_smoke.md` for the acceptance boundary.
