"""Explicit EVAL016 identity/reset guard, called by both full auditors."""
from pathlib import Path
import hashlib,json
CASE_SHA='9ccc153e951dbb926c879a65d8457d7e2cf5d4bd7049b6804d7dfc5dd5db69cd'
ZERO_SHA='80a5e76fa07b82fbfb496c316f575cc950db57de281ac5ed66b501c5ef5d4f4a'
def validate_case(run):
 import numpy as np
 run=Path(run);case_path=Path(__file__).with_name('case-contract.json')
 assert hashlib.sha256(case_path.read_bytes()).hexdigest()==CASE_SHA
 case=json.loads(case_path.read_text());args=json.loads((run/'arguments.json').read_text())
 assert args['start_view']==case['start_view']==139 and args['seed']==case['seed']==2026101802
 assert args['initial_home']==case['home_m']==[4.063208754722529,-16.080085626968252,13.283687289421016]
 assert args['scenario']==case['case_id'] and args['initial_known_fraction']==0
 assert args['controller']=='ppo' and args['action_selection']=='argmax' and args['task_kind']=='image'
 assert args['semantic_model']=='adapted' and args['semantic_device']=='cuda' and args['feedback_mode']=='enabled'
 assert args['aa_mode']==4 and args['acquisition_steps']==4 and float(args['wall_limit_s'])==3600
 snapshot=run/'source-snapshot';manifest=json.loads((snapshot/'manifest.json').read_text())
 name=Path(args['initial_coverage']).name;entry=next(x for x in manifest if x['name']==name)
 path=snapshot/entry.get('path',entry['name']);assert hashlib.sha256(path.read_bytes()).hexdigest()==entry['sha256']==ZERO_SHA
 with np.load(path,allow_pickle=False) as reset:
  assert reset['initial_seen'].dtype==np.bool_ and not reset['initial_seen'].any()
 assert hashlib.sha256((snapshot/'executed-checkpoint.pt').read_bytes()).hexdigest()=='5ef0bfa87c957cf8e1d98958e0cac323424f398635dd88279bad4c3b874d70e8'
 return case
