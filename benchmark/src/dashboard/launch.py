"""Start a personal, loopback-only dashboard in a Slurm CPU allocation."""
import argparse
import getpass
import json
import os
from pathlib import Path
import shlex
import shutil
import subprocess
import sys
import time
import uuid
from .config import ROOT, load_config

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--status',type=Path,help='Print access instructions from an existing launch receipt; submit nothing')
    parser.add_argument('--config',type=Path)
    parser.add_argument('--overlay',type=Path)
    parser.add_argument('--directory',type=Path,default=Path('/data/scratch')/getpass.getuser()/'benchmark/dashboard')
    parser.add_argument('--ssh-host',default=getpass.getuser()+'@jwst-ws')
    parser.add_argument('--port',type=int,default=0,help='0 selects an available workstation port')
    parser.add_argument('--time-limit',default='02:00:00')
    parser.add_argument('--enable-dataset-capture',action='store_true')
    parser.add_argument('--enable-lighting-probe',action='store_true')
    args=parser.parse_args()
    if args.status:
        record=json.loads(args.status.read_text())
        import re
        text=Path(record['log']).read_text() if Path(record['log']).exists() else ''
        match=re.search(r'Dashboard ready at http://127.0.0.1:(\d+)',text)
        state=subprocess.run(['squeue','-h','-j',str(record['job_id']),'-o','%T'],capture_output=True,text=True,check=True).stdout.strip()
        print('Server job '+str(record['job_id'])+': '+(state or 'not active'))
        if state=='RUNNING' and match:
            port=int(match.group(1))
            print(shlex.join(['ssh','-N','-o','ExitOnForwardFailure=yes','-L',f'{port}:127.0.0.1:{port}',record['ssh_host']]))
            print(f'Open http://127.0.0.1:{port}/')
        else:print('Check server log: '+record['log'])
        return 0
    if sys.platform!='linux' :parser.error('Run this launcher on the workstation through SSH')
    if not 0<=args.port<=65535:parser.error('Port must be 0–65535')
    if not shutil.which('sbatch'):parser.error('Slurm sbatch is required')
    root=args.directory.expanduser().resolve()
    root.mkdir(parents=True,exist_ok=True,mode=0o700)
    config=args.config.expanduser().resolve() if args.config else root/'config.json'
    overlay=args.overlay.expanduser().resolve() if args.overlay else root/'data.json'
    for explicit in (args.config,args.overlay):
        if explicit is not None and not explicit.expanduser().is_file():parser.error('Explicit config/overlay does not exist: '+str(explicit))
    for path,template in ((config,ROOT/'configs/g2_dashboard.json'),(overlay,ROOT/'configs/g2_dashboard.local.example.json')):
        if not path.exists():
            if path in (args.config,args.overlay):parser.error('Explicit config/overlay does not exist')
            with path.open('x') as stream:stream.write(template.read_text())
    load_config(config,overlay)
    check=subprocess.run([sys.executable,'-m','dashboard.jobs','check','--config',str(config),'--overlay',str(overlay)],capture_output=True,text=True)
    (root/'readiness.json').write_text(check.stdout or check.stderr)
    if check.returncode:
        print('Rendering dependencies need configuration; see '+str(root/'readiness.json'),flush=True)
        if args.enable_dataset_capture or args.enable_lighting_probe:
            parser.error('Resolve readiness failures before enabling capture/probes. Read-only launch remains available.')
    launch=root/('server_'+uuid.uuid4().hex[:12]);launch.mkdir(mode=0o700)
    command=[sys.executable,'-u','-m','dashboard.app','--config',str(config),'--overlay',str(overlay),'--port',str(args.port)]
    if args.enable_dataset_capture:command.append('--enable-dataset-capture')
    if args.enable_lighting_probe:command.append('--enable-lighting-probe')
    script=launch/'server.sh'
    script.write_text('#!/bin/bash\nset -euo pipefail\ncd '+shlex.quote(str(ROOT.parent))+'\nexport PYTHONPATH='+shlex.quote(str(ROOT/'src'))+'\nexec '+shlex.join(command)+'\n')
    result=subprocess.run(['sbatch','--parsable','--partition=cpu','--cpus-per-task=2','--mem=2G','--time='+args.time_limit,'--job-name=g2-dashboard','--output='+str(launch/'server.log'),str(script)],capture_output=True,text=True)
    if result.returncode:parser.exit(1,result.stderr)
    job=result.stdout.strip().split(';')[0]
    if not job.isdigit():parser.exit(1,'Unrecognized scheduler response; inspect your queue before retrying.\n')
    record={'job_id':job,'owner':getpass.getuser(),'config':str(config),'overlay':str(overlay),'log':str(launch/'server.log'),'ssh_host':args.ssh_host}
    receipt=launch/'launch.json';receipt.write_text(json.dumps(record,indent=2))
    print('Submitted CPU server job '+job+'; receipt: '+str(receipt),flush=True)
    for _ in range(20):
        text=(launch/'server.log').read_text() if (launch/'server.log').exists() else ''
        import re
        match=re.search(r'Dashboard ready at http://127.0.0.1:(\d+)',text)
        if match:
            port=int(match.group(1));record['port']=port;receipt.write_text(json.dumps(record,indent=2))
            print('On your laptop:\n'+shlex.join(['ssh','-N','-o','ExitOnForwardFailure=yes','-L',f'{port}:127.0.0.1:{port}',args.ssh_host]))
            print(f'Open http://127.0.0.1:{port}/\nStop this server: scancel {job}')
            return 0
        time.sleep(1)
    print('Use python -m dashboard.launch --status '+str(receipt)+' to retrieve access instructions later.')
    print('Server is queued or starting. Read '+str(launch/'server.log')+' for its port; use matching local/remote ports in your SSH tunnel. Do not resubmit blindly.')
    return 0

if __name__=='__main__':
    raise SystemExit(main())
