"""Build and execute the 30-frame A3 notebook in a fresh scheduled attempt under an allowed run root."""
import argparse
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import nbformat
from nbclient import NotebookClient
from nbconvert import HTMLExporter


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('attempt_root', type=Path)
    args = parser.parse_args()
    attempt = args.attempt_root.resolve()
    repo = Path(__file__).resolve().parents[3]
    roots_spec = importlib.util.spec_from_file_location('run_roots', repo / 'benchmark/src/generation/run_roots.py')
    run_roots = importlib.util.module_from_spec(roots_spec)
    roots_spec.loader.exec_module(run_roots)
    if not os.environ.get('SLURM_JOB_ID'):
        parser.error('Use a CPU Slurm allocation')
    problem = run_roots.refusal(attempt)
    if problem:
        parser.error(f'Attempt root refused: {problem}')
    # Exclusive directory creation prevents a second run from reusing any outputs.
    attempt.mkdir(parents=True, exist_ok=False)
    os.environ['JWST_REPO'] = str(repo)
    os.environ['A3_SMOKE_OUTPUT'] = str(attempt)
    source = repo/'benchmark/notebooks/diagnostics/a3_contract_smoke.py'
    built = attempt/'a3_contract_smoke.ipynb'
    subprocess.run(['jwst-nb','build',str(source),str(built)],check=True)
    notebook = nbformat.read(built,as_version=4)
    executed = attempt/'a3_contract_smoke.executed.ipynb'
    provenance = {'cpu_job':os.environ['SLURM_JOB_ID'],
                  'commit':subprocess.check_output(['git','-C',str(repo),'rev-parse','HEAD'],text=True).strip(),
                  'source_sha256':hashlib.sha256(source.read_bytes()).hexdigest(),
                  'status':'running'}
    (attempt/'source_diff.patch').write_text(subprocess.check_output(['git','-C',str(repo),'diff','HEAD'],text=True))
    try:
        NotebookClient(notebook,timeout=None,kernel_name='python3',resources={'metadata':{'path':str(attempt)}}).execute()
        provenance['status']='pass'
    except Exception as exc:
        provenance.update(status='failed',error=str(exc))
        raise
    finally:
        nbformat.write(notebook,executed)
        html,_=HTMLExporter().from_notebook_node(notebook)
        executed.with_suffix('.html').write_text(html)
        provenance['artifacts']={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in (source,built,executed,executed.with_suffix('.html'))}
        (attempt/'execution_manifest.json').write_text(json.dumps(provenance,indent=2)+'\n')
        print('Notebook evidence:',attempt,flush=True)


if __name__=='__main__':
    main()
