"""Execute the diagnostic notebook and retain its outputs plus a readable HTML export."""
import argparse
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import nbformat
from nbclient import NotebookClient
from nbconvert import HTMLExporter


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('attempt_root', type=Path)
    parser.add_argument('--output-name', default='rgb_capture_experiment.executed.ipynb')
    args = parser.parse_args()
    root = args.attempt_root.resolve()
    repo = Path(__file__).resolve().parents[3]
    roots_spec = importlib.util.spec_from_file_location('run_roots', repo / 'benchmark/src/generation/run_roots.py')
    run_roots = importlib.util.module_from_spec(roots_spec)
    roots_spec.loader.exec_module(run_roots)
    if not os.environ.get('SLURM_JOB_ID'):
        parser.error('Use a scheduled CPU allocation')
    problem = run_roots.refusal(root)
    if problem:
        parser.error(f'Attempt root refused: {problem}')
    if Path(args.output_name).name != args.output_name or not args.output_name.endswith('.ipynb'):
        parser.error('Output name must be a notebook filename without directory components')
    root.mkdir(parents=True, exist_ok=True)
    output = root / args.output_name
    if output.exists():
        parser.error('Do not overwrite an executed notebook; choose a new output name')
    os.environ['JWST_REPO'] = str(repo)
    os.environ['RGB_EXPERIMENT_ROOT'] = str(root)
    source = repo / 'benchmark/notebooks/diagnostics/rgb_capture_experiment.ipynb'
    notebook = nbformat.read(source, as_version=4)
    print(f'Executing {source}; job={os.environ["SLURM_JOB_ID"]}; output={output}', flush=True)
    client = NotebookClient(notebook, timeout=None, kernel_name='python3',
                            resources={'metadata': {'path': str(source.parent)}})
    try:
        client.execute()
    finally:
        nbformat.write(notebook, output)
    exporter = HTMLExporter(template_name='lab', theme='dark', exclude_input=True)
    html, _ = exporter.from_notebook_node(notebook)
    output.with_suffix('.html').write_text(html)
    files = [output, output.with_suffix('.html'), source]
    record = {'job_id': os.environ['SLURM_JOB_ID'], 'attempt_root': str(root),
              'files': {str(p): {'sha256': hashlib.sha256(p.read_bytes()).hexdigest(), 'bytes': p.stat().st_size} for p in files}}
    output.with_suffix('.manifest.json').write_text(json.dumps(record, indent=2))
    print(f'Notebook and HTML retained; quality failures remain visible: {output}', flush=True)


if __name__ == '__main__':
    main()
