import os  # attempt parameters
import json  # proof manifest
import hashlib  # proof hashes
import subprocess  # standard exports
from pathlib import Path  # repository and output paths
import nbformat  # notebook serialization
from nbclient import NotebookClient  # end-to-end kernel execution
from nbconvert import HTMLExporter  # executed HTML snapshot
ROOT = Path(__file__).resolve().parents[2]
ATTEMPT = Path(os.environ['R24_ATTEMPT'])
NOTEBOOK = ROOT/'benchmark/notebooks/g2_24_raster_review.ipynb'
NAME = NOTEBOOK.stem
assert ATTEMPT.is_dir()
assert not (ATTEMPT/f'{NAME}.ipynb').exists(), 'Refusing notebook overwrite'
nb = nbformat.read(NOTEBOOK, as_version=4)
def progress(cell, cell_index, **kwargs):
    print(f'Completed cell={cell_index}', flush=True)
    for output in cell.get('outputs', []):
        if output.get('output_type') == 'stream':
            print(output['text'], end='', flush=True)
try:
    NotebookClient(nb, timeout=None, kernel_name='python3', resources={'metadata': {'path': str(ROOT)}}, on_cell_executed=progress).execute()
finally:
    nbformat.write(nb, ATTEMPT/f'{NAME}.ipynb')
figures = sum('image/png' in o.get('data', {}) for c in nb.cells for o in c.get('outputs', []))
selection = json.loads((Path(os.environ['R24_OUT'])/'selection.json').read_text())
expected_figures = len(selection['selected']) + 1
assert figures >= expected_figures, (
    f'Missing embedded figures: actual={figures}, expected={expected_figures}'
)
body, _ = HTMLExporter(exclude_input=True).from_notebook_node(nb)
(ATTEMPT/f'{NAME}.html').write_text(body)
subprocess.run([str(Path(os.sys.executable).parent/'jupyter'), 'nbconvert', '--to', 'webpdf', '--no-input', '--disable-chromium-sandbox', str(ATTEMPT/f'{NAME}.ipynb')], check=True)
manifest = {'job_id': os.environ['SLURM_JOB_ID'], 'attempt': str(ATTEMPT), 'embedded_figures': figures, 'files': []}
for path in [ATTEMPT/f'{NAME}.{ext}' for ext in ('ipynb', 'html', 'pdf')]+[Path(__file__), NOTEBOOK.with_suffix('.py')]:
    manifest['files'].append({'path': str(path.relative_to(ROOT)) if path.is_relative_to(ROOT) else path.name, 'location': 'repository' if path.is_relative_to(ROOT) else 'attempt', 'bytes': path.stat().st_size, 'sha256': hashlib.sha256(path.read_bytes()).hexdigest()})
gallery = Path(os.environ['R24_OUT'])
review = json.loads((gallery/'review_manifest.json').read_text())
manifest['selection'] = {k: v for k, v in json.loads((gallery/'selection.json').read_text()).items() if k != 'selected'}
manifest['runtime'] = {k: v for k, v in review.items() if k not in ('selected', 'statistics', 'source_hashes')}
manifest['inputs'] = review['selected']
manifest['display'] = {k: v for k, v in json.loads((gallery/'display_contract.json').read_text()).items() if k != 'statistics'}
manifest['figure_sidecars'] = []
for path in sorted(gallery.glob('comparison_*.sidecar.json')):
    row = json.loads(path.read_text())
    manifest['figure_sidecars'].append({'figure': path.name.replace('.sidecar.json', '.png'), 'frame_index': row['sources']['frame_index'], 'titles': row['titles'], 'raw_statistics': row['raw_statistics'], 'display_gain': row['display_gain']})
manifest['compute_sidecar'] = json.loads((gallery/'compute.sidecar.json').read_text())
(ATTEMPT/'delivery_manifest.json').write_text(json.dumps(manifest, indent=2))
print(f'Completed proof set: {ATTEMPT}; embedded_figures={figures}', flush=True)
