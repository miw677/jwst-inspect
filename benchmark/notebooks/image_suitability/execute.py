"""Execute the image-suitability notebook and retain its full outputs."""
import os
from pathlib import Path
import time
import nbformat
from nbclient import NotebookClient
from nbconvert import HTMLExporter

source = Path(os.environ['SUITABILITY_SOURCE'])
output = Path(os.environ['SUITABILITY_OUTPUT'])
name = 'image_suitability_agreement'
output.mkdir(parents=True, exist_ok=True)
notebook = nbformat.read(source / (name + '.ipynb'), as_version=4)
started = time.monotonic()

def cell_start(cell, cell_index):
    """Show progress before each notebook cell."""
    print(f'cell_start={cell_index} type={cell.cell_type} elapsed_s={time.monotonic()-started:.3f}', flush=True)

client = NotebookClient(notebook, timeout=None, kernel_name='python3', resources={'metadata': {'path': str(source)}}, on_cell_start=cell_start)
print(f'notebook start job={os.environ["SLURM_JOB_ID"]} source={source} output={output}', flush=True)
try:
    client.execute()
finally:
    temporary = output / (name + '.ipynb.tmp')
    nbformat.write(notebook, temporary)
    temporary.replace(output / (name + '.ipynb'))
html, _ = HTMLExporter().from_notebook_node(notebook)
(output / (name + '.html')).write_text(html)
print(f'notebook complete elapsed_s={time.monotonic()-started:.3f} output={output}', flush=True)
