"""Execute the full frame evidence notebook and retain outputs after every cell."""
import argparse
import os
from pathlib import Path
import time

import nbformat
from nbclient import NotebookClient
from nbconvert import HTMLExporter


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('notebook', type=Path)
    args = parser.parse_args()
    notebook = nbformat.read(args.notebook, as_version=4)
    started = time.monotonic()

    def checkpoint(**kwargs):
        temporary = args.notebook.with_suffix('.tmp')
        nbformat.write(notebook, temporary)
        temporary.replace(args.notebook)
        print(f'Notebook progress cell={kwargs.get("cell_index")} elapsed_s={time.monotonic()-started} path={args.notebook}', flush=True)

    client = NotebookClient(notebook, timeout=None, kernel_name=os.environ.get('G2_QUALITY_KERNEL', 'python3'), on_cell_executed=checkpoint)
    try:
        client.execute()
    finally:
        checkpoint()
        html, _ = HTMLExporter().from_notebook_node(notebook)
        temporary = args.notebook.with_suffix('.html.tmp')
        temporary.write_text(html)
        temporary.replace(args.notebook.with_suffix('.html'))
    print(f'Executed notebook={args.notebook} html={args.notebook.with_suffix(".html")} elapsed_s={time.monotonic()-started}', flush=True)


if __name__ == '__main__':
    main()
