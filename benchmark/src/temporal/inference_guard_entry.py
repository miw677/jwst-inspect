"""Load the pinned container dependencies before the real-model guard proof."""
import json
from pathlib import Path
import runpy
import site

if __name__ == '__main__':
    root = Path(__file__).resolve().parents[2]
    pin = json.loads((root / 'configs/g2_native_projection_environment.json').read_text())
    site.addsitedir(pin['isaaclab_site_packages'])
    runpy.run_path(str(Path(__file__).with_name('run_inference_guard.py')), run_name='__main__')
