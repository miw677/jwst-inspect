"""Add pinned native dependencies after the container's own packages before projection capture."""
import json
from pathlib import Path
import runpy
import site


if __name__ == '__main__':
    root = Path(__file__).resolve().parents[2]
    pin = json.loads((root / 'configs/g2_native_projection_environment.json').read_text())
    site.addsitedir(pin['isaaclab_site_packages'])
    runpy.run_path(str(Path(__file__).with_name('capture_native_projection.py')), run_name='__main__')
