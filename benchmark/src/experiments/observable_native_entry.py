"""Load the container USD namespace before adding matching-ABI metadata packages."""
import argparse
import hashlib
import importlib
import importlib.metadata
import json
import os
from pathlib import Path
import runpy
import site
import sys


def usd_origins(sdk):
    """Refuse Python modules or loaded USD libraries from another distribution."""
    modules = {}
    for name, module in sorted(sys.modules.items()):
        if not name.startswith('pxr.') or getattr(module, '__file__', None) is None:
            continue
        path = Path(module.__file__).resolve()
        if not path.is_relative_to(sdk/'pxr'):
            raise ValueError(f'Mixed USD Python distribution detected module={name} path={path} expected={sdk}')
        modules[name] = str(path)
    libraries = sorted({line.split()[-1] for line in Path('/proc/self/maps').read_text().splitlines()
                        if '/libusd' in line or '/usd_core.libs/' in line})
    if not modules or not libraries or any(not Path(path).resolve().is_relative_to(sdk) for path in libraries):
        raise ValueError(f'Mixed or absent native USD libraries detected={libraries} expected={sdk}')
    return {'modules': modules, 'libraries': libraries}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('target', type=Path)
    parser.add_argument('arguments', nargs=argparse.REMAINDER)
    args = parser.parse_args()
    sdk = Path(os.environ['G2_OBSERVABLE_USD_ROOT']).resolve()
    supplement = Path(os.environ['G2_OBSERVABLE_ISAACLAB_SITE']).resolve()
    if not os.environ.get('SLURM_JOB_ID') or not (sdk/'pxr/Usd/__init__.py').is_file() or not supplement.is_dir():
        raise ValueError('Native bootstrap requires a scheduled allocation and verified SDK and supplemental paths')
    if any(Path(path or '.').resolve() == supplement for path in sys.path):
        raise ValueError('Remove the supplemental site from initial PYTHONPATH before importing SDK USD')
    if any(name == 'pxr' or name.startswith('pxr.') for name in sys.modules):
        raise ValueError('Native bootstrap must run before any USD import')
    if str(sdk) not in sys.path:
        raise ValueError('Configured USD SDK root is absent from initial PYTHONPATH')
    pxr = importlib.import_module('pxr')
    if getattr(pxr, '__file__', None) is not None or list(pxr.__path__) != [str(sdk/'pxr')]:
        raise ValueError(f'Unexpected USD namespace locations: {list(pxr.__path__)}')
    modules = {name: importlib.import_module(name) for name in ('pxr.Tf', 'pxr.Usd', 'pxr.UsdGeom', 'torch', 'numpy')}
    before = usd_origins(sdk)
    site.addsitedir(str(supplement))
    if usd_origins(sdk) != before or list(pxr.__path__) != [str(sdk/'pxr')]:
        raise ValueError('Supplemental metadata site changed the container USD namespace')
    requirements = Path(__file__).resolve().parents[2]/'notebooks/g2_observable_native_requirements.txt'
    pins = {}
    for line in requirements.read_text().splitlines():
        if not line or line.startswith('#'):
            continue
        name, expected = line.split('==')
        actual = importlib.metadata.version(name)
        if actual != expected:
            raise ValueError(f'Native metadata dependency differs name={name} detected={actual} expected={expected}')
        pins[name] = actual
    for name in ('tqdm', 'jsonschema', 'referencing', 'rpds', 'yaml'):
        modules[name] = importlib.import_module(name)
    report = {'schema': 'g2_observable_native_environment_v1', 'job': os.environ['SLURM_JOB_ID'],
              'python': sys.version, 'usd_version': list(modules['pxr.Usd'].GetVersion()), 'usd': before,
              'supplemental_site': str(supplement), 'metadata_pins': pins,
              'torch': modules['torch'].__version__, 'numpy': modules['numpy'].__version__,
              'module_files': {name: module.__file__ for name, module in modules.items()},
              'requirements_sha256': hashlib.sha256(requirements.read_bytes()).hexdigest(),
              'bootstrap_sha256': hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
              'target': str(args.target.resolve()), 'target_sha256': hashlib.sha256(args.target.read_bytes()).hexdigest()}
    print(f'Observable native environment={json.dumps(report, sort_keys=True)}', flush=True)
    sys.argv = [str(args.target), *args.arguments]
    sys.path.insert(0, str(args.target.resolve().parent))
    runpy.run_path(str(args.target), run_name='__main__')
    usd_origins(sdk)
    print(f'Observable native target complete target={args.target} usd_version={report["usd_version"]}', flush=True)


if __name__ == '__main__':
    main()
