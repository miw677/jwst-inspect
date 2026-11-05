"""Localize measured private exports without changing their bytes or admission guards."""
import importlib.util
from pathlib import Path
import shutil
import sys
import tempfile

from full_flight_launch import digest, load


def inventory(root):
    """Require regular unchanged files and refuse symbolic links throughout an export."""
    root = Path(root).absolute()
    if any(path.is_symlink() for path in (root, *root.parents)) or not root.is_dir():
        raise ValueError(f'Private export root is absent or contains a symlink: {root}')
    result = {}
    for path in sorted(root.rglob('*')):
        if path.is_symlink() or not (path.is_file() or path.is_dir()):
            raise ValueError(f'Private export contains an unsupported entry: {path}')
        if path.is_file():
            before = path.stat()
            checksum = digest(path)
            after = path.stat()
            if (before.st_size, before.st_mtime_ns, before.st_ino) != (after.st_size, after.st_mtime_ns, after.st_ino):
                raise ValueError(f'Private export changed during hashing: {path}')
            result[str(path.relative_to(root))] = checksum
    if not result:
        raise ValueError(f'Private export inventory is empty: {root}')
    return result


def validate(repo, environment):
    """Run the measured pilot's actual private export checks against the active checkout."""
    repo = Path(repo).resolve(strict=True)
    if repo != Path(__file__).resolve().parents[3] or Path(environment['G2_OPERATING_REPO']).resolve() != repo:
        raise ValueError('Private export validation requires the active preparation checkout')
    harness = Path(environment['G2_OPERATING_HARNESS']).resolve(strict=True)
    receipt = load(harness/'harness.json')
    for name, checksum in receipt['files'].items():
        if digest(harness/name) != checksum:
            raise ValueError(f'Measured pilot member changed before admission: {name}')
    prior_path = list(sys.path)
    try:
        sys.path[:0] = [str(repo/'benchmark/src/temporal'), str(harness/'src/perception')]
        spec = importlib.util.spec_from_file_location('g2_full_private_admission', harness/'src/perception/group3_pilot_inputs.py')
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        if module.SOURCE_CONFIG.resolve() != repo/'benchmark/configs/g2_group3_interface_source.json' or module.FACTORY_CONFIG.resolve() != repo/'benchmark/configs/g2_group3_factory_source.json':
            raise ValueError('Private export admission imported another checkout configuration')
        result = {'runtime': module.private_runtime(environment['G2_OPERATING_RUNTIME']),
                  'factory': module.private_factory(environment['G2_OPERATING_FACTORY'])}
    finally:
        sys.path[:] = prior_path
    print(f'Private runtime admission repository={repo} runtime={environment["G2_OPERATING_RUNTIME"]} factory={environment["G2_OPERATING_FACTORY"]} passed={True}', flush=True)
    return result


def prepare(repo, environment, expected_files):
    """Copy measurement-bound exports into the active private tree and retain both identities."""
    repo = Path(repo).resolve(strict=True)
    measured_repo = Path(environment['G2_OPERATING_REPO']).resolve(strict=True)
    base = repo/'benchmark/.native-runtime'
    if any(path.is_symlink() for path in (base, *base.parents)):
        raise ValueError('Private destination contains a symlink')
    files, exports = {}, {}
    overrides = {'G2_OPERATING_REPO': str(repo)}
    for name in ('g2_group3_interface_source.json', 'g2_group3_factory_source.json'):
        source, target = measured_repo/'benchmark/configs'/name, repo/'benchmark/configs'/name
        checksum = digest(source)
        if digest(target) != checksum:
            raise ValueError(f'Private export pin differs from measurement: {name}')
        files.update({str(source): checksum, str(target): checksum})
    for key in ('G2_OPERATING_RUNTIME', 'G2_OPERATING_FACTORY'):
        source = Path(environment[key]).absolute()
        source.relative_to(measured_repo/'benchmark/.native-runtime')
        before = inventory(source)
        for name, checksum in before.items():
            if expected_files.get(str(source/name)) != checksum:
                raise ValueError(f'Private export was not bound to the selected measurement: {source/name}')
        target = base/source.name
        if target.is_symlink():
            raise ValueError(f'Private export destination is a symlink: {target}')
        if target.exists():
            if inventory(target) != before:
                raise ValueError(f'Existing private export differs from measurement: {target}')
        else:
            base.mkdir(parents=True, exist_ok=True)
            with tempfile.TemporaryDirectory(prefix='localize_', dir=base) as temporary:
                staged = Path(temporary)/source.name
                shutil.copytree(source, staged)
                if inventory(staged) != before or inventory(source) != before:
                    raise ValueError('Private export changed during localization')
                staged.rename(target)
        exports[key] = {'source': str(source), 'destination': str(target), 'inventory': before}
        overrides[key] = str(target)
        for name, checksum in before.items():
            files.update({str(source/name): checksum, str(target/name): checksum})
    native_checks = validate(repo, {**environment, **overrides})
    files[str(Path(__file__).resolve())] = digest(__file__)
    result = {'schema': 'g2_full_runtime_localization_v1', 'repository': str(repo),
              'measured_repository': str(measured_repo), 'environment': overrides,
              'exports': exports, 'files': files, 'native_checks': native_checks}
    verify(result, {**environment, **overrides})
    print(f'Private exports localized repository={repo} exports={len(exports)} files={len(files)} measured_bytes_unchanged={True}', flush=True)
    return result


def verify(receipt, environment):
    """Recheck complete inventories and the native admission contract before submission."""
    if receipt['schema'] != 'g2_full_runtime_localization_v1':
        raise ValueError('Unsupported full-capture runtime localization')
    if any(environment[key] != value for key, value in receipt['environment'].items()):
        raise ValueError('Launch runtime paths differ from the localized measured exports')
    for path, checksum in receipt['files'].items():
        if digest(path) != checksum:
            raise ValueError(f'Localized runtime dependency changed: {path}')
    for key, export in receipt['exports'].items():
        if environment[key] != export['destination']:
            raise ValueError('Localized runtime destination differs from its launch environment')
        if inventory(export['source']) != export['inventory'] or inventory(export['destination']) != export['inventory']:
            raise ValueError(f'Private runtime inventory differs from measurement: {key}')
    actual = validate(receipt['repository'], environment)
    if actual != receipt['native_checks']:
        raise ValueError('Localized runtime native admission differs from preparation')
    return actual


def active_paths(paths, localization):
    """Name active export files once while retaining original inventories in the bound receipt."""
    if localization['schema'] != 'g2_full_runtime_localization_v1':
        raise ValueError('Unsupported runtime localization for active source identity')
    active = {}
    for value in paths:
        path = Path(value).absolute()
        for export in localization['exports'].values():
            source, destination = Path(export['source']), Path(export['destination'])
            if path.is_relative_to(source):
                name = str(path.relative_to(source))
                checksum = export['inventory'].get(name)
                target = destination/name
                if checksum is None or localization['files'].get(str(path)) != checksum or localization['files'].get(str(target)) != checksum:
                    raise ValueError(f'Active runtime source lacks a bound relocation: {path}')
                if digest(path) != checksum or digest(target) != checksum:
                    raise ValueError(f'Active runtime source differs from its measured bytes: {path}')
                path = target
                break
        active[str(path)] = path
    return list(active.values())
