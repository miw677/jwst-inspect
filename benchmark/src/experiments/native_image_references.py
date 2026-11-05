"""Retain host scheduler verification before container-side image comparisons."""
import argparse
from pathlib import Path

from full_flight_launch import digest, write
from validator_cache_report import inspect


def prepare(baseline, cached, output):
    output = Path(output)
    if output.exists():
        raise ValueError('Reference snapshot must be new')
    result = {'baseline':inspect(baseline), 'cached':inspect(cached), 'files':{}}
    for label in ('baseline', 'cached'):
        root = Path(result[label]['attempt'])
        for name in ('evidence.ipynb', 'submission.json', 'run/audit/identity.json', 'run/native-inputs.json', 'configuration/sizing.json'):
            result['files'][str(root/name)] = digest(root/name)
    write(output, result)
    print(f'Host image references verified output={output} sha256={digest(output)}', flush=True)
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ('baseline', 'cached', 'output'):
        parser.add_argument('--'+key, type=Path, required=True)
    args = parser.parse_args()
    prepare(args.baseline, args.cached, args.output)
