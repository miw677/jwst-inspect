"""Inspect, validate or export the configured read-only dashboard inventory."""
import argparse
import json
from pathlib import Path
from .service import Dashboard

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('command', choices=('inspect', 'validate', 'export'))
    parser.add_argument('--config', type=Path)
    parser.add_argument('--overlay', type=Path)
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    try:
        dashboard = Dashboard(args.config, args.overlay)
        result = dashboard.export() if args.command == 'export' else dashboard.summary()
        if args.output:
            output = args.output.resolve()
            roots = [Path(p).resolve() for p in dashboard.config['data_roots']]
            if any(output.is_relative_to(root) for root in roots):
                raise ValueError('Export cannot write into a source data root')
            with output.open('x') as stream:
                json.dump(result, stream, indent=2, allow_nan=False)
        else:
            print(json.dumps(result, indent=2, allow_nan=False))
        return int(bool(result['errors'])) if args.command == 'validate' else 0
    except (OSError, ValueError, KeyError, TypeError) as error:
        parser.exit(1, f'{error}\n')

if __name__ == '__main__':
    raise SystemExit(main())
