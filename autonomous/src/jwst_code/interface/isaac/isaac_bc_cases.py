"""Reuse one headless Isaac application for sequential checkpointed BC cases.

Every case calls the existing native flight adapter and its normal environment/control/recording loop.
Scene recreation follows the existing interactive-session lifecycle. Case outputs are independent and
finalized before the next case starts. The parent commits these outputs while the worker continues; only
Kit startup is shared, not physical state or policy history. The native interpreter can differ from the
coordinator interpreter, so it never recreates the coordinator's checkpoint/runtime contract.
"""
from __future__ import annotations

import argparse
from pathlib import Path
import os
import signal
import traceback


def main(argv=None):
    """Start Kit once and publish complete-case markers after all native outputs and owners are closed."""
    from autonomous.evaluation.artifact_io import atomic_json, read_json
    from autonomous.behavior_cloning.workflow_checkpoint import raise_if_stopping
    from interface.isaac.native_flight_runner import NativeFlightRunner
    from interface.isaac.isaac_simulation_adapter import prepare_run_arguments, run_isaac_simulation
    from interface.isaac.runtime_bootstrap import prepare_isaac_runtime
    from launchers.run_autonomous import build_parser, _resolve_flight_device
    from isaaclab.app import AppLauncher

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--request', required=True)
    request = read_json(parser.parse_args(argv).request)
    if request.get('schema') != 'jwst-bc-process-cases-v1' or not request.get('cases'):
        raise ValueError('Invalid native BC case group')
    runner = NativeFlightRunner(request['settings'], runtime_args=request['identity']['arguments'],
                                u2_handoff=request['identity']['u2_handoff'])
    if runner.native_runtime_identity() != request['identity']['native_runtime']:
        raise ValueError('Native runtime changed after checkpointed case preparation')
    flight_parser = build_parser()
    AppLauncher.add_app_launcher_args(flight_parser)
    prepared = []
    for case in request['cases']:
        args = flight_parser.parse_args(case['argv'])
        config = prepare_run_arguments(args)
        if config.get('stream'):
            raise ValueError('Checkpointed process groups require headless BC flights')
        _resolve_flight_device(args)
        prepare_isaac_runtime(args)
        args.backend = 'isaac_physx'
        prepared.append((case, args, config))
    if not prepared:
        return 0
    raise_if_stopping()
    application = AppLauncher(prepared[0][1]).app

    def request_stop(signum, frame):
        os.environ['JWST_BC_STOP_REQUESTED'] = '1'

    for name in ('SIGTERM', 'SIGINT', 'SIGUSR1'):
        if hasattr(signal, name):
            signal.signal(getattr(signal, name), request_stop)
    code = 1
    try:
        for number, (case, args, config) in enumerate(prepared):
            raise_if_stopping()
            if not application.is_running():
                raise InterruptedError('Isaac application closed before all BC cases completed')
            if number:
                import omni.usd
                omni.usd.get_context().new_stage()
            run_isaac_simulation(args, run_config=config)
            attempt = Path(case['attempt'])
            status = read_json(attempt / 'flight/metrics/status.json', {})
            recording = '--bc-dataset-dir' in request['identity']['arguments']
            dataset_complete = (not recording or
                                read_json(attempt / 'dataset/manifest.json', {}).get('status') == 'completed')
            if status.get('state') != 'completed' or status.get('error') or not dataset_complete:
                raise InterruptedError('BC case did not finish; its partial output is retained for diagnosis')
            runner._read_assessment(attempt / 'flight', request['parameters'], args.experiment_plan)
            atomic_json(attempt / 'case_completed.json', read_json(attempt / 'case_identity.json'))
        code = 0
        return 0
    except BaseException:
        traceback.print_exc()
        raise
    finally:
        application.close(exit_code=code)


if __name__ == '__main__':
    main()
