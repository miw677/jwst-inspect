"""Run requested BC stages inside the current GPU Slurm allocation."""
from __future__ import annotations

import argparse
from contextlib import nullcontext
from functools import partial
import os
from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if __package__ in (None, ""):
    sys.path.insert(0, str(PROJECT_ROOT))

from autonomous.behavior_cloning.workflow import WorkflowServices, run_workflow
from autonomous.behavior_cloning.runtime_dependencies import check_learning_dependencies
from autonomous.evaluation.artifact_io import atomic_json, read_json
from interface.learning_requests import validate_learning_settings
from interface.task_storage import TaskStorage, exclusive_file
from interface.isaac.native_flight_runner import NativeFlightRunner


def main(argv=None):
    """Require a Slurm allocation before invoking any GPU workflow stage."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--request", required=True)
    args = parser.parse_args(argv)
    if not os.environ.get("SLURM_JOB_ID"):
        parser.error("The BC workflow must run inside its GPU Slurm allocation")
    request = read_json(args.request)
    runtime = check_learning_dependencies(request['stages'],
                                          training_automl=request.get('settings', {}).get('training_automl', True))
    atomic_json(Path(args.request).parent / 'runtime_dependencies.json', runtime)
    study = request.get("study_output")
    guard = (exclusive_file(Path(study) / ".study.lock", message="This teacher study already has a running worker")
             if study and os.name != "nt" else nullcontext())
    with guard:
        runner = partial(NativeFlightRunner, u2_handoff=request.get('settings', {}).get('u2_handoff', False))
        services = WorkflowServices(runner_factory=runner)
        if request.get('storage_root'):
            storage = TaskStorage(request['storage_root'], layout=request.get('entrypoint', 'dashboard'))
            runner = partial(runner, handoff_root=storage.handoff_root(request['id']),
                             task_directory=Path(args.request).resolve().parent)
            services = WorkflowServices(runner_factory=runner, publish_model=storage.publish_model,
                                        record_model_validation=storage.record_model_validation)
        run_workflow(args.request, validate_settings=validate_learning_settings, services=services)
    return 0


if __name__ == "__main__":
    sys.exit(main())
