"""Run requested BC stages inside the current GPU Slurm allocation."""
from __future__ import annotations

import argparse
from contextlib import nullcontext
from functools import partial
import os
from pathlib import Path
import signal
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


def create_flight_runner(settings, *, execution_settings=None, resume=False, **kwargs):
    """Inject execution controls while retaining each stage's frozen teacher and model configuration."""
    execution = dict(execution_settings or {})
    # A stage may explicitly choose its recorded backend; otherwise inherit the frozen task choice.
    backend = settings.get("flight_backend", execution.get("flight_backend", "process"))
    if backend not in {"process", "gpu_batch"}:
        raise ValueError("Unknown flight backend")
    settings = {**settings, **{key: execution[key] for key in ("batch_environments",) if key in execution},
                "flight_backend": backend, "resume": resume, "case_checkpoints": True}
    if settings.get("search_batch_size", 1) > 1 and settings.get("flight_backend", "process") != "gpu_batch":
        raise ValueError("Parameter batch size greater than one requires the GPU batch flight backend")
    if settings.get("flight_backend") == "gpu_batch":
        from interface.isaac.bc_search_runner import BatchSearchRunner
        return BatchSearchRunner(settings, **kwargs)
    return NativeFlightRunner(settings, **kwargs)


def main(argv=None):
    """Require a Slurm allocation before invoking any GPU workflow stage."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--request", required=True)
    args = parser.parse_args(argv)
    if not os.environ.get("SLURM_JOB_ID"):
        parser.error("The BC workflow must run inside its GPU Slurm allocation")
    request = read_json(args.request)
    stop_path = Path(args.request).parent / "stop_requested.json"
    def stop_requested(signum, frame):
        """Signal only requests a stop; training and flight owners persist at their safe boundaries."""
        # Python signal handlers run on the main thread. A flag is sufficient for this interpreter;
        # the coordinator's stop file also reaches independently spawned training workers.
        os.environ["JWST_BC_STOP_REQUESTED"] = "1"
    for name in ("SIGINT", "SIGTERM", "SIGUSR1"):
        if hasattr(signal, name):
            signal.signal(getattr(signal, name), stop_requested)
    os.environ["JWST_BC_STOP_FILE"] = str(stop_path)
    runtime = check_learning_dependencies(request['stages'],
                                          training_automl=request.get('settings', {}).get('training_automl', True))
    atomic_json(Path(args.request).parent / 'runtime_dependencies.json', runtime)
    study = request.get("study_output")
    guard = (exclusive_file(Path(study) / ".study.lock", message="This teacher study already has a running worker")
             if study and os.name != "nt" else nullcontext())
    with guard:
        runner = partial(create_flight_runner, execution_settings=request.get('settings', {}),
                         resume=bool(request.get('resume', False)),
                         u2_handoff=request.get('settings', {}).get('u2_handoff', False))
        import torch
        from gpu.gpu_limits import awarded_memory_bytes

        memory_budget = (awarded_memory_bytes(torch.cuda.get_device_properties(0).total_memory)
                         if torch.cuda.is_available() else None)
        services = WorkflowServices(runner_factory=runner, training_memory_budget_bytes=memory_budget)
        if request.get('storage_root'):
            storage = TaskStorage(request['storage_root'], layout=request.get('entrypoint', 'dashboard'))
            runner = partial(runner, handoff_root=storage.handoff_root(request['id']),
                             task_directory=Path(args.request).resolve().parent)
            services = WorkflowServices(runner_factory=runner, publish_model=storage.publish_model,
                                        record_model_validation=storage.record_model_validation,
                                        training_memory_budget_bytes=memory_budget)
        run_workflow(args.request, validate_settings=validate_learning_settings, services=services)
    return 0


if __name__ == "__main__":
    sys.exit(main())
