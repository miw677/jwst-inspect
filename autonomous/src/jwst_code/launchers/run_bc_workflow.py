"""Run requested BC stages inside the current GPU Slurm allocation."""
from __future__ import annotations

import argparse
from contextlib import nullcontext
import os
from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if __package__ in (None, ""):
    sys.path.insert(0, str(PROJECT_ROOT))

from autonomous.behavior_cloning.workflow import run_workflow
from autonomous.behavior_cloning.runtime_dependencies import check_learning_dependencies
from autonomous.evaluation.recorder import atomic_json, read_json
from interface.dashboard.dashboard_learning import validate_learning_settings
from interface.dashboard.dashboard_workstation import exclusive_file


def main(argv=None):
    """Require a Slurm allocation before invoking any GPU workflow stage."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--request", required=True)
    args = parser.parse_args(argv)
    if not os.environ.get("SLURM_JOB_ID"):
        parser.error("The BC workflow must run inside its GPU Slurm allocation")
    request = read_json(args.request)
    runtime = check_learning_dependencies(request['stages'])
    atomic_json(Path(args.request).parent / 'runtime_dependencies.json', runtime)
    study = request.get("study_output")
    guard = (exclusive_file(Path(study) / ".study.lock", message="This teacher study already has a running worker")
             if study and os.name != "nt" else nullcontext())
    with guard:
        run_workflow(args.request, validate_settings=validate_learning_settings)
    return 0


if __name__ == "__main__":
    sys.exit(main())
