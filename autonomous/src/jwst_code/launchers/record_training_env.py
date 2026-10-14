"""Write training_env.json beside a checkpoint that was trained outside this package (normally PPO).

Flights copy this record into their manifest, and launchers.run_report uses it to label each run as
in-distribution or transfer and to check that evaluation seeds never overlap training seeds. Example:

  python -m launchers.record_training_env --checkpoint <run>/model_1500.pt --render-condition rasterized \
      --scene jwst --train-seeds 1 2 3 4 5 --source "Isaac Lab rsl_rl PPO, commit abc123"
"""
from __future__ import annotations

import argparse
from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if __package__ in (None, ""):
    sys.path.insert(0, str(PROJECT_ROOT))

from autonomous.environment.definitions import OBSERVATION_VERSION  # noqa: E402
from autonomous.evaluation.training_provenance import (  # noqa: E402
    RENDER_CONDITIONS, TRAINING_ENV_SCHEMA, write_training_sidecar,
)


def main(argv=None) -> int:
    """Validate the arguments, refuse to replace an existing record unless --overwrite, then write it."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--checkpoint", required=True, help="Existing checkpoint file.")
    parser.add_argument("--policy", default="ppo", choices=("ppo", "bc"))
    parser.add_argument("--render-condition", required=True, choices=RENDER_CONDITIONS,
                        help="Renderer whose output reached the policy in training; not_in_loop for state policies.")
    parser.add_argument("--observation", default="state", help="Observation type, e.g. state or rgb.")
    parser.add_argument("--scene", default=None)
    parser.add_argument("--source", required=True, help="Training code, commit and run id, in words.")
    for split in ("train", "validation"):
        parser.add_argument(f"--{split}-seeds", type=int, nargs="*", default=[])
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args(argv)
    checkpoint = Path(args.checkpoint)
    if not checkpoint.is_file():
        parser.exit(2, f"record_training_env: error: checkpoint not found: {checkpoint}\n")
    record = {
        "schema": TRAINING_ENV_SCHEMA, "policy": args.policy, "observation": args.observation,
        "observation_schema": OBSERVATION_VERSION if args.observation == "state" else args.observation,
        "render_condition": args.render_condition, "training_source": args.source, "scene": args.scene,
        "seeds": {"train": args.train_seeds, "validation": args.validation_seeds},
    }
    try:
        path = write_training_sidecar(checkpoint, record, overwrite=args.overwrite)
    except (ValueError, FileExistsError) as error:
        parser.exit(2, f"record_training_env: error: {error}\n")
    print(path)
    return 0


if __name__ == "__main__":
    sys.exit(main())
