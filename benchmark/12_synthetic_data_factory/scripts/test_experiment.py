from pathlib import Path

from factory.config import ExperimentConfig
from factory.experiment import ExperimentManager


PROJECT_ROOT = Path(
    "/home/agamboa/omniverse-learning/12_synthetic_data_factory"
)


config = ExperimentConfig(
    PROJECT_ROOT
    /
    "configs/experiment001.yaml"
)


experiment = ExperimentManager(
    config
)


experiment_id = (
    experiment.build_identity()
)


output_path = (
    PROJECT_ROOT
    /
    "output"
    /
    "experiment_test"
    /
    "experiment_manifest.json"
)


experiment.save_manifest(
    output_path
)


print("\n========================================")
print("EXPERIMENT MANAGER TEST")
print("========================================")

print(
    f"Experiment ID: "
    f"{experiment_id}"
)

print(
    "\nEXPERIMENT MANAGER TEST PASSED"
)
