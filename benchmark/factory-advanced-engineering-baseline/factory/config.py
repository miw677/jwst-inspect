from pathlib import Path
import yaml


class ExperimentConfig:

    def __init__(self, yaml_file):

        yaml_file = Path(yaml_file).resolve()

        print(f"Loading config:")
        print(f"  {yaml_file}")

        if not yaml_file.exists():
            raise FileNotFoundError(
                f"Configuration file not found:\n{yaml_file}"
            )

        with open(yaml_file, "r") as f:
            self.data = yaml.safe_load(f)


    def get(self, key, default=None):

        return self.data.get(key, default)


    def show(self):

        print("\nLoaded experiment configuration:")
        print("--------------------------------")

        for k, v in self.data.items():
            print(f"{k}: {v}")
