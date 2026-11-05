from pathlib import Path
import yaml


class ExperimentConfig:

    def __init__(self, yaml_file):

        yaml_file = Path(yaml_file)

        with open(yaml_file, "r") as f:
            self.data = yaml.safe_load(f)

    def get(self, key, default=None):

        return self.data.get(key, default)
