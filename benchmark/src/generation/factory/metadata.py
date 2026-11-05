import json
from pathlib import Path


class MetadataManager:

    def __init__(self, config):

        self.config = config

        project_root = Path(
            self.config.get("project")["root"]
        )

        output_dir = (
            project_root /
            self.config.get("output")["directory"] /
            "dataset"
        )

        output_dir.mkdir(
            parents=True,
            exist_ok=True
        )

        self.output_dir = output_dir


    def save_frame_metadata(
        self,
        frame,
        randomization_record
    ):

        metadata = {

            "frame": frame,

            "image": f"rgb_{frame:04d}.png",

            "randomization": randomization_record

        }

        filename = (
            self.output_dir /
            f"frame_{frame:04d}.json"
        )

        with open(filename, "w") as f:

            json.dump(
                metadata,
                f,
                indent=4
            )
