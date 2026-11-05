import json
from pathlib import Path


class ManifestManager:

    def __init__(self, config):

        self.config = config


        self.output_dir = (
            Path(
                self.config.get("project")["root"]
            )
            /
            self.config.get("output")["directory"]
        )


        self.output_dir.mkdir(
            exist_ok=True
        )


    def build(
        self,
        report
    ):

        print("\n========================================")
        print("Manifest Manager")
        print("========================================")

        print("\nBuilding asset manifest...\n")


        manifest = {

            "asset": "golden_scene",

            "objects": report.get(
                "objects",
                []
            ),

            "cameras": report.get(
                "cameras",
                []
            ),

            "lights": report.get(
                "lights",
                []
            ),

            "materials": report.get(
                "materials",
                []
            )

        }


        print(
            f"✓ Objects  : {len(manifest['objects'])}"
        )

        print(
            f"✓ Cameras  : {len(manifest['cameras'])}"
        )

        print(
            f"✓ Lights   : {len(manifest['lights'])}"
        )

        print(
            f"✓ Materials: {len(manifest['materials'])}"
        )


        return manifest



    def save(
        self,
        manifest,
        filename="asset_manifest.json"
    ):


        manifest_path = (
            self.output_dir /
            filename
        )


        with open(
            manifest_path,
            "w"
        ) as f:

            json.dump(
                manifest,
                f,
                indent=4
            )


        print("\n========================================")
        print("Manifest Saved")
        print("========================================")

        print(
            f"✓ File:"
        )

        print(
            f"  {manifest_path}"
        )


        return manifest_path
