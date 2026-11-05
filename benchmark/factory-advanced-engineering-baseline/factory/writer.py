from pathlib import Path


class WriterManager:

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


    def save_stage(
        self,
        filename="randomized_scene.usd"
    ):

        import omni.usd


        print("\n========================================")
        print("Writer Manager")
        print("========================================")


        stage = omni.usd.get_context().get_stage()


        if stage is None:

            raise RuntimeError(
                "No USD stage loaded."
            )


        output_path = (
            self.output_dir /
            filename
        )


        stage.GetRootLayer().Export(
            str(output_path)
        )


        print(
            "✓ USD stage exported"
        )

        print(
            f"  {output_path}"
        )


        return output_path
