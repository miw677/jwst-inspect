import omni.usd
from pathlib import Path


class SceneManager:

    def __init__(self, config):

        self.config = config
        self.project_root = Path(
           self.config.get("project")["root"]
        )



    def load(self):

        print("\n========================================")
        print("Scene Manager")
        print("========================================")

        scene_cfg = self.config.get("scene")

        usd_path = self.project_root / scene_cfg["usd"]

        usd_path = str(usd_path)

        print(f"Loading USD scene:")
        print(f"  {usd_path}")

        # Open the USD stage
        omni.usd.get_context().open_stage(usd_path)

        # Give Isaac Sim a moment to finish loading
        stage = omni.usd.get_context().get_stage()

        # Validate
        if stage is None:
            raise RuntimeError(
                f"Failed to load scene:\n{usd_path}"
            )

        default_prim = stage.GetDefaultPrim()

        if not default_prim:
            raise RuntimeError(
                f"Scene loaded but no DefaultPrim found:\n{usd_path}"
            )

        print("✓ Stage opened successfully")
        print(f"✓ Default Prim : {default_prim.GetPath()}")
        print("✓ Scene ready\n")

        return stage
