from isaacsim import SimulationApp

simulation_app = SimulationApp(
    {
        "headless": True
    }
)

from factory.config import ExperimentConfig
from factory.scene import SceneManager

# --------------------------------------------------
# Load experiment configuration
# --------------------------------------------------

config = ExperimentConfig(
    "configs/experiment001.yaml"
)

# --------------------------------------------------
# Load the USD scene
# --------------------------------------------------

scene = SceneManager(config)

scene.load()

# --------------------------------------------------
# Give Isaac Sim time to load the stage
# --------------------------------------------------

for _ in range(30):
    simulation_app.update()

print("Scene successfully loaded.")

for _ in range(30):
    simulation_app.update()

print("Closing Isaac Sim...")

simulation_app.close()

print("Finished.")
