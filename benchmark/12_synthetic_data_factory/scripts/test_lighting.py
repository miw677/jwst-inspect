from isaacsim import SimulationApp


simulation_app = SimulationApp(
    {
        "headless": True,
        "renderer": "RayTracedLighting"
    }
)


from pathlib import Path

from factory.config import ExperimentConfig
from factory.scene import SceneManager
from factory.lighting import LightingManager


print("\n========================================")
print("Lighting Module Test")
print("========================================")


PROJECT_ROOT = Path(
    "/home/agamboa/omniverse-learning/12_synthetic_data_factory"
)


config = ExperimentConfig(
    PROJECT_ROOT /
    "configs/experiment001.yaml"
)


scene = SceneManager(
    config
)

scene.load()


for _ in range(30):
    simulation_app.update()



lighting = LightingManager(
    config.get("lighting")
)


lighting.build()


print("\n✓ Lighting module test passed.")


for _ in range(30):
    simulation_app.update()


simulation_app.close()
