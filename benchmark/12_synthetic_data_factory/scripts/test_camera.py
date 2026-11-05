from isaacsim import SimulationApp

simulation_app = SimulationApp(
    {
        "headless": True,
        "renderer": "RayTracedLighting"
    }
)


from factory.config import ExperimentConfig
from factory.scene import SceneManager
from factory.camera import CameraManager


print("\n========================================")
print("Camera Module Test")
print("========================================")


# Load experiment recipe
from pathlib import Path

PROJECT_ROOT = Path(
    "/home/agamboa/omniverse-learning/12_synthetic_data_factory"
)

config = ExperimentConfig(
    PROJECT_ROOT / "configs/experiment001.yaml"
)

# Load USD scene
scene = SceneManager(
    config
)

scene.load()


# Allow USD stage to initialize
for _ in range(30):
    simulation_app.update()


camera_manager = CameraManager(
    config.get("camera")
)

camera_manager.build()

print("\nRegistered cameras:")

for name in camera_manager.get_all():
    print(f"  - {name}")

print("\n✓ Camera module test passed.")

for _ in range(30):
    simulation_app.update()


simulation_app.close()
