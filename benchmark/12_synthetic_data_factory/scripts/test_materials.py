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
from factory.materials import MaterialsManager


print("\n========================================")
print("Materials Module Test")
print("========================================")


PROJECT_ROOT = Path(
    "/home/agamboa/omniverse-learning/12_synthetic_data_factory"
)


config = ExperimentConfig(
    PROJECT_ROOT / "configs/experiment001.yaml"
)


scene = SceneManager(config)

scene.load()


for _ in range(30):
    simulation_app.update()


materials = MaterialsManager(config)

materials.build()

######
#### temp to save usd file to visualize it 
#from omni.usd import get_context
#output_usd = "/home/agamboa/omniverse-learning/12_synthetic_data_factory/output/golden_scene_material_test.usd"
#get_context().save_as_stage(
#    output_usd,
#    None
#)
#print(f"\n✓ Saved test USD:")
print(output_usd)

################################
print("\n✓ Materials module test passed.")


for _ in range(30):
    simulation_app.update()


simulation_app.close()
