from isaacsim import SimulationApp
from factory.writer import WriterManager

simulation_app = SimulationApp(
    {
        "headless": True
    }
)


from pathlib import Path


from factory.config import ExperimentConfig
from factory.scene import SceneManager
from factory.analyzer import AnalyzerManager
from factory.manifest import ManifestManager
from factory.randomization import RandomizationManager



print("\n========================================")
print("Randomization Module Test")
print("========================================")



PROJECT_ROOT = Path(
    "/home/agamboa/omniverse-learning/12_synthetic_data_factory"
)



config = ExperimentConfig(
    PROJECT_ROOT /
    "configs/experiment001.yaml"
)



# ----------------------------------------
# Load USD Scene
# ----------------------------------------

scene = SceneManager(
    config
)


stage = scene.load()



for _ in range(30):
    simulation_app.update()



# ----------------------------------------
# Analyze Scene
# ----------------------------------------

analyzer = AnalyzerManager(
    config
)


report = analyzer.analyze()



# ----------------------------------------
# Build Manifest
# ----------------------------------------

manifest_manager = ManifestManager(
    config
)


manifest = manifest_manager.build(
    report
)



manifest_manager.save(
    manifest,
    "golden_scene_manifest.json"
)



# ----------------------------------------
# Randomization using Manifest
# ----------------------------------------

randomizer = RandomizationManager(
    config
)

randomizer.randomize(
    stage,
    manifest,
    0  # standalone single-shot test, not a frame loop
)


manifest["randomization"] = (
    randomizer.get_record()
)


manifest_manager.save(
    manifest,
    "golden_scene_randomized_manifest.json"
)


writer = WriterManager(
    config
)

writer.save_stage(
    "golden_scene_randomized_test.usd"
)


print("\n✓ Randomization module test passed.")



for _ in range(10):
    simulation_app.update()
print("Leaving simulation running cleanly")


#simulation_app.close()
