from isaacsim import SimulationApp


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



print("\n========================================")
print("Analyzer + Manifest Module Test")
print("========================================")


#
# Project location
#
PROJECT_ROOT = Path(
    "/home/agamboa/omniverse-learning/12_synthetic_data_factory"
)



#
# Load configuration
#
config = ExperimentConfig(
    PROJECT_ROOT / "configs/experiment001.yaml"
)



#
# Load USD scene
#
scene = SceneManager(
    config
)

stage = scene.load()



#
# Allow USD stage to finish initializing
#
for _ in range(30):

    simulation_app.update()



#
# Analyze asset
#
analyzer = AnalyzerManager(
    config
)


report = analyzer.analyze()



#
# Create manifest
#
manifest = ManifestManager(
    config
)


manifest_path = manifest.save(
    report,
    filename="golden_scene_manifest.json"
)



#
# Display returned information
#
print("\nReturned Scene Report:")
print(report)


print("\nManifest created:")
print(manifest_path)



#
# Allow clean processing
#
for _ in range(10):

    simulation_app.update()



simulation_app.close()
