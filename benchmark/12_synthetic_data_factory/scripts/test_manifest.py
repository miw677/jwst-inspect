from isaacsim import SimulationApp
from pathlib import Path



simulation_app = SimulationApp(
    {
        "headless": True
    }
)


from configs.config import ExperimentConfig
from factory.scene import SceneManager
from factory.analyzer import AnalyzerManager
from factory.manifest import ManifestManager


print("\n========================================")
print("Manifest Module Test")
print("========================================")


PROJECT_ROOT = Path(
    "/home/agamboa/omniverse-learning/12_synthetic_data_factory"
)


config = ExperimentConfig(
    PROJECT_ROOT / "configs/experiment001.yaml"
)


scene = SceneManager(
    config
)

stage = scene.load()


analyzer = AnalyzerManager(
    config
)

report = analyzer.analyze()


manifest_manager = ManifestManager(
    config
)


manifest = manifest_manager.build(
    report
)


manifest_manager.save(
    manifest,
    "test_manifest.json"
)


print("\n✓ Manifest module test passed.")


simulation_app.close()
