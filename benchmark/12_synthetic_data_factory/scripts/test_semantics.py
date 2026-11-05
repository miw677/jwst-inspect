from isaacsim import SimulationApp

simulation_app = SimulationApp(
    {
        "headless": True
    }
)

from pathlib import Path

from pxr import Usd

from factory.config import ExperimentConfig
from factory.semantics import SemanticManager


PROJECT_ROOT = Path(
    "/home/agamboa/omniverse-learning/12_synthetic_data_factory"
)

USD_PATH = (
    PROJECT_ROOT /
    "scenes" /
    "golden_scene.usd"
)

OUTPUT_PATH = (
    PROJECT_ROOT /
    "output" /
    "semantic_test.usd"
)


print("\n========================================")
print("Semantic Manager Test")
print("========================================")

print(f"Input USD : {USD_PATH}")
print(f"Output USD: {OUTPUT_PATH}")


# --------------------------------------------------
# Load configuration
# --------------------------------------------------

config = ExperimentConfig(
    PROJECT_ROOT / "configs" / "experiment001.yaml"
)


# --------------------------------------------------
# Open original USD
# --------------------------------------------------

print("\nOpening original USD...")

stage = Usd.Stage.Open(
    str(USD_PATH)
)

if stage is None:

    raise RuntimeError(
        f"Failed to open USD:\n{USD_PATH}"
    )

print("✓ USD opened successfully")


# --------------------------------------------------
# Apply semantic labels
# --------------------------------------------------

semantic_manager = SemanticManager(
    config
)

semantic_manager.apply(
    stage
)


# --------------------------------------------------
# Validate in memory
# --------------------------------------------------

results = semantic_manager.inspect(
    stage
)


invalid = [
    result
    for result in results
    if not result.get("valid", False)
]


if invalid:

    raise RuntimeError(
        "Semantic validation failed."
    )


print("\n✓ In-memory semantic validation passed")


# --------------------------------------------------
# Export test USD
# --------------------------------------------------

OUTPUT_PATH.parent.mkdir(
    parents=True,
    exist_ok=True
)

print(
    f"\nExporting semantic test USD:\n"
    f"{OUTPUT_PATH}"
)

stage.GetRootLayer().Export(
    str(OUTPUT_PATH)
)

print("✓ Semantic USD exported")


# --------------------------------------------------
# Re-open exported USD
# --------------------------------------------------

print("\nRe-opening exported USD...")

test_stage = Usd.Stage.Open(
    str(OUTPUT_PATH)
)

if test_stage is None:

    raise RuntimeError(
        "Failed to re-open exported USD."
    )

print("✓ Exported USD opened successfully")


# --------------------------------------------------
# Validate persistence
# --------------------------------------------------

print("\nValidating persisted semantics...")

persisted_results = semantic_manager.inspect(
    test_stage
)


persisted_invalid = [
    result
    for result in persisted_results
    if not result.get("valid", False)
]


if persisted_invalid:

    raise RuntimeError(
        "Persisted semantic validation failed."
    )


# --------------------------------------------------
# Final summary
# --------------------------------------------------

print("\n========================================")
print("SEMANTIC TEST PASSED")
print("========================================")

print(
    f"Objects labeled : "
    f"{len(persisted_results)}"
)

print(
    f"Output USD      : "
    f"{OUTPUT_PATH}"
)

print(
    "\nThe original golden_scene.usd "
    "was NOT modified."
)

print(
    "\nNext step: inspect semantic_test.usd "
    "visually in WebRTX."
)


simulation_app.close()
