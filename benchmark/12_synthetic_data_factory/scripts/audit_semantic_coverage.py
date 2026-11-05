from isaacsim import SimulationApp

simulation_app = SimulationApp({
    "headless": True
})

from pathlib import Path
import yaml
import omni.usd
from pxr import UsdSemantics

from factory.semantics import SemanticManager


CONFIG_PATH = Path(
    "configs/experiment_jwst_semantic01.yaml"
)

with CONFIG_PATH.open("r") as f:
    config = yaml.safe_load(f)


scene_path = config["scene"]["usd"]


print("\n========================================")
print("SEMANTIC COVERAGE AUDIT")
print("========================================")

print(f"Scene : {scene_path}")
print(f"Config: {CONFIG_PATH}")


# --------------------------------------------------
# Load scene
# --------------------------------------------------

context = omni.usd.get_context()

context.open_stage(
    scene_path
)

for _ in range(20):
    simulation_app.update()

stage = context.get_stage()


# --------------------------------------------------
# Apply our semantic configuration
# --------------------------------------------------

semantic_manager = SemanticManager(
    config
)

semantic_manager.apply(
    stage
)


# --------------------------------------------------
# Find effective class label
#
# Walk upward through ancestors because some classes,
# such as /root/satellite, are applied to a parent
# rather than directly to every Mesh.
# --------------------------------------------------

def get_effective_class(prim):

    current = prim

    while current and current.IsValid():

        labels_api = (
            UsdSemantics.LabelsAPI.Get(
                current,
                "class"
            )
        )

        if labels_api:

            labels = (
                labels_api
                .GetLabelsAttr()
                .Get()
            )

            if labels:
                return list(labels)

        current = current.GetParent()

    return []


# --------------------------------------------------
# Audit every Mesh in the entire scene
# --------------------------------------------------

total_meshes = 0
labeled_meshes = 0
unlabeled_meshes = []

class_counts = {}


for prim in stage.Traverse():

    if prim.GetTypeName() != "Mesh":
        continue

    total_meshes += 1

    path = str(
        prim.GetPath()
    )

    labels = get_effective_class(
        prim
    )

    if labels:

        labeled_meshes += 1

        for label in labels:

            class_counts[label] = (
                class_counts.get(
                    label,
                    0
                )
                + 1
            )

    else:

        unlabeled_meshes.append(
            path
        )


# --------------------------------------------------
# Report
# --------------------------------------------------

print("\n========================================")
print("MESH COVERAGE")
print("========================================")

print(
    f"Total scene meshes : {total_meshes}"
)

print(
    f"Labeled meshes     : {labeled_meshes}"
)

print(
    f"Unlabeled meshes   : {len(unlabeled_meshes)}"
)

if total_meshes:

    print(
        f"Coverage           : "
        f"{100 * labeled_meshes / total_meshes:.2f}%"
    )


print("\n========================================")
print("EFFECTIVE CLASS COUNTS")
print("========================================")

for label, count in sorted(
    class_counts.items(),
    key=lambda item: item[1],
    reverse=True
):

    print(
        f"{label:24s} {count:5d}"
    )


print("\n========================================")
print("UNLABELED MESH PATHS")
print("========================================")

if not unlabeled_meshes:

    print(
        "PASS: every Mesh in the scene has "
        "an effective class label."
    )

else:

    for index, path in enumerate(
        unlabeled_meshes,
        start=1
    ):

        print(
            f"{index:03d}. {path}"
        )


simulation_app.close()
