import sys

from isaacsim import SimulationApp


# ------------------------------------------------------------
# Start Isaac Sim
# ------------------------------------------------------------

simulation_app = SimulationApp(
    {
        "headless": True
    }
)


# ------------------------------------------------------------
# Imports that require the Isaac Sim environment
# ------------------------------------------------------------

from pxr import Usd


# ------------------------------------------------------------
# Command-line argument
# ------------------------------------------------------------

if len(sys.argv) != 2:

    print(
        "\nUsage:"
    )

    print(
        "  python scripts/inspect_usd.py <path_to_usd>"
    )

    print(
        "\nExample:"
    )

    print(
        "  python scripts/inspect_usd.py scenes/golden_scene.usd\n"
    )

    simulation_app.close()

    sys.exit(1)


usd_path = sys.argv[1]


# ------------------------------------------------------------
# Open USD stage
# ------------------------------------------------------------

stage = Usd.Stage.Open(
    usd_path
)


if stage is None:

    print(
        f"\nERROR: Could not open USD stage:"
    )

    print(
        f"  {usd_path}\n"
    )

    simulation_app.close()

    sys.exit(1)


# ------------------------------------------------------------
# Header
# ------------------------------------------------------------

print(
    "\n========================================"
)

print(
    "USD Scene Inspection"
)

print(
    "========================================"
)

print(
    f"\nUSD: {usd_path}\n"
)


# ------------------------------------------------------------
# Counters
# ------------------------------------------------------------

object_count = 0

semantic_count = 0

objects_without_semantics = []


# ------------------------------------------------------------
# Semantic-related keywords
#
# We are intentionally inspecting rather than modifying.
# This allows us to discover how the USD is authored.
# ------------------------------------------------------------

semantic_keywords = [
    "semantic",
    "class",
    "label",
    "instance"
]


# ------------------------------------------------------------
# Traverse USD
# ------------------------------------------------------------

for prim in stage.Traverse():

    prim_path = str(
        prim.GetPath()
    )

    prim_type = prim.GetTypeName()

    # Ignore internal Omniverse/Render infrastructure
    if (
        prim_path.startswith("/Render")
        or prim_path.startswith("/OmniverseKit")
    ):

        continue


    # --------------------------------------------------------
    # Only inspect geometry for semantic analysis
    # --------------------------------------------------------

    if prim_type not in [
        "Mesh",
        "Cube",
        "Sphere",
        "Cylinder"
    ]:

        continue


    object_count += 1


    print(
        "\n----------------------------------------"
    )

    print(
        f"Object: {prim_path}"
    )

    print(
        f"Type  : {prim_type}"
    )


    # --------------------------------------------------------
    # Inspect attributes
    # --------------------------------------------------------

    semantic_attributes = []


    for attribute in prim.GetAttributes():

        attribute_name = attribute.GetName()

        lower_name = attribute_name.lower()


        if any(
            keyword in lower_name
            for keyword in semantic_keywords
        ):

            semantic_attributes.append(
                attribute_name
            )


    # --------------------------------------------------------
    # Inspect relationships
    # --------------------------------------------------------

    semantic_relationships = []


    for relationship in prim.GetRelationships():

        relationship_name = relationship.GetName()

        lower_name = relationship_name.lower()


        if any(
            keyword in lower_name
            for keyword in semantic_keywords
        ):

            semantic_relationships.append(
                relationship_name
            )


    # --------------------------------------------------------
    # Report semantic information
    # --------------------------------------------------------

    if (
        semantic_attributes
        or semantic_relationships
    ):

        semantic_count += 1


        print(
            "Semantic information:"
        )


        if semantic_attributes:

            print(
                "  Attributes:"
            )

            for name in semantic_attributes:

                attribute = prim.GetAttribute(
                    name
                )

                print(
                    f"    {name} = {attribute.Get()}"
                )


        if semantic_relationships:

            print(
                "  Relationships:"
            )

            for name in semantic_relationships:

                relationship = prim.GetRelationship(
                    name
                )

                print(
                    f"    {name} -> {relationship.GetTargets()}"
                )


    else:

        print(
            "Semantic information: NONE"
        )

        objects_without_semantics.append(
            prim_path
        )


# ------------------------------------------------------------
# Summary
# ------------------------------------------------------------

print(
    "\n========================================"
)

print(
    "Semantic Inspection Summary"
)

print(
    "========================================"
)

print(
    f"Objects inspected          : {object_count}"
)

print(
    f"Objects with semantics     : {semantic_count}"
)

print(
    f"Objects without semantics  : "
    f"{len(objects_without_semantics)}"
)


if objects_without_semantics:

    print(
        "\nObjects without semantic information:"
    )

    for path in objects_without_semantics:

        print(
            f"  - {path}"
        )


print(
    "\n========================================"
)

print(
    "Inspection Complete"
)

print(
    "========================================\n"
)


# ------------------------------------------------------------
# Shutdown Isaac Sim
# ------------------------------------------------------------

simulation_app.close()
