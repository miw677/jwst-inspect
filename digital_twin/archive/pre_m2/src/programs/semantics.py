"""Author and read the semantic label the three consumers expect, from one value.

The contract reads a plain string attribute, the renderer reads the UsdSemantics labels schema, and the Group 2
generator bridge reads a token attribute; one function writes all three so they can never disagree.
"""

from __future__ import annotations

from pxr import Sdf, Usd, UsdSemantics

LABEL_ATTRIBUTE = "semantic:class"
LABEL_INSTANCE = "class"
GROUP2_ATTRIBUTE = "semanticClass"


def author_labels(prim: Usd.Prim, label: str, *, label_attribute: str = LABEL_ATTRIBUTE, label_instance: str = LABEL_INSTANCE, group2_attribute: str = GROUP2_ATTRIBUTE) -> None:
    """Write the class as the contract string, the UsdSemantics labels array and the bridge token on one prim."""
    prim.CreateAttribute(label_attribute, Sdf.ValueTypeNames.String).Set(label)
    UsdSemantics.LabelsAPI.Apply(prim, label_instance).CreateLabelsAttr([label])
    prim.CreateAttribute(group2_attribute, Sdf.ValueTypeNames.Token).Set(label)


def read_label(prim: Usd.Prim, *, label_attribute: str = LABEL_ATTRIBUTE, label_instance: str = LABEL_INSTANCE) -> str:
    """Return the prim's class from the labels schema first, then the contract attribute, else an empty string."""
    if prim.HasAPI(UsdSemantics.LabelsAPI, label_instance):
        labels = UsdSemantics.LabelsAPI(prim, label_instance).GetLabelsAttr().Get()
        if labels:
            return str(labels[0])
    attribute = prim.GetAttribute(label_attribute)
    value = attribute.Get() if attribute else None
    return str(value) if value else ""
