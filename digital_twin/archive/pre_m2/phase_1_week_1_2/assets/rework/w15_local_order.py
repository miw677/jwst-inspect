#!/usr/bin/env python3
"""W15: the optical-constants parser named its material before it used it.

`parse_nk_yaml` labelled each tabulated block's dataframe with the material, and unpacked the material from the
filename four lines below the loop that labelled them. Inside a function that is not a late global, it is a local
read before assignment, so the first call raised UnboundLocalError; the cell that calls it is eight minutes into
a run, which is where it was found. The unpacking moves above the loop, and check_order.py grew the pass that
would have caught it before submission.
"""
OLD = '''    doc = yaml.safe_load(path.read_text())
    tabs = [d for d in doc["DATA"] if str(d.get("type", "")).startswith("tabulated")]
    assert tabs, f"no tabulated DATA blocks in {path}"
    frames = []'''

NEW = '''    # The material and the source are read out of the filename here rather than after the loop, because the loop
    # labels each tabulated block's frame with the material: a name a function reads is a local from its first
    # assignment anywhere in the body, so unpacking below the loop made the label above it an UnboundLocalError.
    material, source = path.stem.split("_", 1)
    doc = yaml.safe_load(path.read_text())
    tabs = [d for d in doc["DATA"] if str(d.get("type", "")).startswith("tabulated")]
    assert tabs, f"no tabulated DATA blocks in {path}"
    frames = []'''

RETIRED = '''    material, source = path.stem.split("_", 1)
    merged["material"] = material'''

KEPT = '''    merged["material"] = material'''


def apply(nbk):
    index = nbk.sub(OLD, NEW)
    nbk.edit_at(index, RETIRED, KEPT)
    source = nbk.nb.cells[index].source
    assert source.count('material, source = path.stem.split("_", 1)') == 1, \
        "the filename is unpacked once, above every line that reads what it unpacks"
