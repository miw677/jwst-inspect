#!/usr/bin/env python3
"""W16: keep every dispatched table read through the surface both backends carry.

Section 3.2 adds the four cuDF methods this notebook calls to pandas, so a data path can move between host and
device on a measurement rather than on a rewrite. The optical-constants audit stepped outside it: it called
`.unique()` on a column and then `.to_arrow()` on the result. cuDF's `unique` returns a Series, which carries
`to_arrow`; pandas' returns a numpy array, which does not, and the dispatcher chooses pandas for a frame this
small. The audit read the distinct materials straight off the column instead, and section 3.2 now says which
methods are on the surface and which are deliberately not.
"""
UNIQUE_OLD = '''materials_covered = nk_summary[nk_summary["covers_visible_band"]]["material"].unique()
nk_all_covered = bool(set(["Au", "Al", "Si"]).issubset(set(materials_covered.to_arrow().to_pylist())))'''

UNIQUE_NEW = '''# The distinct materials come off the column through the Arrow surface rather than through a `unique()` whose
# return type is the one place the two backends still differ: cuDF returns a Series and pandas a numpy array, and
# only one of the two carries the method the next line would have called on it.
materials_covered = set(nk_summary[nk_summary["covers_visible_band"]]["material"].to_arrow().to_pylist())
nk_all_covered = bool({"Au", "Al", "Si"}.issubset(materials_covered))'''

SURFACE_OLD = '''_compat_probe = pd.DataFrame({"a": [1, 2], "b": ["x", "y"]})'''

SURFACE_NEW = '''# What is deliberately not on the surface: any method whose return type differs between the two backends rather
# than only its device. `unique()` is the one this notebook reached for; cuDF returns a Series and pandas a numpy
# array, so a caller that chained `.to_arrow()` onto it worked on device and raised AttributeError on host, in a
# cell far from here. Distinct values are read as `set(frame[column].to_arrow().to_pylist())` instead, and the
# assertion below is what keeps the divergence documented where the surface is defined.
_compat_probe = pd.DataFrame({"a": [1, 2], "b": ["x", "y"]})
assert not hasattr(pd.Series(["x", "x"]).unique(), "to_arrow"), \\
    ("pandas' unique() returns a numpy array, which is why distinct values are read through the column's own "
     "Arrow surface rather than by chaining onto unique(); if this ever changes, the note above changes with it")'''


def apply(nbk):
    nbk.sub(UNIQUE_OLD, UNIQUE_NEW)
    nbk.sub(SURFACE_OLD, SURFACE_NEW)
