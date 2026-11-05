#!/usr/bin/env python3
"""W34: seven names crossed a checkpoint boundary that the contract checker was told to ignore.

The checkpoint contract is derived from the notebook: for each guarded region, the names it binds that a later
cell reads. It restores exactly those on a resume, so a name missing from it is a `NameError` on the resumed
attempt and nowhere else. The deriving pass excluded every name beginning with an underscore, on the convention
that such a name is a cell-local temporary. Six regions have one that is not.

Measured: a resume of 20260808T213510Z reached the roughness calibration and died on `NameError: name
'_patch_tangent_normals' is not defined`, a dictionary the BRDF region builds and a figure four cells later
reads. The other six were latent behind it, each one a resume failure waiting for its own step to be reached.
The convention is fine; the checker enforcing it as an exclusion was not. A name that crosses a region boundary
is a dependency of that region whatever it is called, and the checker now says so.

Five of the seven are ordinary data and join the contract. Two are not: the GPU monitor's `Popen` and the file
its output goes to cannot be pickled, and should not be, because a restored monitor handle would be a handle to
a process this attempt never started. They are bound defensively where they are read instead, which states the
same fact the other way round: on a resume that restores that step there is no monitor running here, and the
teardown has nothing to stop.
"""
CHECKER_OLD = '''            steps[step]["bound"] |= {n for n in scope.bound if not n.startswith("_")} - EXCLUDE'''

CHECKER_NEW = '''            # No underscore exclusion. A leading underscore is this notebook's convention for a cell-local
            # temporary, and treating it as one here hid seven names that six regions bind and later cells read;
            # the first of them ended a resumed run with a NameError twelve steps past the region that built it.
            # What decides whether a name belongs in the contract is whether it crosses the boundary.
            steps[step]["bound"] |= set(scope.bound) - EXCLUDE'''

BRDF_OLD = '''    "brdf_calibration": [
        "SPECULAR_PROBE_ROUGHNESS",
        "brdf_raw"
    ],'''

BRDF_NEW = '''    "brdf_calibration": [
        "SPECULAR_PROBE_ROUGHNESS",
        "brdf_raw",
        "_patch_tangent_normals"
    ],'''

FACTORIAL_OLD = '''    "brdf_factorial": [
        "factorial_cells"
    ],'''

FACTORIAL_NEW = '''    "brdf_factorial": [
        "factorial_cells",
        "_factorial_levels"
    ],'''

LODS_OLD = '''    "collider_lods": [
        "lod_specs",'''

LODS_NEW = '''    "collider_lods": [
        "_physics_default_prim",
        "lod_specs",'''

SMOKE_OLD = '''    "physics_smoke": [
        "physics_smoke_df",'''

SMOKE_NEW = '''    "physics_smoke": [
        "_authored_row",
        "physics_smoke_df",'''

RADIO_OLD = '''    "radiometric_calibration": [
        "SUN_INTENSITY_PHYSICAL",'''

RADIO_NEW = '''    "radiometric_calibration": [
        "_radio_raw",
        "SUN_INTENSITY_PHYSICAL",'''

DMON_OLD = '''if _dmon_proc is not None:'''

DMON_NEW = '''# The monitor's process and the file it writes to cannot be pickled, so they are deliberately not in the dcgm
# step's checkpoint contract, and a resume that restores that step arrives here with neither name bound. That is
# the truth of the situation rather than a gap in it: no monitor is running in this process, so there is nothing
# to stop. Binding them from the namespace says exactly that, where the alternative is a NameError.
_dmon_proc = globals().get("_dmon_proc")
_dmon_handle = globals().get("_dmon_handle")
if _dmon_proc is not None:'''


def apply(nbk):
    nbk.sub(BRDF_OLD, BRDF_NEW)
    nbk.sub(FACTORIAL_OLD, FACTORIAL_NEW)
    nbk.sub(LODS_OLD, LODS_NEW)
    nbk.sub(SMOKE_OLD, SMOKE_NEW)
    nbk.sub(RADIO_OLD, RADIO_NEW)
    nbk.sub(DMON_OLD, DMON_NEW)
