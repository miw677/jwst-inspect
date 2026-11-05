"""Two sidecar paths in the deployment-path agreement check were built by adding a string to a Path.

With the record now read where the deployed helper writes it, the test gate got past that assertion and into
the block behind it for the first time, where it failed on `unsupported operand type(s) for +: 'PosixPath' and
'str'`. Both lines had a parenthesis in the wrong place: `str(Path(x) + ".linear.npy")` adds the suffix to the
Path and then stringifies, where the intent was to stringify and then add. The surrounding code writes it the
other way round -- `Path(str(tool_png) + ".linear.npy")` -- so this is one block out of step with the file it
sits in rather than a disagreement about the convention.

The block had never executed. It sat behind an assertion that had never passed, so a defect that any single
execution would have caught survived into a five-hour run's critical path. The test below now executes these
two lines against files on disk, which is the only thing that would have caught them.
"""
from __future__ import annotations

from nbedit import Notebook

CHECK_CELL = 'render_spec_index_path = DIR_INTERFACE / "render_spec_index.json"'


def _the_governed_buffers_are_named_by_string(nb: Notebook) -> None:
    nb.sub(
        '    _linears = {k: np.load(str(Path(r["out_png"]) + ".linear.npy")) for k, r in _gov.items()}\n',
        '    _linears = {k: np.load(str(r["out_png"]) + ".linear.npy") for k, r in _gov.items()}\n',
        cell=CHECK_CELL,
    )


def _the_governed_silhouette_is_named_by_string(nb: Notebook) -> None:
    nb.sub(
        '    _agree_mask = np.load(str(tool_silhouette_npy)) & np.load(str(Path(_warm["out_png"]) + ".silhouette.npy"))\n',
        '    _agree_mask = np.load(str(tool_silhouette_npy)) & np.load(str(_warm["out_png"]) + ".silhouette.npy")\n',
        cell=CHECK_CELL,
    )


def apply(nb: Notebook) -> None:
    _the_governed_buffers_are_named_by_string(nb)
    _the_governed_silhouette_is_named_by_string(nb)
