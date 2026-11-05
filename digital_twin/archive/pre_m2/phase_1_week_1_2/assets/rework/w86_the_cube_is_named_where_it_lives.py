"""The deactivation knob holds stage paths, so it stops being appended to the stage root.

Run 2704 stopped 13 minutes in at `physics_authoring`, on the assertion the previous workstream added:
`deactivated [] of the requested ['/root/Cube/Cube']`. The assertion was right and the code under it was
wrong. The stray cube sits at `/root/Cube/Cube`, an absolute path on the physics stage whose root prim is
itself named `root`; the resolver stripped the leading slash and appended what was left to the root prim,
asking for `/root/root/Cube/Cube`, which nothing is. The knob's own note called its values "relative to the
referenced asset root" while its default was written as an absolute path, and the two readings differ by
exactly one `root`.

So the knob is redefined as what every artifact already prints: absolute paths on the physics stage. That is
the form the ray study reports, the form the failure message showed, and the form someone diagnosing this
would paste back in. A value that is not absolute, or that names a prim outside the physics root, now fails
where it is read rather than resolving to a path that cannot exist.

Worth stating plainly, because it is the argument for the assertion rather than against it: the old code would
have silently deactivated nothing. The uncollided-ray ceiling was lowered to zero on the strength of that
deactivation, so the run would have gone on to fail hours later inside the ray study, or worse, passed with a
ceiling it did not earn. Failing at 13 minutes on a message naming both the requested path and the empty
result is the assertion doing its job.
"""
from __future__ import annotations

from nbedit import Notebook

PHYSICS_CELL = "physics_deactivated = []"
KNOB_CELL = 'PHYSICS_DEACTIVATE_PRIMS = [_p for _p in knob('


def _the_knob_says_the_paths_are_absolute(nb: Notebook) -> None:
    nb.sub(
        'PHYSICS_DEACTIVATE_PRIMS = [_p for _p in knob("PHYSICS_DEACTIVATE_PRIMS", "/root/Cube/Cube", '
        'source_note="prims deactivated on the physics stage before colliders are authored, as paths relative to '
        'the referenced asset root. The render stage deactivates this same cube along with the asset\'s own camera '
        'and lights, and the physics stage inheriting it is why the ray study reported 153 hits on geometry with no '
        'collider. Deactivating rather than deleting keeps the delivered asset unmodified and the omission visible '
        'in the layer").split(",") if _p.strip()]',
        'PHYSICS_DEACTIVATE_PRIMS = [_p for _p in knob("PHYSICS_DEACTIVATE_PRIMS", "/root/Cube/Cube", '
        'source_note="prims deactivated on the physics stage before colliders are authored, as absolute paths on '
        'that stage. Absolute, not relative to the asset root, because the physics stage\'s root prim is itself '
        'named root: a value read as relative and appended to the root gives /root/root/Cube/Cube, which is what '
        'stopped run 2704 at 13 minutes. Absolute is also the form every artifact prints, so a path copied out of '
        'the ray study or a failure message can be pasted back in. The render stage deactivates this same cube '
        'along with the asset\'s own camera and lights, and the physics stage inheriting it is why the ray study '
        'reported 153 hits on geometry with no collider. Deactivating rather than deleting keeps the delivered '
        'asset unmodified and the omission visible in the layer").split(",") if _p.strip()]',
        cell=KNOB_CELL,
    )


def _the_resolver_reads_them_as_written(nb: Notebook) -> None:
    nb.sub(
        "physics_deactivated = []\n"
        "for _relative in PHYSICS_DEACTIVATE_PRIMS:\n"
        '    _target = Sdf.Path(str(phys_root.GetPath())).AppendPath(_relative.lstrip("/"))\n'
        "    _prim = phys_stage.GetPrimAtPath(_target)\n"
        "    if not _prim or not _prim.IsValid():\n"
        "        continue\n"
        "    phys_stage.OverridePrim(_target).SetActive(False)\n"
        "    physics_deactivated.append(str(_target))\n"
        "assert len(physics_deactivated) == len(PHYSICS_DEACTIVATE_PRIMS), (\n"
        '    f"deactivated {physics_deactivated} of the requested {PHYSICS_DEACTIVATE_PRIMS} on the physics stage. A prim named here and "\n'
        '    "absent from the stage means the delivered asset changed shape under a knob that still claims to remove something from it, "\n'
        '    "and the uncollided-ray ceiling below is set to zero on the assumption that this deactivation happened")',
        "physics_deactivated = []\n"
        "for _path in PHYSICS_DEACTIVATE_PRIMS:\n"
        "    _path = _path.strip()\n"
        '    assert _path.startswith("/"), (\n'
        '        f"PHYSICS_DEACTIVATE_PRIMS entry {_path!r} is not an absolute stage path. These are read as written, because the '
        'physics root prim is named root and appending a relative path to it produced /root/root/... in an earlier revision")\n'
        "    _target = Sdf.Path(_path)\n"
        "    assert _target == phys_root.GetPath() or _target.HasPrefix(phys_root.GetPath()), (\n"
        '        f"{_path} is not under the physics root {phys_root.GetPath()}, so deactivating it would edit something this layer does not own")\n'
        "    _prim = phys_stage.GetPrimAtPath(_target)\n"
        "    if not _prim or not _prim.IsValid():\n"
        "        continue\n"
        "    phys_stage.OverridePrim(_target).SetActive(False)\n"
        "    physics_deactivated.append(str(_target))\n"
        "assert len(physics_deactivated) == len(PHYSICS_DEACTIVATE_PRIMS), (\n"
        '    f"deactivated {physics_deactivated} of the requested {PHYSICS_DEACTIVATE_PRIMS} on the physics stage, whose root prim is "\n'
        '    f"{phys_root.GetPath()} with children {[c.GetName() for c in phys_stage.GetPrimAtPath(phys_root.GetPath()).GetChildren()]}. "\n'
        '    "A prim named here and absent from the stage means either the path is wrong or the delivered asset changed shape under a knob "\n'
        '    "that still claims to remove something from it, and the uncollided-ray ceiling below is set to zero on the assumption that "\n'
        '    "this deactivation happened")',
        cell=PHYSICS_CELL,
    )


def apply(nb: Notebook) -> None:
    _the_knob_says_the_paths_are_absolute(nb)
    _the_resolver_reads_them_as_written(nb)
