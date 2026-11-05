#!/usr/bin/env python3
"""Rewrite references to the pre-2026-09-27 flat shared-asset paths in workstation launchers, installers and configs."""

import os
import re
import shutil
import sys
from pathlib import Path

ROOT = "/data/shared/assets"
BOUND = r"(?=[/\s\"'\\:;,)}\]]|$)"
RULES = [
    (re.compile(re.escape(ROOT) + r"/desktop(-admin)?" + BOUND), ROOT + r"/_workstation/desktop\1"),
    (re.compile(re.escape(ROOT) + r"/(icons|screenshots|diagrams|docs)" + BOUND), ROOT + r"/_workstation/\1"),
    (re.compile(re.escape(ROOT) + r"/digital_twin/flight_stages_v[0-9]+/"), ROOT + "/digital_twin/flight_stages/current/"),
    (re.compile(re.escape(ROOT) + r"/digital_twin/roman_side_by_side_v1/"), ROOT + "/digital_twin/roman_side_by_side/current/"),
    (re.compile(re.escape(ROOT) + r"/jwst_inspect_scene_v1_1/jwst_inspect_scene_v1_1\.usda"), ROOT + "/digital_twin/jwst_inspect_scene/current/jwst_inspect_scene_v1_1.usda"),
    (re.compile(re.escape(ROOT) + r"/jwst_side_by_side_v1/"), ROOT + "/digital_twin/jwst_side_by_side/current/"),
]


def rewrite(path: Path, backup_root: Path | None) -> int:
    text = path.read_text(encoding="utf-8")
    new, total = text, 0
    for regex, repl in RULES:
        new, n = regex.subn(repl, new)
        total += n
    if total == 0:
        return 0
    if backup_root is not None:
        dst = backup_root / str(path).lstrip("/")
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(path, dst)
    st = path.stat()
    tmp = path.with_name(f".{path.name}.repoint{os.getpid()}")
    tmp.write_text(new, encoding="utf-8")
    os.chown(tmp, st.st_uid, st.st_gid)
    os.chmod(tmp, st.st_mode & 0o7777)
    os.replace(tmp, path)
    return total


def main() -> int:
    backup_root = Path(sys.argv[1]) if sys.argv[1] != "-" else None
    changed = 0
    for arg in sys.argv[2:]:
        p = Path(arg)
        n = rewrite(p, backup_root)
        print(f"[REPOINT] {n:3d} replacement(s) in {p}")
        changed += bool(n)
    print(f"[REPOINT] {changed} file(s) changed of {len(sys.argv) - 2}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
