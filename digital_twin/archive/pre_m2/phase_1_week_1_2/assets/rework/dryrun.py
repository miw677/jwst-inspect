#!/usr/bin/env python3
"""Apply workstream modules to a scratch copy of the notebook, so a module can be checked while a run holds the
real file. Usage: dryrun.py /path/to/copy.ipynb w04 [w05 ...]"""
import importlib
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

import apply_rework
from nbedit import Notebook, check_embedded_scripts


def main(argv):
    target, ids = Path(argv[0]), argv[1:]
    wanted = [w for w in apply_rework.WORKSTREAMS if not ids or w[0] in ids]
    assert wanted, f"no workstream matched {ids}"
    nbk = Notebook(path=target, backup_tag="dryrun")
    for wid, module_name, description in wanted:
        module = importlib.import_module(module_name)
        before = nbk.edits
        module.apply(nbk)
        print(f"  {wid} {description}: {nbk.edits - before} edit operation(s)")
    check_embedded_scripts(nbk.nb, [s for s in apply_rework.EMBEDDED_SCRIPTS if any(f"{s} = " in c.source for c in nbk.nb.cells)])
    nbk.save()


if __name__ == "__main__":
    main(sys.argv[1:])
