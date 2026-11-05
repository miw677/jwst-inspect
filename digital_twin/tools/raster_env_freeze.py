"""Print the pinned freeze of the raster environment the running interpreter belongs to: pip's full freeze, with each local file:// build reference replaced by the public source the builder names for it, or else by its installed version, since those paths name the builder's machine and cannot be reinstalled."""

from __future__ import annotations

import argparse
import importlib.metadata
import re
import subprocess
import sys

LOCAL = re.compile(r"^(?P<name>[A-Za-z0-9_.\-]+) @ file://")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", action="append", default=[], help="name=url: the public source a locally built package was installed from, written as a direct reference")
    args = parser.parse_args(argv)
    sources = dict(spec.split("=", 1) for spec in args.source)
    frozen = subprocess.run([sys.executable, "-m", "pip", "freeze", "--all"], check=True, capture_output=True, text=True).stdout.splitlines()
    replaced = []
    for line in frozen:
        match = LOCAL.match(line)
        if not match:
            print(line)
            continue
        name = match["name"]
        print(f"{name} @ {sources[name]}" if name in sources else f"{name}=={importlib.metadata.version(name)}")
        replaced.append(name)
    unused = sorted(set(sources) - set(replaced))
    if unused:
        raise SystemExit(f"sources named for packages with no local reference: {unused}")
    print(f"[FREEZE] python={sys.executable} packages={len(frozen)} local_references={replaced} by_source={sorted(sources)}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
