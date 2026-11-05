"""Dispatch the input acquisition, preparation, scan and solve recipes: python -m observatory.data fetch|prepare|scan|solve <subject> [args]."""

import argparse
import runpy
import sys

from .layout import cli_dir

GROUPS = ("fetch", "prepare", "scan", "solve")


def subjects(group):
    """Recipe subjects available for one group, read from the modules on disk so the list never drifts from the code."""
    prefix = group + "_"
    return sorted(p.stem[len(prefix) :] for p in cli_dir("data").glob(f"{prefix}*.py"))


def run(group, subject, arguments):
    """Execute the legacy recipe module as a script with its original argument surface."""
    if group not in GROUPS:
        raise SystemExit(f"observatory.data: group must be one of {GROUPS}, got {group!r}")
    module = f"observatory.cli.data.{group}_{subject}"
    if not (cli_dir("data") / f"{group}_{subject}.py").is_file():
        raise SystemExit(f"observatory.data: unknown {group} subject {subject!r}; available: {', '.join(subjects(group))}")
    print(f"observatory.data running {module} with arguments={arguments}", flush=True)
    sys.argv = [f"{group}_{subject}.py", *arguments]
    runpy.run_module(module, run_name="__main__", alter_sys=True)


def main(argv=None):
    parser = argparse.ArgumentParser(prog="python -m observatory.data", description=__doc__)
    parser.add_argument("group", choices=GROUPS)
    parser.add_argument("subject", nargs="?", help="recipe subject; omit to list the subjects of the group")
    parser.add_argument("arguments", nargs=argparse.REMAINDER, help="arguments forwarded verbatim to the recipe")
    args = parser.parse_args(argv)
    if args.subject is None:
        for subject in subjects(args.group):
            print(f"{args.group} {subject}")
        return 0
    run(args.group, args.subject, args.arguments)
    return 0


if __name__ == "__main__":
    sys.exit(main())
