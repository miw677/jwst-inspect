"""Dispatch the CPU validators, analyzers and audits: python -m observatory.validate <name> [args]; native <name> prints the in-Kit script path."""

import argparse
import runpy
import sys

from .layout import cli_dir, native_dir


def names():
    return sorted(p.stem for p in cli_dir("validate").glob("*.py") if p.stem != "__init__")


def native_names():
    return sorted(p.stem for p in native_dir().glob("*.py") if p.stem != "__init__")


def run(name, arguments):
    """Execute the legacy validator module as a script with its original argument surface."""
    if not (cli_dir("validate") / f"{name}.py").is_file():
        raise SystemExit(f"observatory.validate: unknown validator {name!r}; available: {', '.join(names())}")
    module = f"observatory.cli.validate.{name}"
    print(f"observatory.validate running {module} with arguments={arguments}", flush=True)
    sys.argv = [f"{name}.py", *arguments]
    runpy.run_module(module, run_name="__main__", alter_sys=True)


def main(argv=None):
    parser = argparse.ArgumentParser(prog="python -m observatory.validate", description=__doc__)
    parser.add_argument("name", nargs="?", help="validator name, or native to resolve an in-Kit diagnostic; omit to list validators")
    parser.add_argument("arguments", nargs=argparse.REMAINDER, help="arguments forwarded verbatim to the validator")
    args = parser.parse_args(argv)
    if args.name is None:
        for name in names():
            print(name)
        for name in native_names():
            print(f"native {name}")
        return 0
    if args.name == "native":
        # in-Kit diagnostics run through tools/observatory/run_native.py <script>; this resolves the script path only
        if not args.arguments:
            for name in native_names():
                print(name)
            return 0
        script = native_dir() / f"{args.arguments[0]}.py"
        if not script.is_file():
            raise SystemExit(f"observatory.validate: unknown native diagnostic {args.arguments[0]!r}; available: {', '.join(native_names())}")
        print(script)
        return 0
    run(args.name, args.arguments)
    return 0


if __name__ == "__main__":
    sys.exit(main())
