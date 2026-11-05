"""Name private folders in an executed proof set by the publication's tokens so the set can travel inside a published package.

The same account-neutral tokens the observatory publisher writes into retained run records: a member's private scratch
folder becomes ${DT_PRIVATE_SCRATCH} (or ${DT_PRIVATE_SCRATCH2} in /data/scratch2) and a home folder ${HOME}; every other byte of the executed notebook is kept.
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

PRIVATE_FOLDERS = (
    (re.compile(r"/data/scratch/[A-Za-z0-9_.-]+(?![A-Za-z0-9_.-])"), "${DT_PRIVATE_SCRATCH}"),
    (re.compile(r"/data/scratch2/[A-Za-z0-9_.-]+(?![A-Za-z0-9_.-])"), "${DT_PRIVATE_SCRATCH2}"),
    (re.compile(r"/home/[A-Za-z0-9_.-]+(?![A-Za-z0-9_.-])"), "${HOME}"),
)
RUN_ROOT = re.compile(r"done\] status=\w+ green=True artifacts=\d+ root=(\S+?) elapsed_s=")


def portable(text: str) -> tuple[str, int]:
    """Return text with private folder names replaced by tokens, and the number of replacements."""
    total = 0
    for pattern, token in PRIVATE_FOLDERS:
        text, count = pattern.subn(token, text)
        total += count
    return text, total


def write_atomic(path: Path, text: str) -> None:
    """Replace one file through a sibling temporary."""
    temporary = path.with_name(path.name + ".portable")
    temporary.write_text(text, encoding="utf-8")
    temporary.replace(path)


def portable_notebook(notebook: Path) -> dict:
    """Tokenize one executed notebook in place and write its green run's summary, tokenized, beside it."""
    raw = notebook.read_text(encoding="utf-8")
    roots = RUN_ROOT.findall(raw)
    if not roots:
        raise SystemExit(f"refused: {notebook} names no green run root; only a green executed notebook becomes a portable proof")
    summary_path = Path(roots[-1]) / "reports/run_summary.json"
    summary, summary_count = portable(summary_path.read_text(encoding="utf-8"))
    json.loads(summary)
    text, count = portable(raw)
    json.loads(text)
    write_atomic(notebook, text)
    destination = notebook.parent / "verification_run_summary.json"
    write_atomic(destination, summary)
    receipt = {"notebook": str(notebook), "notebook_replacements": count, "run_summary": str(summary_path), "portable_run_summary": str(destination), "summary_replacements": summary_count}
    print(f"Portable proof notebook={notebook.name} replacements={count} run_summary={destination.name} summary_replacements={summary_count}", flush=True)
    return receipt


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("notebook", type=Path, help="executed .ipynb to tokenize in place before its HTML and PDF are exported")
    portable_notebook(parser.parse_args().notebook.resolve())


if __name__ == "__main__":
    main()
