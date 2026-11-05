"""Solar absorptance and normal emittance rows of named tables in Henninger 1984 (NASA RP-1121) and Kauder 2005 (NASA/TP-2005-212792), read from the text of the downloaded reports so every coating value has a page line behind it."""

from __future__ import annotations

import re
import subprocess
from pathlib import Path

import pandas as pd

ROW = re.compile(r"^\s*(?P<item>\S.*?)\s{2,}\"?\s*(?P<alpha>[0-9O]\.[0-9O]{2})\s+(?P<eps>[0-9O]\.[0-9O]{2})\s*\"?\s*$")
SUB_ROW = re.compile(r"^\s*(?P<item>[^\s].*?)\s{2,}(?P<alpha>[0-9O]\.[0-9O]{2})\s+(?P<eps>[0-9O]\.[0-9O]{2})\s*$")
VALUE = r"\d\.\d+(?:\s*[-\u00b1\u2013]\s*\d\.\d+)?|---"
KAUDER_ROW = re.compile(rf"^(?P<lead>\s*)(?P<item>\S.*?)\s{{2,}}(?P<alpha>{VALUE})\s{{2,}}(?P<eps>{VALUE})\s*$")
KAUDER_ONE = re.compile(rf"^\s*\S.*?\s{{2,}}(?:{VALUE})\s*$")


def report_text(pdf: Path) -> list[str]:
    """Layout-preserving text of the report, one entry per line."""
    out = subprocess.run(["pdftotext", "-layout", str(pdf), "-"], capture_output=True, text=True, check=True).stdout
    return out.splitlines()


def decoded_text(pdf: Path, shift: int) -> list[str]:
    """Layout text of a report whose table font stores each glyph shift code points below its character, decoded line by line; lines in a plain font pass through."""
    out = subprocess.run(["pdftotext", "-layout", str(pdf), "-"], capture_output=True, text=True, check=True).stdout
    # the shifted font puts control code points into its lines, some of which str.splitlines would treat as breaks
    lines = []
    for line in out.split("\n"):
        if "\x03" in line or any(ord(c) < 0x20 and c != "\t" for c in line):
            line = "".join(c if c == " " else (chr(ord(c) + shift) if ord(c) < 0x62 else c) for c in line)
        lines.append(line)
    return lines


def value_range(token: str) -> tuple[float, float]:
    """Low and high end of a table value, a single decimal or a range written with a dash or plus-minus sign; NaN for a missing value."""
    if token.strip() == "---":
        return float("nan"), float("nan")
    ends = [float(v) for v in re.findall(r"\d\.\d+", token)]
    return min(ends), max(ends)


def kauder_section(lines: list[str], start: str, stop: str) -> pd.DataFrame:
    """Rows of one Kauder table between its heading and its page number: an indented row takes the last unindented line without values as its parent, and a row with a missing value is left out."""
    head = next(k for k, line in enumerate(lines) if re.search(start, line))
    tail = next((k for k in range(head + 1, len(lines)) if re.search(stop, lines[k])), len(lines))
    rows, parent = [], None
    for k in range(head + 1, tail):
        line = lines[k].rstrip()
        if not line.strip():
            continue
        m = KAUDER_ROW.match(line)
        if m is None:
            # an unindented line with no value pair names the parent of the indented rows below it; a row with one value only is skipped
            if not line[:1].isspace() and not KAUDER_ONE.match(line) and not re.search(r"\d\.\d+\s*$", line):
                parent = re.sub(r"\s+", " ", line.strip())
            continue
        item = re.sub(r"\s+", " ", m.group("item").strip())
        if m.group("lead"):
            item = f"{parent} / {item}" if parent else item
        else:
            parent = None
        a_lo, a_hi = value_range(m.group("alpha"))
        e_lo, e_hi = value_range(m.group("eps"))
        if not (a_lo == a_lo and e_lo == e_lo):
            continue
        rows.append({"item": item, "alpha_lo": a_lo, "alpha_hi": a_hi, "eps_lo": e_lo, "eps_hi": e_hi, "alpha_s": 0.5 * (a_lo + a_hi), "epsilon_n": 0.5 * (e_lo + e_hi),
                     "line": k + 1, "raw_line": re.sub(r"\s+", " ", line.strip())})
    return pd.DataFrame(rows)


def read_tables(pdf: Path, spec: dict, reader: str, shift: int = 0) -> dict[str, pd.DataFrame]:
    """Every named table of one report by its reader, each row carrying the low and high end of its absorptance and emittance."""
    if reader == "kauder":
        lines = decoded_text(pdf, shift)
        return {name: kauder_section(lines, s["start"], s["stop"]) for name, s in spec.items()}
    if reader != "henninger":
        raise ValueError(f"unknown coating reader {reader!r}")
    out = {}
    for name, t in tables(pdf, spec).items():
        out[name] = t.assign(alpha_lo=t.alpha_s, alpha_hi=t.alpha_s, eps_lo=t.epsilon_n, eps_hi=t.epsilon_n) if len(t) else t
    return out


def number(token: str) -> float:
    """A two-decimal value with the scan's letter O read as zero."""
    return float(token.replace("O", "0"))


def section(lines: list[str], start: str, stop: str, after: str | None = None) -> pd.DataFrame:
    """Rows between the first line matching start (after the first line matching after, when given) and the next line matching stop."""
    i = 0
    if after is not None:
        i = next(k for k, line in enumerate(lines) if re.search(after, line))
    head = next(k for k in range(i, len(lines)) if re.search(start, lines[k]))
    tail = next((k for k in range(head + 1, len(lines)) if re.search(stop, lines[k])), len(lines))
    rows = []
    for k in range(head + 1, tail):
        m = ROW.match(lines[k])
        if m:
            rows.append({"item": re.sub(r"\s+", " ", m.group("item").strip(' "')), "alpha_s": number(m.group("alpha")), "epsilon_n": number(m.group("eps")), "line": k + 1, "raw_line": lines[k].strip()})
    return pd.DataFrame(rows)


def tables(pdf: Path, spec: dict) -> dict[str, pd.DataFrame]:
    """Every named table of a coating specification: {name: {start, stop, after}} regular expressions over the report text."""
    lines = report_text(pdf)
    return {name: section(lines, s["start"], s["stop"], s.get("after")) for name, s in spec.items()}
