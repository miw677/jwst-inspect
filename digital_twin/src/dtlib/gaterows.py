"""The line every named check of the release gate reports: what was expected, what was measured, the threshold, and the status."""

from __future__ import annotations

from typing import Any

STATUSES = ("PASS", "FAIL", "BLOCKED", "REPORTED")


def row(check: str, name: str, expected: str, measured: str, threshold: str, passed: bool | None, detail: list[str] | None = None, *, blocked: bool = False) -> dict[str, Any]:
    """One line of a check: judged, reported without judgement when `passed` is None, or blocked by an input it could not use."""
    status = "BLOCKED" if blocked else "REPORTED" if passed is None else "PASS" if passed else "FAIL"
    return {"check": f"{check}.{name}", "expected": expected, "measured": measured, "threshold": threshold, "status": status, "detail": detail or []}


def passed(rows: list[dict[str, Any]]) -> bool:
    """A check passes when it judged something and every required row passed; a blocked row stops it as a failed one does."""
    required = [r for r in rows if r["status"] != "REPORTED"]
    return bool(required) and all(r["status"] == "PASS" for r in required)


def failed(rows: list[dict[str, Any]]) -> list[str]:
    """Names of the rows that failed."""
    return [r["check"] for r in rows if r["status"] == "FAIL"]
