"""Compare civil calendar controls with independent Astropy UTC arithmetic."""

import argparse
import calendar
import json
import uuid
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np
from astropy.time import Time

from observatory.calendar_time import coordinate, day_epoch
from observatory.common import atomic_json, knob, sha256
from observatory.ephemeris import Reference
from observatory.layout import package_root


def main(root):
    reference = Reference(root, json.loads((root / "outputs/config.json").read_text()))
    rows = []
    tolerance = knob("OBS_CALENDAR_TEST_TOL_S", 0.000002)
    years = list(map(int, knob("OBS_CALENDAR_TEST_YEARS", "2016,2024,2026").split(",")))
    for year in years:
        days = 366 if calendar.isleap(year) else 365
        for day in np.linspace(0, days, knob("OBS_CALENDAR_TEST_SAMPLES", 31)):
            date = datetime(year, 1, 1) + timedelta(days=int(day))
            start = Time(date, scale="utc")
            end = Time(date + timedelta(days=1), scale="utc")
            independent = start + (end - start) * float(day - int(day))
            epoch = day_epoch(reference, year, day)
            actual = coordinate(reference, epoch)
            expected_year = int(independent.utc.isot[:4])
            expected_day = float(day) if day < days else 0.0
            astropy_epoch = reference.epoch(independent.utc.to_value("isot", subfmt="date_hms"))
            roundtrip = day_epoch(reference, actual["year"], actual["day"])
            error = abs(epoch - roundtrip)
            if actual["year"] != expected_year or abs(actual["day"] - expected_day) * 86400 > tolerance or error > tolerance:
                raise AssertionError(f"calendar round trip failed: {year} {day} {actual} error_s={error}")
            if abs(epoch - astropy_epoch) > knob("OBS_CALENDAR_ASTROPY_FORMAT_TOL_S", 0.000501):
                raise AssertionError("independent Astropy UTC conversion differs")
            rows.append({"year": year, "day": float(day), "et": epoch, "calendar": actual, "roundtrip_error_s": error, "independent_utc": independent.utc.isot})
        boundary = reference.epoch(f"{year + 1}-01-01T00:00:00")
        epsilon = knob("OBS_CALENDAR_BOUNDARY_TEST_S", 0.000125)
        for direction in (-1, 0, 1):
            epoch = boundary + direction * epsilon
            actual = coordinate(reference, epoch)
            if actual["year"] != (year if direction < 0 else year + 1):
                raise AssertionError("rounded display clock changed the physical calendar year")
            rows.append({"boundary_year": year, "offset_s": direction * epsilon, "calendar": actual})
        for invalid in (-1.0, days + 1.0, float("nan"), float("inf")):
            try:
                day_epoch(reference, year, invalid)
            except ValueError:
                pass
            else:
                raise AssertionError("invalid civil day was accepted")
        print(f"Calendar validation year={year} samples={len(rows)} leap_year={calendar.isleap(year)}", flush=True)
    leap = knob("OBS_CALENDAR_LEAP_SECOND_UTC", "2016-12-31T23:59:60.5")
    epoch = reference.epoch(leap)
    actual = coordinate(reference, epoch)
    if not actual["leap_second"] or abs(day_epoch(reference, actual["year"], actual["day"]) - epoch) > tolerance:
        raise AssertionError("UTC leap second failed the civil-day round trip")
    rows.append({"leap_second_utc": leap, "et": epoch, "calendar": actual})
    path = root / "outputs/validation/calendar" / uuid.uuid4().hex / "result.json"
    atomic_json(
        path,
        {
            "status": "passed",
            "checks": rows,
            "tolerance_s": tolerance,
            "source_sha256": sha256(package_root() / "src/observatory/calendar_time.py"),
            "scope": "civil UTC selection, leap years, leap seconds and physical year boundaries; native atomic path switching is separate",
        },
    )
    print(f"Calendar validation passed checks={len(rows)} result={path}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--attempt", required=True, type=Path)
    main(parser.parse_args().attempt)
