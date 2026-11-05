"""Map physical epochs to civil calendar controls without rounding year boundaries."""

import calendar
from datetime import datetime, timedelta

import numpy as np
import spiceypy as spice

from .ephemeris import SPICE_LOCK

# civil boundaries are fixed for a loaded kernel set; the runtime asks for them several times per frame
_EPOCH_CACHE = {}


def cached_epoch(reference, text):
    """reference.epoch(text) memoised per reference object; the kernels a reference loaded do not change while it lives."""
    key = (id(reference), text)
    value = _EPOCH_CACHE.get(key)
    if value is None:
        value = _EPOCH_CACHE[key] = reference.epoch(text)
    return value


def civil_day_seconds(reference, date):
    start = cached_epoch(reference, date.isoformat(timespec="seconds"))
    end = cached_epoch(reference, (date + timedelta(days=1)).isoformat(timespec="seconds"))
    return int(round(end - start))


def coordinate(reference, et):
    et = float(et)
    if not np.isfinite(et):
        raise ValueError("calendar epoch must be finite")
    with SPICE_LOCK:
        text = spice.et2utc(et, "ISOC", 9)
    year = int(text[:4])
    if et < cached_epoch(reference, f"{year}-01-01T00:00:00"):
        year -= 1
    elif et >= cached_epoch(reference, f"{year + 1}-01-01T00:00:00"):
        year += 1
    days = 366 if calendar.isleap(year) else 365
    date = datetime.fromisoformat(text[:10])
    hour, minute, second = map(float, text[11:].split(":"))
    day = (date - datetime(year, 1, 1)).days + (hour * 3600 + minute * 60 + second) / civil_day_seconds(reference, date)
    day = float(np.clip(day, 0.0, np.nextafter(float(days), 0.0)))
    return {
        "year": year,
        "day": day,
        "days": days,
        "leap_second": second >= 60.0,
        "convention": "UTC civil day offset; fractional days include the leap seconds in that civil day",
    }


def day_epoch(reference, year, day):
    days = 366 if calendar.isleap(year) else 365
    day = float(day)
    if not np.isfinite(day) or not 0 <= day <= days:
        raise ValueError(f"calendar {year} accepts day 0 through {days}; the final endpoint opens the next year")
    date = datetime(year, 1, 1) + timedelta(days=int(day))
    length = civil_day_seconds(reference, date)
    ticks = int(round((day - int(day)) * length * 1_000_000_000))
    if ticks >= length * 1_000_000_000:
        return reference.epoch((date + timedelta(days=1)).isoformat(timespec="seconds"))
    if ticks >= 86400 * 1_000_000_000:
        hour, minute, second = 23, 59, (ticks - 86400 * 1_000_000_000) / 1_000_000_000 + 60
    else:
        hour, remainder = divmod(ticks, 3600 * 1_000_000_000)
        minute, remainder = divmod(remainder, 60 * 1_000_000_000)
        second = remainder / 1_000_000_000
    return reference.epoch(f"{date.date().isoformat()}T{hour:02d}:{minute:02d}:{second:012.9f}")
