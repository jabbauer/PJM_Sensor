"""Day-ahead cadence and the optional local consumer contract."""

import math
from datetime import UTC, datetime, time, timedelta
from zoneinfo import ZoneInfo

EASTERN = ZoneInfo("America/New_York")
FIVE = timedelta(minutes=5)


def compatible(hass, entity):
    """Unknown or still-loading consumers cannot authorize a longer interval."""
    if not entity or not hass:
        return False
    for entry in hass.config_entries.async_entries("hvac_manager"):
        if getattr(entry, "disabled_by", None):
            continue
        manager = getattr(entry, "runtime_data", None)
        settings = getattr(manager, "configured_settings", {})
        if settings.get("raw_da") and settings.get("raw_da") != entity:
            continue
        if (
            getattr(manager, "pjm_poll_contract", None) != 1
            or getattr(manager, "closed", True)
            or settings.get("raw_da") != entity
        ):
            return False
    return True


def starts(day, zone):
    a, b = (
        datetime.combine(day + timedelta(days=i), time.min, zone).astimezone(UTC)
        for i in (0, 1)
    )
    return [a + timedelta(hours=i) for i in range(int((b - a).total_seconds() / 3600))]


def cutoff(day, zone):
    """Only defer when next Eastern midnight opens the last local slot."""
    boundary = datetime.combine(day + timedelta(days=1), time.min, EASTERN)
    last = datetime.combine(day + timedelta(days=1), time.min, zone).astimezone(
        UTC
    ) - timedelta(hours=1)
    if last != boundary.astimezone(UTC):
        return None
    return datetime.combine(day, time(12), EASTERN).astimezone(UTC)


def classify(rows, day, zone):
    """A complete delivery day is an exact set of real UTC starts."""
    expected = starts(day, zone)
    seen = {}
    try:
        for row in rows:
            ts = datetime.fromisoformat(row["start_utc"])
            price = row["price"]
            if (
                ts.utcoffset() is None
                or type(price) not in (float, int)
                or not math.isfinite(price)
            ):
                return "invalid"
            ts = ts.astimezone(UTC)
            if ts not in expected or (ts in seen and seen[ts] != price):
                return "invalid"
            if (
                "start_local" in row
                and datetime.fromisoformat(row["start_local"]) != ts
            ):
                return "invalid"
            seen[ts] = price
    except (TypeError, KeyError, ValueError, OverflowError):
        return "invalid"
    if len(seen) == len(expected):
        return "complete"
    if cutoff(day, zone) is not None and set(seen) == set(expected[:-1]):
        return "pending"
    return "partial"


def outlook_due(now, day, zone, rows):
    """Look for the next Eastern market day, even when today is complete."""
    if now < datetime.combine(day, time(12), EASTERN):
        return False
    tomorrow = day + timedelta(days=1)
    expected = [
        t for t in starts(tomorrow, zone) if t.astimezone(EASTERN).date() <= tomorrow
    ]
    received = {datetime.fromisoformat(row["start_utc"]) for row in rows}
    return any(t not in received for t in expected)


def deadline(success, zone, kind, enabled):
    if kind == "complete":
        return None
    local = success.astimezone(zone)
    limit = cutoff(local.date(), zone)
    if enabled and kind == "pending" and limit and success < limit:
        return min(success + timedelta(minutes=30), limit)
    return success + FIVE


def publish(sensor, now, enabled):
    runtime = getattr(sensor._pjm_data, "registered", None)
    if not hasattr(runtime, "prices") or not getattr(sensor, "entity_id", None):
        return
    if not runtime.is_set() or sensor._pjm_data.closed:
        return
    stamp = sensor._da_hrl_as_of
    due = sensor._da_due
    runtime.prices[sensor.entity_id] = {
        "version": 1,
        "entry": sensor._pjm_data.entry_id,
        "entity": sensor.entity_id,
        "generation": runtime.generation,
        "zone": sensor._identifier,
        "day": sensor._da_hrl_day.isoformat() if sensor._da_hrl_day else None,
        "as_of": stamp,
        "policy": "optimized" if enabled else "compatibility",
        "failed": sensor._da_failed,
        "due": due.isoformat() if due else None,
    }
