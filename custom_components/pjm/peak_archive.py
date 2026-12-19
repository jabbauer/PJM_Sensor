"""Version 1 archive for tracked instantaneous peaks, independent of official 5CP."""

from datetime import datetime
from math import isfinite


def rank(rows, local):
    """Keep first equal reading, one maximum per local date, grouped by year."""
    days = {}
    for stamp, mw in rows:
        if stamp.tzinfo is None or not isinstance(mw, (int, float)) or not isfinite(mw):
            raise ValueError("Invalid peak timestamp or MW")
        day = local(stamp).date()
        if day not in days or mw > days[day][1]:
            days[day] = stamp, mw
    boards = {}
    for day, row in sorted(days.items(), key=lambda pair: -pair[1][1]):
        board = boards.setdefault(str(day.year), [])
        if len(board) < 5:
            board.append(row)
    return boards


def unpack(rows):
    return [(datetime.fromisoformat(ts), mw) for ts, mw in rows]


def pack(rows):
    return [[ts.isoformat(), mw] for ts, mw in rows]


async def verified_save(store, payload):
    """Check readback since HA storage may log a write failure without raising."""
    await store.async_save(payload)
    if await store.async_load() != payload:
        raise OSError("Peak store readback mismatch")


async def snapshot(store, rows, now, local):
    """Merge by date for crash replay and late observations. Caller holds writer lock."""
    previous = await store.async_load()
    if previous is None:
        previous = {}
    if not isinstance(previous, dict):
        raise TypeError("Invalid peak archive")
    years = previous.copy()
    boards = rank(rows, local)
    for key, old in previous.items():
        if old["provisional"] and int(key) < now.year:
            boards.setdefault(key, [])
    for key, incoming in boards.items():
        old = previous.get(key)
        existing = unpack(old["peaks"]) if old else []
        ranked = rank(existing + incoming, local)[key]
        provisional = int(key) >= now.year
        if old and existing == ranked and old["provisional"] == provisional:
            continue
        years[key] = {
            "peaks": pack(ranked),
            "local_dates": [local(ts).date().isoformat() for ts, _ in ranked],
            "time_zone": str(now.tzinfo),
            "source": "tracked_instantaneous_mw",
            "coverage": "unknown",
            "as_of": now.isoformat(),
            "provisional": provisional,
            "revision": old["revision"] + 1 if old else 1,
        }
    if years != previous:
        await verified_save(store, years)
