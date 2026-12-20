"""PJM entry settings shared by the editor and the platform."""

import asyncio
from datetime import timedelta
from uuid import uuid4

from .const import (
    COVER_MODE_OPTIONS,
    DA_HRL_LMP_ZONES,
    DEFAULT_ACCURACY_THRESHOLD,
    DEFAULT_COVER_MODE,
    DEFAULT_MAX_CURTAILMENT_MINUTES,
    DEFAULT_PEAK_THRESHOLD_SYSTEM,
    DEFAULT_PEAK_THRESHOLD_ZONE,
    SENSOR_TYPES,
    ZONE_TO_PNODE_ID,
)

DEFAULTS = {
    "peak_threshold_zone": DEFAULT_PEAK_THRESHOLD_ZONE,
    "peak_threshold_system": DEFAULT_PEAK_THRESHOLD_SYSTEM,
    "accuracy_threshold": DEFAULT_ACCURACY_THRESHOLD,
    "cover_mode": DEFAULT_COVER_MODE,
    "experimental_coincident_logic": False,
    "max_daily_curtailment_minutes": DEFAULT_MAX_CURTAILMENT_MINUTES,
    "polling": "compatibility",
}


def effective(entry):
    return {**DEFAULTS, **entry.data, **getattr(entry, "options", {})}


def validate(values):
    sensors = values.get("sensors", [])
    if not sensors or not set(sensors) <= SENSOR_TYPES.keys():
        return "no_sensors_selected"
    if values.get("zone") not in ZONE_TO_PNODE_ID:
        return "unsupported_zone"
    if "da_hrl_lmp" in sensors and values["zone"] not in DA_HRL_LMP_ZONES:
        return "unsupported_da_zone"
    if not (values.get("api_key") or "").strip() and len(sensors) > 3:
        return "max_sensors_exceeded_without_api_key"
    v = {**DEFAULTS, **values}
    if (
        v["cover_mode"] not in COVER_MODE_OPTIONS
        or not 1 <= v["max_daily_curtailment_minutes"] <= 180
        # v2.3.1 accepted zero MW and arbitrary legacy accuracy values.
        # Accuracy is no longer editable and has no effect on live decisions.
        or any(v[k] < 0 for k in ("peak_threshold_zone", "peak_threshold_system"))
        or v["polling"] not in ("compatibility", "optimized")
    ):
        return "invalid_settings"
    return None


class Runtime(asyncio.Event):
    """Registration barrier and the current generation of enabled predictors."""

    def __init__(self):
        super().__init__()
        self.predictors = []
        self.generation = uuid4().hex
        self.prices = {}

    def usage(self, now):
        lines = []
        retry = None
        for sensor in self.predictors:
            budget = sensor._budget
            cap = sensor._daily_limit_seconds
            used = budget.seconds if budget.day == now.date().isoformat() else 0
            if budget.active:
                until = min(
                    budget.deadline(now, cap),
                    now.replace(minute=0, second=0, microsecond=0) + timedelta(hours=1),
                )
                used += max(
                    0,
                    min(now.timestamp(), until.timestamp())
                    - budget.checkpoint.timestamp(),
                )
                retry = max(retry or until, until)
            lines.append(
                f"{sensor._zone} Â· {used / 60:.2f} min / {cap / 60:g} min Â· {max(0, cap - used) / 60:.2f} min remaining"
            )
        return "\n".join(lines), retry
