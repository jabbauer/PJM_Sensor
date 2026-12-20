"""Draft-only editor shared by Configure and Reconfigure."""

import probatio as vol
from homeassistant.data_entry_flow import section
from homeassistant.helpers import entity_registry as er
from homeassistant.helpers import selector
from homeassistant.util import dt as dt_util

from .const import COVER_MODE_OPTIONS, SENSOR_TYPES, ZONE_TO_PNODE_ID
from .settings import effective, validate

GROUPS = {
    "prices": ("zonal_lmp", "da_hrl_lmp"),
    "loads": ("instantaneous_total_load", "instantaneous_zone_load"),
    "forecasts": (
        "total_short_forecast",
        "total_load_forecast",
        "zone_short_forecast",
        "zone_load_forecast",
    ),
    "peaks": ("coincident_peak_prediction_system", "coincident_peak_prediction_zone"),
}
SYSTEM = {
    "instantaneous_total_load",
    "total_short_forecast",
    "total_load_forecast",
    "coincident_peak_prediction_system",
}


def schema(page, v):
    def field(k):
        return vol.Required(k, default=v[k])

    items = {}
    if page == "connection":
        items = {
            field("zone"): vol.In(sorted(ZONE_TO_PNODE_ID)),
            vol.Required("key_action", default="keep"): vol.In(
                ["keep", "replace", "remove"]
            ),
            vol.Optional("replacement"): selector.TextSelector(
                selector.TextSelectorConfig(type=selector.TextSelectorType.PASSWORD)
            ),
        }
    elif page == "sensors":
        for name, keys in GROUPS.items():
            items[vol.Required(name)] = section(
                vol.Schema(
                    {vol.Required(k, default=k in v["sensors"]): bool for k in keys}
                )
            )
    elif page == "prediction":
        items = {
            field(k): vol.All(vol.Coerce(int), vol.Range(min=0))
            for k in ("peak_threshold_system", "peak_threshold_zone")
        }
        items[field("experimental_coincident_logic")] = bool
    elif page == "protection":
        items = {
            field("cover_mode"): vol.In(list(COVER_MODE_OPTIONS)),
            field("max_daily_curtailment_minutes"): vol.All(
                vol.Coerce(int), vol.Range(min=1, max=180)
            ),
        }
    elif page == "polling":
        items = {field("polling"): vol.In(["compatibility", "optimized"])}
    return vol.Schema(items)


def changes(page, values, old):
    if page not in ("sensors", "connection"):
        return {
            k: v
            for k, v in values.items()
            if k in schema(page, old).schema and old.get(k) != v
        }
    result = {}
    if page == "sensors":
        selected = [
            k for group, keys in GROUPS.items() for k in keys if values[group][k]
        ]
        if set(selected) != set(old["sensors"]):
            result["sensors"] = selected
    if page == "connection":
        if values["zone"] != old["zone"]:
            result["zone"] = values["zone"]
        action = values["key_action"]
        key = (values.get("replacement") or "").strip()
        if action == "remove" and old.get("api_key"):
            result["api_key"] = ""
        elif action == "replace" and key and key != old.get("api_key"):
            result["api_key"] = key
    return result


class Editor:
    def begin(self, entry):
        self.target = entry
        self.original = effective(entry)
        self.generation = getattr(entry, "runtime_data", None)
        self.revision = getattr(entry, "modified_at", None)
        self.pending = {}
        self.connection_draft = {}

    def usage(self):
        if hasattr(self.generation, "usage"):
            return self.generation.usage(dt_util.now())
        return "", None

    def guard(self):
        if (
            self.original != effective(self.target)
            or self.generation is not getattr(self.target, "runtime_data", None)
            or self.revision != getattr(self.target, "modified_at", None)
            or (hasattr(self.generation, "is_set") and not self.generation.is_set())
        ):
            return self.async_abort(reason="stale")
        _, until = self.usage()
        if until:
            return self.async_abort(
                reason="active",
                description_placeholders={"until": dt_util.as_local(until).isoformat()},
            )
        return None

    def edit(self, page, values):
        errors = {}
        if values is not None:
            patch = changes(page, values, self.original)
            if page == "sensors":
                patch = {**self.connection_draft, **patch}
            if not patch:
                return self.async_abort(reason="unchanged")
            if blocked := self.guard():
                return blocked
            merged = {**self.original, **patch}
            if problem := validate(merged):
                if page == "connection" and problem in (
                    "max_sensors_exceeded_without_api_key",
                    "unsupported_da_zone",
                ):
                    # Resolve incompatible selections in the same transaction.
                    self.connection_draft = patch
                    page = "sensors"
                errors["base"] = problem
            else:
                self.pending = patch
                impacted = set(self.original["sensors"]) - set(merged["sensors"])
                if "zone" in patch:
                    impacted.update(set(self.original["sensors"]) - SYSTEM)
                if impacted or "zone" in patch or "api_key" in patch:
                    registry = er.async_get(self.hass)
                    names = [
                        row.entity_id
                        for row in er.async_entries_for_config_entry(
                            registry, self.target.entry_id
                        )
                        if any(row.unique_id.startswith(f"pjm_{k}_") for k in impacted)
                    ]
                    self.summary = (
                        ", ".join(
                            sorted(names)
                            or [SENSOR_TYPES[k][0] for k in sorted(impacted)]
                        )
                        or "—"
                    )
                    return self.confirm()
                return self.save()
        used, _ = self.usage()
        return self.async_show_form(
            step_id=page,
            data_schema=schema(page, self.original),
            errors=errors,
            description_placeholders={
                "usage": used or "—",
                "key": "✓" if self.original.get("api_key") else "—",
            },
        )

    def confirm(self):
        return self.async_show_form(
            step_id="confirm",
            data_schema=vol.Schema({}),
            description_placeholders={
                "affected": self.summary,
                "fields": ", ".join(
                    {
                        "zone": "utility zone",
                        "api_key": "API key",
                        "sensors": "sensor selection",
                    }.get(k, k)
                    for k in sorted(self.pending)
                ),
                "zone": self.pending.get("zone", self.original["zone"]),
            },
        )

    async def async_step_confirm(self, user_input=None):
        return self.confirm() if user_input is None else self.save()

    def save(self):
        if blocked := self.guard():
            return blocked
        data, options = dict(self.target.data), dict(self.target.options)
        for k, v in self.pending.items():
            # 2.3.1 reads only entry.data. Keep every shared field there so
            # rolling back cannot resurrect a removed sensor or a higher cap.
            if k == "polling":
                options[k] = v
            else:
                options.pop(k, None)
                data[k] = v
        if (
            data != self.target.data
            or getattr(self, "reconfiguring", False)
            or {"zone", "api_key"} & self.pending.keys()
        ):
            self.hass.config_entries.async_update_entry(
                self.target, data=data, options=options
            )
            return self.async_abort(reason="saved")
        return self.async_create_entry(title="", data=options)

    async def async_step_sensors(self, user_input=None):
        return self.edit("sensors", user_input)

    async def async_step_connection(self, user_input=None):
        return self.edit("connection", user_input)
