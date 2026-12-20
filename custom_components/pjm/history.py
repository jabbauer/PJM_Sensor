"""Read-only tracked annual boards. No upstream requests or household data."""

import probatio as vol
from homeassistant.components import websocket_api
from homeassistant.helpers import config_validation as cv
from homeassistant.helpers import entity_registry as er
from homeassistant.helpers.storage import Store

from .const import (
    CONF_COINCIDENT_PEAK_PREDICTION_SYSTEM,
    CONF_COINCIDENT_PEAK_PREDICTION_ZONE,
)


async def async_history(hass, entity_id):
    entity = er.async_get(hass).async_get(entity_id)
    if not entity or entity.platform != "pjm" or not entity.config_entry_id:
        return {}
    for kind in (
        CONF_COINCIDENT_PEAK_PREDICTION_SYSTEM,
        CONF_COINCIDENT_PEAK_PREDICTION_ZONE,
    ):
        prefix = f"pjm_{kind}_"
        if entity.unique_id.startswith(prefix):
            zone = entity.unique_id[len(prefix) :]
            key = f"pjm_annual_{entity.config_entry_id}_{kind}_{zone}_tracked"
            return await Store(hass, 1, key).async_load() or {}
    return {}


@websocket_api.websocket_command(
    {vol.Required("type"): "pjm/peak_history", vol.Required("entity_id"): cv.entity_id}
)
@websocket_api.async_response
async def history(hass, connection, msg):
    entity_id = msg["entity_id"]
    if not connection.user.permissions.check_entity(entity_id, "read"):
        connection.send_error(msg["id"], "unauthorized", "Read access required")
        return
    connection.send_result(msg["id"], await async_history(hass, entity_id))


@websocket_api.websocket_command({vol.Required("type"): "pjm/sensors"})
@websocket_api.async_response
async def sensors(hass, connection, msg):
    """Return only live, authorized registry roles for the selected installations."""
    from .settings import effective

    registry = er.async_get(hass)
    result = []
    for entry in hass.config_entries.async_entries("pjm"):
        settings = effective(entry)
        zone = settings["zone"]
        for entity in er.async_entries_for_config_entry(registry, entry.entry_id):
            if (
                entity.platform != "pjm"
                or entity.disabled_by is not None
                or not connection.user.permissions.check_entity(
                    entity.entity_id, "read"
                )
                or hass.states.get(entity.entity_id) is None
            ):
                continue
            for role in settings["sensors"]:
                if entity.unique_id == role_id(role, zone):
                    result.append(
                        {
                            "entry": entry.entry_id,
                            "zone": zone,
                            "role": role,
                            "entity": entity.entity_id,
                        }
                    )
                    break
    connection.send_result(msg["id"], result)


def role_id(role, zone):
    from .const import ZONE_TO_PNODE_ID

    suffix = zone
    if role in ("instantaneous_total_load", "coincident_peak_prediction_system"):
        suffix = "PJM RTO"
    elif role in ("total_load_forecast", "total_short_forecast"):
        suffix = "RTO_COMBINED"
    elif role == "zonal_lmp":
        suffix = ZONE_TO_PNODE_ID.get(zone)
    return f"pjm_{role}_{suffix}"
