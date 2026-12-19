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
