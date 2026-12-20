"""The PJM integration."""
from __future__ import annotations

import logging

from homeassistant.config_entries import ConfigEntry
from homeassistant.core import HomeAssistant
from homeassistant.const import Platform

from . import dashboard
from .const import (
    CONF_COVER_MODE,
    CONF_EXPERIMENTAL_COINCIDENT,
    DEFAULT_COVER_MODE,
)

_LOGGER = logging.getLogger(__name__)

DOMAIN = "pjm"
PLATFORMS = [Platform.SENSOR]


async def async_setup(hass, config):
    """Keep the dispatcher and read-only history API across entry reloads."""
    from homeassistant.components import websocket_api
    from homeassistant.const import EVENT_HOMEASSISTANT_CLOSE, EVENT_HOMEASSISTANT_STOP
    from homeassistant.core import callback
    from homeassistant.helpers.aiohttp_client import async_create_clientsession
    from homeassistant.helpers import service
    from homeassistant.exceptions import ServiceValidationError

    from .history import history, sensors
    from .dispatch import DATA_KEY, Dispatcher, single_send

    if DATA_KEY not in hass.data:
        session = async_create_clientsession(hass, auto_cleanup=False, middlewares=(single_send,))
        dispatcher = hass.data[DATA_KEY] = Dispatcher(session)

        @callback
        def stop(event):
            dispatcher.shutdown()

        @callback
        def detach(event):
            session.detach()

        hass.bus.async_listen_once(EVENT_HOMEASSISTANT_STOP, stop)
        hass.bus.async_listen_once(EVENT_HOMEASSISTANT_CLOSE, detach)
    async def refresh(entity, call):
        if getattr(entity, "_type", None) != "da_hrl_lmp":
            raise ServiceValidationError("Select a PJM day-ahead price sensor")
        # HA refreshes the targeted polling entity once after this handler.
        entity._force_price = True

    service.async_register_platform_entity_service(
        hass, DOMAIN, "refresh_day_ahead", entity_domain="sensor",
        schema={}, func=refresh,
    )
    websocket_api.async_register_command(hass, history)
    websocket_api.async_register_command(hass, sensors)
    await dashboard.async_prepare(hass)
    return True


async def async_setup_entry(hass: HomeAssistant, entry: ConfigEntry) -> bool:
    """Set up PJM from a config entry."""
    # Each reload has its own registration barrier. HA awaits entity addition
    # during forwarding, but never needs to await a provider response.
    from .settings import Runtime
    entry.runtime_data = Runtime()
    await hass.config_entries.async_forward_entry_setups(entry, PLATFORMS)
    entry.runtime_data.set()
    if attach := hass.data.get(dashboard.DATA_KEY):
        attach(entry)
    previous = (dict(entry.data),dict(getattr(entry, "options", {})))
    runtime = entry.runtime_data

    async def changed(hass, current):
        if getattr(current, 'runtime_data', None) is not runtime or not runtime.is_set():
            return
        if previous == (current.data, current.options):
            return
        await _async_update_options(hass, current, previous)

    entry.async_on_unload(entry.add_update_listener(changed))
    return True


async def _async_update_options(hass: HomeAssistant, entry: ConfigEntry, previous=None) -> None:
    """Own reload and attempt one rollback if the new entry fails."""
    if previous is None:
        await hass.config_entries.async_reload(entry.entry_id)
        return
    from homeassistant.components import persistent_notification

    runtime = entry.runtime_data
    runtime.clear()
    attempted = dict(entry.data), dict(entry.options)

    async def reload_once():
        try:
            return await hass.config_entries.async_reload(entry.entry_id)
        except Exception as exc:
            _LOGGER.error("PJM reload failed (%s)", type(exc).__name__)
            return False

    if await reload_once():
        return
    recovered = False
    if attempted == (entry.data, entry.options):
        hass.config_entries.async_update_entry(entry, data=previous[0], options=previous[1])
        recovered = await reload_once()
    persistent_notification.async_create(
        hass, "PJM settings could not be applied. " + (
            "Previous settings restored." if recovered else "Check the integration and reload it."
        ), title="PJM Sensor", notification_id=f"pjm_reload_{entry.entry_id}"
    )


async def async_unload_entry(hass: HomeAssistant, entry: ConfigEntry) -> bool:
    """Unload PJM config entry."""
    return await hass.config_entries.async_unload_platforms(entry, PLATFORMS)


async def async_migrate_entry(hass: HomeAssistant, entry: ConfigEntry) -> bool:
    """Migrate config entry when ConfigFlow.VERSION increases.

    v1 → v2 (2.3.0): add cover_mode + experimental_coincident_logic defaults.
    Existing sensors / zone / thresholds / API key are preserved.
    """
    _LOGGER.info(
        "Migrating PJM config entry %s from version %s",
        entry.entry_id,
        entry.version,
    )

    if entry.version == 1:
        new_data = {**entry.data}
        new_data.setdefault(CONF_COVER_MODE, DEFAULT_COVER_MODE)
        new_data.setdefault(CONF_EXPERIMENTAL_COINCIDENT, False)
        hass.config_entries.async_update_entry(entry, data=new_data, version=2)
        _LOGGER.info(
            "Migrated PJM entry %s to version 2 (cover_mode=%s, experimental=%s)",
            entry.entry_id,
            new_data.get(CONF_COVER_MODE),
            new_data.get(CONF_EXPERIMENTAL_COINCIDENT),
        )

    if entry.version > 2:
        _LOGGER.error(
            "PJM config entry %s is version %s; this integration only supports up to 2",
            entry.entry_id,
            entry.version,
        )
        return False

    return True
