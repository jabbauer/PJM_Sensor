"""Exercise published v2.3.1 and this checkout in isolated HA storage, offline."""

import asyncio
import importlib
import io
import subprocess
import sys
import zipfile
from datetime import datetime, timedelta
from pathlib import Path
from tempfile import TemporaryDirectory
from types import MappingProxyType
from unittest.mock import AsyncMock, Mock, patch
from zoneinfo import ZoneInfo

from homeassistant.config_entries import ConfigEntries, ConfigEntry
from homeassistant.core import HomeAssistant
from homeassistant.helpers import device_registry as dr
from homeassistant.helpers import entity_registry as er
from homeassistant.util import dt as dt_util

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from custom_components import pjm
from custom_components.pjm import sensor, settings
from custom_components.pjm.config_flow import PJMOptionsFlowHandler
from custom_components.pjm.dispatch import DATA_KEY

RELEASE = "1e6de72c5906d8a2e8620266ce86548f4041679f"


def baseline(directory):
    data = subprocess.check_output(
        ["git", "archive", "--format=zip", RELEASE, "custom_components/pjm"], cwd=ROOT
    )
    with zipfile.ZipFile(io.BytesIO(data)) as archive:
        archive.extractall(directory)
    sys.path.insert(0, str(Path(directory) / "custom_components"))
    return importlib.import_module("pjm.config_flow"), importlib.import_module(
        "pjm.sensor"
    )


async def platform(module, hass, entry):
    items = []
    entry.runtime_data = settings.Runtime()
    with patch.object(module, "async_get_clientsession", create=True):
        await module.async_setup_entry(
            hass, entry, lambda entities, initial: items.extend(entities)
        )
    entry.runtime_data.set()
    return {i.unique_id: i for i in items}


async def run(directory, old_flow, old_sensor, zone, key, legacy=False):
    hass = HomeAssistant(directory)
    hass.config_entries = ConfigEntries(hass, {})
    dr.async_setup(hass)
    await dr.async_load(hass, load_empty=True)
    await er.async_load(hass, load_empty=True)
    registry = er.async_get(hass)
    hass.data[DATA_KEY] = Mock(clock=lambda: 0)
    f = old_flow.PJMConfigFlow()
    f.flow_id = "legacy"
    data = {
        "zone": zone,
        "api_key": key,
        "accuracy_threshold": 95.0,
        "peak_threshold_zone": 0,
        "cover_mode": "intermediate",
        "max_daily_curtailment_minutes": 87,
    }
    for role in old_flow.SENSOR_OPTIONS:
        data[role] = bool(key) or role in (
            "zonal_lmp",
            "da_hrl_lmp",
            "zone_short_forecast",
        )
    submitted = f._build_schema()(data)
    original = (await f.async_step_user(submitted))["data"]
    if legacy:
        for k in (
            "cover_mode",
            "experimental_coincident_logic",
            "max_daily_curtailment_minutes",
        ):
            original.pop(k)
    entry = ConfigEntry(
        domain="pjm",
        version=1 if legacy else 2,
        minor_version=1,
        source="user",
        discovery_keys=MappingProxyType({}),
        unique_id=None,
        title="Existing PJM",
        data=dict(original),
        options={},
        subentries_data=[],
    )
    with patch.object(ConfigEntries, "async_setup", AsyncMock(return_value=True)):
        await hass.config_entries.async_add(entry)
    old = await platform(old_sensor, hass, entry)
    assert len(old) == (10 if key else 3)
    before = {}
    now = dt_util.now()
    peaks = [(now.replace(month=7, day=i + 1), 180000 - i * 1000) for i in range(5)]
    for i, (uid, obj) in enumerate(old.items()):
        row = registry.async_get_or_create(
            "sensor",
            "pjm",
            uid,
            config_entry=entry,
            suggested_object_id="custom_meter_" + str(i),
            disabled_by=er.RegistryEntryDisabler.USER if i == 0 else None,
        )
        if isinstance(obj, old_sensor.PJMSensor):
            # Legacy code sets these only during its first provider update.
            obj._observed_roc = obj._forecast_roc = None
        before[uid] = (row.id, row.entity_id, row.disabled_by)
        if isinstance(obj, old_sensor.CoincidentPeakPredictionSensor):
            obj._top_five_peaks = peaks
            obj._last_reset_date = now.date()
            await obj._async_save_peaks()
            obj._budget_loaded = True
            obj._budget.advance(now - timedelta(minutes=20), True, 3600)
            obj._budget.advance(now - timedelta(minutes=5), False, 3600)
            obj._cover5cp_armed_any = True
            obj._cover5cp_first_arm_h = now.hour
            await obj._async_save_budget()
    if legacy:
        assert await pjm.async_migrate_entry(hass, entry)
    assert entry.version == 2
    assert all(entry.data[k] == v for k, v in original.items())
    assert settings.effective(entry)["polling"] == "compatibility"
    for iteration in range(2):
        new = await platform(sensor, hass, entry)
        assert set(old) == set(new)
        for uid, obj in new.items():
            prev = old[uid]
            assert (obj.name, obj.unit_of_measurement) == (
                prev.name,
                prev.unit_of_measurement,
            )
            row = registry.async_get_or_create("sensor", "pjm", uid, config_entry=entry)
            assert (row.id, row.entity_id, row.disabled_by) == before[uid]
            if isinstance(obj, sensor.CoincidentPeakPredictionSensor):
                await obj._async_ensure_peaks_loaded()
                await obj._async_load_budget()
                assert (
                    obj._budget.seconds == 900 and obj._cover5cp_first_arm_h == now.hour
                )
                assert obj._top_five_peaks == peaks
                archived = (await obj._archive_store.async_load())[str(now.year)]
                assert len(archived["peaks"]) == 5 and archived["revision"] == 1
                assert (
                    obj.extra_state_attributes["top_five_peaks"]
                    == prev.extra_state_attributes["top_five_peaks"]
                )
                await obj._async_save_peaks()
                await obj._async_save_budget()
            assert (
                prev.extra_state_attributes.keys() <= obj.extra_state_attributes.keys()
            ), uid
        assert len(er.async_entries_for_config_entry(registry, entry.entry_id)) == len(
            old
        )
    options = PJMOptionsFlowHandler(entry)
    options.hass = hass
    options.handler = "pjm"
    options.flow_id = "upgrade"
    result = await options.async_step_protection(
        {"cover_mode": "reliable", "max_daily_curtailment_minutes": 72}
    )
    assert not result.get("errors"), result.get("errors")
    if result["type"] == "create_entry":
        hass.config_entries.async_update_entry(entry, options=result["data"])
    assert settings.effective(entry)["max_daily_curtailment_minutes"] == 72
    assert entry.data["max_daily_curtailment_minutes"] == 72, (
        "rollback would use old daily cap"
    )
    assert (
        entry.data["accuracy_threshold"] == 95
        and entry.data["peak_threshold_zone"] == 0
    )
    rollback = await platform(old_sensor, hass, entry)
    assert rollback.keys() == old.keys()
    for obj in rollback.values():
        if isinstance(obj, old_sensor.CoincidentPeakPredictionSensor):
            await obj._async_ensure_peaks_loaded()
            await obj._async_load_budget()
            assert obj._top_five_peaks == peaks and obj._budget.seconds == 900
            assert obj._daily_limit_seconds == 72 * 60
    await hass.async_block_till_done()
    print(
        "PASS",
        zone,
        len(old),
        "entities, schema",
        1 if legacy else 2,
        "upgrade, reload, settings and rollback",
    )


async def main():
    with TemporaryDirectory() as code:
        flow, source = baseline(code)
        for zone, key, legacy in [
            ("COMED", "synthetic", False),
            ("AEP", "", False),
            ("AEP", "synthetic", True),
        ]:
            dt_util.set_default_time_zone(
                ZoneInfo("America/Chicago" if zone == "COMED" else "America/New_York")
            )
            with (
                TemporaryDirectory() as folder,
                patch.object(
                    dt_util,
                    "now",
                    return_value=datetime(
                        2026, 12, 16, 16, 30, tzinfo=dt_util.DEFAULT_TIME_ZONE
                    ),
                ),
            ):
                await run(folder, flow, source, zone, key, legacy)


if __name__ == "__main__":
    asyncio.run(main())
