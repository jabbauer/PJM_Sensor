"""Run with real HA installed; deliberately separate from offline adapters."""
import asyncio
from datetime import datetime, timezone
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch
from zoneinfo import ZoneInfo
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))

from homeassistant.core import HomeAssistant
from homeassistant.util import dt as dt_util
from custom_components.pjm.sensor import CoincidentPeakPredictionSensor
from custom_components.pjm.config_flow import PJMConfigFlow, PJMOptionsFlowHandler


async def check_archive():
    """Migrate a synthetic legacy record and verify both stores on disk."""
    with TemporaryDirectory() as directory:
        hass = HomeAssistant(directory)
        dt_util.set_default_time_zone(ZoneInfo("America/Chicago"))
        before = datetime(2027, 1, 1, 5, 59, tzinfo=timezone.utc)
        after = before.replace(hour=6, minute=0)
        rows = [["2026-07-06T16:00:00.123456-05:00", 20123.5]]
        with patch.object(dt_util, "now", return_value=before):
            sensor = CoincidentPeakPredictionSensor(
                None, "COMED", 18000, 0.8, "coincident_peak_prediction_zone",
                hass, entry_id="archive_smoke",
            )
            await sensor._store.async_save({"top_five_peaks": rows})
            await sensor._async_ensure_peaks_loaded()
            assert not await sensor._async_reset_peaks_for_year(before)
            assert (await sensor._archive_store.async_load())["2026"]["peaks"] == rows
        with patch.object(dt_util, "now", return_value=after):
            assert await sensor._async_reset_peaks_for_year(after)
            assert (await sensor._store.async_load())["top_five_peaks"] == []
            archive = json.loads(Path(sensor._archive_store.path).read_bytes())
            assert archive["data"]["2026"]["peaks"] == rows
            assert archive["data"]["2026"]["provisional"] is False
        await hass.async_block_till_done()
    print("PASS: annual rollover with real HA storage")


async def check_dispatch():
    """Wire real HA sessions and platform callbacks without provider I/O."""
    from custom_components import pjm
    from custom_components.pjm import sensor
    from custom_components.pjm.dispatch import DATA_KEY
    from homeassistant.const import EVENT_HOMEASSISTANT_STOP, EVENT_HOMEASSISTANT_CLOSE
    from unittest.mock import AsyncMock

    with TemporaryDirectory() as directory:
        hass = HomeAssistant(directory)
        with (
            patch("homeassistant.components.websocket_api.async_register_command"),
            patch("homeassistant.helpers.aiohttp_client._async_make_resolver", return_value=AsyncMock()),
        ):
            await pjm.async_setup(hass, {})
        dispatcher = hass.data[DATA_KEY]
        dispatcher.cooldown = dispatcher.clock() + 90
        callbacks = []
        entities = []
        entry = SimpleNamespace(
            data={"zone": "COMED", "sensors": [sensor.CONF_INSTANTANEOUS_TOTAL_LOAD]},
            runtime_data=asyncio.Event(),
            async_on_unload=callbacks.append,
        )
        with patch.object(sensor, "_cleanup_experimental_registry"):
            for _ in range(2):
                await sensor.async_setup_entry(
                    hass, entry, lambda group, initial: entities.extend(group)
                )
                client = entities[-1]._pjm_data
                assert client.dispatcher is dispatcher
                task = asyncio.create_task(client.async_update_instantaneous("PJM RTO"))
                await asyncio.sleep(0)
                assert dispatcher.pending
                callbacks.pop()()
                await asyncio.gather(task, return_exceptions=True)
                assert task.cancelled() and client.closed and not dispatcher.pending
                assert not dispatcher.starts and dispatcher.cooldown > dispatcher.clock()
        hass.bus.async_fire(EVENT_HOMEASSISTANT_STOP)
        await hass.async_block_till_done()
        hass.bus.async_fire(EVENT_HOMEASSISTANT_CLOSE)
        await hass.async_block_till_done()
        assert dispatcher.closed and dispatcher.session.closed
    print("PASS: real HA dispatcher setup, two entry generations and shutdown")


async def main():
    flow=PJMConfigFlow()
    schema=flow._build_schema()
    values=schema({'zone':'COMED'})
    assert values['cover_mode']=='secure'
    assert values['max_daily_curtailment_minutes']==120
    options=PJMOptionsFlowHandler(SimpleNamespace(data={}))
    selected=options._build_schema(dict(zone='COMED',instantaneous_total_load=True,
        cover_mode='intermediate',max_daily_curtailment_minutes=120))
    values=selected({'zone':'COMED'})
    assert values['instantaneous_total_load'] is True
    assert values['cover_mode']=='intermediate'
    print('PASS: real HA imports and both form schemas')
    await check_archive()
    await check_dispatch()


asyncio.run(main())
