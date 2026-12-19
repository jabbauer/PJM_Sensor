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


asyncio.run(main())
