"""Exercise registration with real HA stores and a fully blocked provider."""

import asyncio
import json
import sys
from datetime import datetime
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch
from urllib.parse import urlsplit
from zoneinfo import ZoneInfo

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from homeassistant.core import HomeAssistant
from homeassistant.util import dt as dt_util

from custom_components import pjm
from custom_components.pjm import sensor
from custom_components.pjm.dispatch import DATA_KEY, Dispatcher


class Blocked:
    def __init__(self):
        self.now = 0
        self.trace = []
        self.open = asyncio.Event()
        self.full = asyncio.Event()

    async def sleep(self, delay):
        assert delay > 0
        await self.open.wait()

    def get(self, url, **kwargs):
        self.trace.append((self.now, urlsplit(url).path.rsplit("/", 1)[1]))
        if len(self.trace) == 6:
            self.full.set()
        return self

    async def __aenter__(self):
        await asyncio.Event().wait()

    async def __aexit__(self, *args):
        pass


async def run(directory, baseline=None, *, warm=False):
    def read(name):
        return json.loads((baseline / (name + ".json")).read_text(encoding="utf-8-sig"))

    hass = HomeAssistant(directory)
    provider = Blocked()
    dispatcher = hass.data[DATA_KEY] = Dispatcher(
        provider, clock=lambda: provider.now, sleep=provider.sleep
    )
    if warm:
        provider.now = 180
    callbacks, entities, tasks = [], [], []

    def start(hass, coro, name, **kwargs):
        task = hass.async_create_background_task(coro, name, **kwargs)
        tasks.append(task)
        return task

    def add(group, initial):
        assert initial is False
        entities.extend(group)

    types = [
        "total_short_forecast",
        "total_load_forecast",
        "zone_short_forecast",
        "zone_load_forecast",
        "zonal_lmp",
        "da_hrl_lmp",
        "coincident_peak_prediction_zone",
        "coincident_peak_prediction_system",
    ]
    if baseline:
        assert set(types) == set(read("entry")[0]["data"]["sensors"])
    entry = SimpleNamespace(
        entry_id="startup",
        data={"zone": "COMED", "sensors": types, "api_key": "synthetic"},
        async_on_unload=callbacks.append,
        add_update_listener=lambda listener: lambda: None,
        async_create_background_task=start,
    )

    async def forward(entry, platforms):
        with patch.object(sensor, "_cleanup_experimental_registry"):
            await sensor.async_setup_entry(hass, entry, add)
        assert len(entities) == 8
        if baseline:
            assert {e.unique_id for e in entities} == {
                r["unique_id"] for r in read("registry")
            }
        for index, e in enumerate(entities):
            e.hass = hass
            e.entity_id = f"sensor.test_{index}"
            if isinstance(e, sensor.CoincidentPeakPredictionSensor):
                kind = "system" if e._zone == "PJM RTO" else "zone"
                if baseline:
                    saved = read(kind + "-store")["data"]
                    budget = read(kind + "-budget")["data"]
                    await e._budget_store.async_save(budget)
                else:
                    saved = {
                        "last_reset_date": "2026-07-01",
                        "top_five_peaks": [
                            [f"2026-07-0{i}T16:00:00-05:00", 20000 + i]
                            for i in range(1, 6)
                        ],
                    }
                await e._store.async_save(saved)
            await e.async_added_to_hass()
            assert e.native_value is None
            attrs = e.extra_state_attributes
            if isinstance(e, sensor.CoincidentPeakPredictionSensor):
                assert len(attrs["top_five_peaks"]) == 5
                archive = await e._archive_store.async_load()
                assert sorted(map(tuple, archive["2026"]["peaks"])) == sorted(
                    map(tuple, saved["top_five_peaks"])
                )
                if baseline:
                    board = next(
                        r
                        for r in read("live-boards")
                        if r["entity_id"].endswith(
                            "pjm_rto" if kind == "system" else "comed"
                        )
                    )
                    for field in (
                        "top_five_peaks",
                        "curtailment_minutes_used",
                        "actual_activation_time",
                        "peak_hour_active",
                    ):
                        assert attrs[field] == board["attributes"][field], field
        # Even with an open process gate, no forecast may outrun local restore.
        await asyncio.gather(*(e.async_update() for e in entities))
        assert not provider.trace and not dispatcher.pending
        assert len(tasks) == 1

    setup = SimpleNamespace(
        data={}, config_entries=SimpleNamespace(async_forward_entry_setups=forward)
    )
    assert await pjm.async_setup_entry(setup, entry)
    assert entry.runtime_data.is_set()
    if not warm:
        await asyncio.wait_for(hass.async_block_till_done(), 2)
        assert len(tasks) == 1 and not provider.trace
        provider.now = 60.999
        await asyncio.gather(*(e.async_update() for e in entities))
        assert not provider.trace and not dispatcher.pending
        provider.now = 61
        provider.open.set()
    await asyncio.wait_for(provider.full.wait(), 2)
    assert not tasks[0].done()
    assert [x[1] for x in provider.trace] == [
        "inst_load",
        "rt_unverified_fivemin_lmps",
        "very_short_load_frcst",
        "very_short_load_frcst",
        "da_hrl_lmps",
        "load_frcstd_7_day",
    ], provider.trace
    assert dispatcher.shared >= 1
    for unload in reversed(callbacks):
        unload()
    await asyncio.gather(*tasks, return_exceptions=True)
    assert (
        tasks[0].cancelled() and not dispatcher.pending and len(dispatcher.starts) == 6
    )
    for e in entities:
        await e.async_will_remove_from_hass()
    await hass.async_block_till_done()
    print(
        "PASS: eight entities, two restored boards, blocked provider, unload",
        "open gate" if warm else "cold start",
        "(preserved snapshot)" if baseline else "(synthetic)",
    )


async def main():
    dt_util.set_default_time_zone(ZoneInfo("America/Chicago"))
    day = datetime(2026, 12, 19, 12, tzinfo=dt_util.DEFAULT_TIME_ZONE)
    with (
        TemporaryDirectory() as directory,
        patch.object(sensor, "async_track_point_in_utc_time"),
        patch.object(dt_util, "now", return_value=day),
        patch.object(dt_util, "utcnow", return_value=dt_util.as_utc(day)),
    ):
        baseline = Path(sys.argv[1]) if len(sys.argv) > 1 else None
        await run(directory, baseline)
        await run(directory, baseline, warm=True)


asyncio.run(main())
