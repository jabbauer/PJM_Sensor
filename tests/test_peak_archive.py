"""Exercise the actual prediction sensor with synthetic storage and local dates."""

import asyncio
import unittest
from datetime import UTC, datetime
from unittest.mock import AsyncMock

from support import Clock, Hass, load_sensor


def stamp(year, month=7, day=1):
    return datetime(year, month, day, 16, tzinfo=Clock.DEFAULT_TIME_ZONE)


class ArchiveTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.ns, _ = load_sensor()
        Clock.value = stamp(2026)

    def sensor(self, zone="COMED", entry="entry"):
        return self.ns.CoincidentPeakPredictionSensor(
            None,
            zone,
            18000,
            0.8,
            "coincident_peak_prediction_zone",
            Hass(),
            entry_id=entry,
        )

    async def restore(self, old):
        new = self.sensor()
        for attr in ("_archive_store", "_store", "_pending_store"):
            getattr(new, attr).data = getattr(old, attr).data
        await new._async_ensure_peaks_loaded()
        await new._async_reset_peaks_for_year(Clock.now())
        return new

    async def record(self, s, ts, mw):
        s._max_daily_load_time, s._max_daily_load = ts, mw
        await s._record_daily_peak()

    async def test_upgrade_three_rollovers_and_missed_year(self):
        s = self.sensor()
        rows = [[stamp(2026, 7, i).isoformat(), 21000 - i] for i in range(1, 6)]
        s._store.data = {"top_five_peaks": rows}
        await s._async_ensure_peaks_loaded()
        self.assertEqual(s._archive_store.data["2026"]["peaks"], rows)
        self.assertTrue(s._archive_store.data["2026"]["provisional"])
        for year in (2027, 2028, 2030):
            Clock.value = stamp(year, 1)
            self.assertTrue(await s._async_reset_peaks_for_year(Clock.now()))
            self.assertEqual(s._get_fifth_highest_peak(), 18000)
            self.assertEqual(s.extra_state_attributes["top_five_peaks"], [])
            await self.record(s, Clock.now(), 12000)
            s = await self.restore(s)
            self.assertEqual(s._top_five_peaks, [(Clock.now(), 12000)])
        self.assertEqual(set(s._archive_store.data), {"2026", "2027", "2028", "2030"})
        self.assertFalse(s._archive_store.data["2026"]["provisional"])
        self.assertEqual(s._archive_store.data["2026"]["peaks"], rows)

    async def test_late_correction_and_replay(self):
        Clock.value = stamp(2027)
        s = self.sensor()
        await s._async_ensure_peaks_loaded()
        await self.record(s, Clock.now(), 12345)
        late = datetime(2027, 1, 1, 5, 59, tzinfo=UTC)
        for mw in (20000, 21000, 21000, 20500):
            await self.record(s, late, mw)
        previous = s._archive_store.data["2026"]
        self.assertEqual(previous["local_dates"], ["2026-12-31"])
        self.assertEqual(previous["peaks"], [[late.isoformat(), 21000]])
        self.assertEqual(previous["revision"], 2)
        self.assertEqual(s._top_five_peaks, [(Clock.now(), 12345)])

    async def test_archive_failure_journals_new_year_without_old_threshold(self):
        s = self.sensor()
        rows = [[stamp(2026, 7, i).isoformat(), 21000 - i] for i in range(1, 6)]
        s._store.data = {"top_five_peaks": rows}
        await s._async_ensure_peaks_loaded()
        Clock.value = stamp(2027, 1)
        s._archive_store.async_save = AsyncMock(return_value=None)  # silent failure
        with self.assertLogs("release_tests", level="ERROR"):
            await s._maintain_peaks(Clock.now())
            await self.record(s, Clock.now(), 12345)
        self.assertEqual(s._store.data["top_five_peaks"], rows)
        self.assertEqual(s._get_fifth_highest_peak(), 18000)
        self.assertEqual(s._active_peaks(), [(Clock.now(), 12345)])
        s = await self.restore(s)
        self.assertEqual(s._archive_store.data["2026"]["peaks"], rows)
        self.assertEqual(s._top_five_peaks, [(Clock.now(), 12345)])
        self.assertEqual(s._pending_store.data, [])

    async def test_restart_between_archive_and_live_commit(self):
        s = self.sensor()
        await s._async_ensure_peaks_loaded()
        s._store.async_save = AsyncMock(side_effect=OSError("write failure"))
        with self.assertLogs("release_tests", level="ERROR"):
            await self.record(s, Clock.now(), 21234)
        archive = s._archive_store.data
        s = await self.restore(s)
        self.assertEqual(s._archive_store.data, archive)
        self.assertEqual(s._top_five_peaks, [(Clock.now(), 21234)])
        self.assertEqual(s._pending_store.data, [])

    async def test_midnight_race_and_reload(self):
        s = self.sensor()
        await s._async_ensure_peaks_loaded()
        entered, resume = asyncio.Event(), asyncio.Event()
        save = s._archive_store.async_save

        async def delayed(payload):
            entered.set()
            await resume.wait()
            await save(payload)

        s._archive_store.async_save = delayed
        record = asyncio.create_task(self.record(s, stamp(2026, 12, 31), 21111))
        await asyncio.wait_for(entered.wait(), 2)
        Clock.value = stamp(2027, 1)
        resets = [
            asyncio.create_task(s._async_reset_peaks_for_year(Clock.now()))
            for _ in range(2)
        ]
        await asyncio.sleep(0)
        resume.set()
        await record
        self.assertEqual(await asyncio.gather(*resets), [True, False])
        await s.async_will_remove_from_hass()
        await self.record(s, Clock.now(), 90000)
        s = await self.restore(s)
        self.assertEqual(s._top_five_peaks, [])
        self.assertEqual(s._archive_store.data["2026"]["peaks"][0][1], 21111)

    async def test_partition_and_rank(self):
        s = self.sensor()
        keys = {
            obj._archive_store.key
            for obj in (s, self.sensor("PJM RTO"), self.sensor(entry="other"))
        }
        self.assertEqual(len(keys), 3)
        await s._async_ensure_peaks_loaded()
        for day in range(1, 8):
            await self.record(s, stamp(2026, 7, day), 20000 + day)
        await self.record(s, stamp(2026, 7, 3), 20100)
        self.assertEqual(
            [mw for _, mw in s._top_five_peaks], [20100, 20007, 20006, 20005, 20004]
        )
        self.assertEqual(len(s._archive_store.data["2026"]["peaks"]), 5)
