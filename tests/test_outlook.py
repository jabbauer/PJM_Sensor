"""Paired local days through the actual API parser, sensor and storage adapter."""

import json
import unittest
from datetime import datetime, timedelta
from zoneinfo import ZoneInfo

from support import Clock, Store, finish, load_sensor


class Outlook(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.ns, _ = load_sensor()

    def setUp(self):
        self.addCleanup(setattr, Clock, "DEFAULT_TIME_ZONE", Clock.DEFAULT_TIME_ZONE)
        self.addCleanup(setattr, Clock, "value", Clock.value)

    def prepare(self, zone, date):
        zone = Clock.DEFAULT_TIME_ZONE = ZoneInfo(zone)
        Clock.value = datetime.fromisoformat(date).replace(hour=9, tzinfo=zone)
        self.api = self.ns.PJMData(None, "test")
        self.api._fetch_da_hrl_lmp_items = self.fetch
        self.calls = []
        self.sensor = self.new()
        self.today, self.tomorrow = [
            [
                {
                    "datetime_beginning_utc": t.isoformat(),
                    "pnode_id": 33092371,
                    "total_lmp_da": i - 5 + 100 * n,
                    "zone": "COMED",
                }
                for i, t in enumerate(
                    self.ns.polling.starts(Clock.now().date() + timedelta(days=n), zone)
                )
            ]
            for n in range(2)
        ]
        self.rows = self.today

    def new(self):
        sensor = self.ns.PJMSensor(self.api, "da_hrl_lmp", "COMED", None)
        sensor._price_store = Store(None, 1, "local")
        return sensor

    async def fetch(self, **kwargs):
        self.calls.append(kwargs)
        return self.rows

    def update(self):
        finish(self.sensor.update_da_hrl_lmp())
        return self.sensor.extra_state_attributes

    def test_both_clocks_and_dst_publication(self):
        for date, size in [("2026-03-07", 23), ("2026-07-01", 24), ("2026-10-31", 25)]:
            for zone, missing in [("America/Chicago", 1), ("America/New_York", 0)]:
                with self.subTest(date=date, zone=zone):
                    self.prepare(zone, date)
                    a = self.update()
                    self.assertEqual(a["tomorrow_hourly_prices"], [])
                    self.assertIsNone(a["tomorrow_as_of"])
                    Clock.value += timedelta(minutes=5)
                    self.update()
                    self.assertEqual(len(self.calls), 1)
                    Clock.value = Clock.value.replace(hour=12 - missing, minute=0)
                    self.rows = self.today + self.tomorrow[:4]
                    partial = self.update()
                    self.assertEqual(len(partial["tomorrow_hourly_prices"]), 4)
                    self.assertFalse(partial["tomorrow_complete"])
                    self.rows = self.today + self.tomorrow[: size - missing]
                    Clock.value += timedelta(minutes=5)
                    full = self.update()
                    self.assertEqual(
                        len(full["tomorrow_hourly_prices"]), size - missing
                    )
                    self.assertEqual(full["tomorrow_complete"], not missing)
                    self.assertEqual(full["hourly_prices"], a["hourly_prices"])
                    self.assertEqual(full["0"], -5)
                    self.assertLess(len(json.dumps(full).encode()), 16384)
                    Clock.value += timedelta(minutes=5)
                    self.update()
                    self.assertEqual(len(self.calls), 3)
                    self.assertEqual(self.sensor.native_value, Clock.value.hour - 5)

    def test_restart_rollover_and_outage(self):
        self.prepare("America/Chicago", "2026-10-31")
        self.rows = self.today + self.tomorrow[:-1]
        a = self.update()
        saved = json.loads(json.dumps(self.sensor._price_store.data))
        self.sensor = self.new()
        Clock.value = (Clock.value + timedelta(days=1)).replace(hour=0)
        self.sensor._restore_prices(saved)
        self.rows = None
        b = self.update()
        self.assertEqual(b["hourly_prices"], a["tomorrow_hourly_prices"])
        self.assertEqual(b["as_of"], a["tomorrow_as_of"])
        self.assertIsNone(b["1"])
        self.assertEqual(b["tomorrow_hourly_prices"], [])
        self.assertEqual(self.sensor.native_value, 95)
        self.assertTrue(self.sensor._da_failed)
        for fold in [0, 1]:
            Clock.value = Clock.value.replace(hour=1, fold=fold)
            self.update()
            self.assertEqual(self.sensor.native_value, 96 + fold)

    def test_truncation_bad_future_correction_and_wrong_cache(self):
        self.prepare("America/New_York", "2026-07-01")
        self.rows = self.today + self.tomorrow
        a = self.update()
        self.sensor._force_price = True
        Clock.value += timedelta(minutes=5)
        self.rows = self.today[:-1] + self.tomorrow[:-1]
        self.assertEqual(self.update()["as_of"], a["as_of"])
        self.rows = (
            self.today + self.tomorrow + [dict(self.tomorrow[0], total_lmp_da=150)]
        )
        b = self.update()
        self.assertEqual(b["tomorrow_as_of"], a["tomorrow_as_of"])
        self.assertNotEqual(a["as_of"], b["as_of"])
        self.sensor._force_price = True
        self.rows = self.today + self.tomorrow
        self.tomorrow[0]["total_lmp_da"] = -1.5
        self.assertEqual(self.update()["tomorrow_hourly_prices"][0]["price"], -1.5)
        cache = self.sensor._price_store.data
        self.sensor = self.new()
        self.sensor._restore_prices(dict(cache, timezone="UTC"))
        self.assertFalse(self.sensor._outlook)
        for item in cache["days"].values():
            item["pnode_id"] = 7
        self.sensor._restore_prices(cache)
        self.assertFalse(self.sensor._outlook)
