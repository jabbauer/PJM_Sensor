"""Exercise the actual day-ahead sensor, including DST and stale evidence."""

import unittest
from datetime import UTC, datetime, timedelta
from types import SimpleNamespace as NS
from zoneinfo import ZoneInfo

from support import Clock, finish, load_sensor, module

policy = module("polling")
CT = ZoneInfo("America/Chicago")


class Feed:
    def __init__(self):
        self.registered = NS(prices={}, is_set=lambda: True, generation="one")
        self.entry_id = "entry"
        self.closed = False
        self.optimized = True
        self.calls = []
        self.complete = False
        self.fail = False
        self.adjust = 0
        self.healthy = True
        self.hole = None

    async def async_update_da_hrl_lmp(self, zone):
        stamp = Clock.utcnow()
        self.calls.append(stamp)
        if self.fail:
            return None
        day = Clock.now().date()
        starts = policy.starts(day, Clock.DEFAULT_TIME_ZONE)
        rows = [
            {
                "start_utc": t.isoformat(),
                "start_local": t.astimezone(Clock.DEFAULT_TIME_ZONE).isoformat(),
                "price": i - 10 + self.adjust,
            }
            for i, t in enumerate(starts)
            if (self.complete or t != starts[-1]) and i != self.hole
        ]
        return {
            "lmp_day": day,
            "intervals": rows,
            "future": [
                {"start_utc": t.isoformat(), "price": 20}
                for t in policy.starts(day + timedelta(days=1), Clock.DEFAULT_TIME_ZONE)
                if self.complete and Clock.now().hour >= 12
                and t.astimezone(policy.EASTERN).date() == day + timedelta(days=1)
            ],
            "as_of": stamp.isoformat(),
            "pnode_id": 33092371,
            "healthy": self.healthy,
        }


class Schedule(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.ns, _ = load_sensor()

    def setUp(self):
        Clock.value = datetime(2026, 7, 2, 0, tzinfo=CT)
        self.consumers = []
        self.reset()

    def reset(self):
        self.feed = Feed()
        self.sensor = self.ns.PJMSensor(self.feed, "da_hrl_lmp", "COMED", None)
        self.sensor.entity_id = "sensor.price"
        self.sensor.hass = NS(config_entries=NS(async_entries=lambda _: self.consumers))

    def update(self):
        finish(self.sensor.update_da_hrl_lmp())
        return self.feed.registered.prices[self.sensor.entity_id]

    def test_utility_selection_does_not_set_household_clock(self):
        self.addCleanup(setattr, Clock, "DEFAULT_TIME_ZONE", Clock.DEFAULT_TIME_ZONE)
        self.addCleanup(setattr, Clock, "value", Clock.value)
        for name, eligible in [
            ("America/New_York", False),
            ("America/Detroit", False),
            ("America/Indiana/Indianapolis", False),
            ("America/Indiana/Knox", True),
            ("US/Central", True),
            ("America/Denver", False),
        ]:
            zone = Clock.DEFAULT_TIME_ZONE = ZoneInfo(name)
            for date, count in [
                ("2026-07-02", 24),
                ("2026-03-08", 23),
                ("2026-11-01", 25),
            ]:
                for utility in ("AEP", "COMED"):
                    with self.subTest(zone=name, day=date, utility=utility):
                        self.reset()
                        self.sensor._identifier = utility
                        Clock.value = datetime.fromisoformat(date).replace(
                            tzinfo=zone, hour=8
                        )
                        meta = self.update()
                        self.assertEqual(meta["zone"], utility)
                        self.assertEqual(
                            meta["policy"], "optimized" if eligible else "compatibility"
                        )
                        self.assertEqual(len(self.sensor._da_hrl_intervals), count - 1)
                        Clock.value += timedelta(minutes=5)
                        self.update()
                        self.assertEqual(len(self.feed.calls), 1 if eligible else 2)
                        Clock.value = Clock.value.replace(hour=10, minute=55)
                        due = datetime.fromisoformat(self.update()["due"])
                        if eligible:
                            self.assertEqual(due.astimezone(policy.EASTERN).hour, 12)
                        self.feed.complete = True
                        Clock.value += timedelta(minutes=5)
                        self.assertIsNone(self.update()["due"])
                        self.assertEqual(len(self.sensor._da_hrl_intervals), count)
                        Clock.value = Clock.value.replace(hour=23)
                        self.update()
                        self.assertEqual(self.sensor.native_value, count - 11)

    def test_every_phase_and_dst(self):
        for date, count in [("2026-07-02", 24), ("2026-03-08", 23), ("2026-11-01", 25)]:
            day = datetime.fromisoformat(date).replace(tzinfo=CT)
            for phase in range(5):
                self.reset()
                start = day.astimezone(UTC)
                for minute in range(phase, (count - 12) * 60, 5):
                    Clock.value = (start + timedelta(minutes=minute)).astimezone(CT)
                    meta = self.update()
                    self.assertEqual(self.sensor.native_value, minute // 60 - 10)
                    self.assertEqual(meta["as_of"], self.feed.calls[-1].isoformat())
                self.assertEqual(len(self.feed.calls), 2 * (count - 13) + 12)
                self.assertEqual(self.feed.calls[-12].astimezone(CT).hour, 11)
                self.feed.complete = True
                Clock.value = day.replace(hour=12)
                self.update()
                self.assertEqual(len(self.sensor._da_hrl_intervals), count)
                Clock.value = day.replace(hour=23)
                self.update()
                self.assertEqual(self.sensor.native_value, count - 11)
                self.assertEqual(len(self.feed.calls), 2 * (count - 13) + 13)

    def test_baseline_old_consumer_and_recognition(self):
        self.consumers.append(
            NS(runtime_data=NS(configured_settings={"raw_da": "sensor.price"}))
        )
        for i in range(132):
            Clock.value = Clock.value.replace(hour=i // 12, minute=i % 12 * 5)
            self.assertEqual(self.update()["policy"], "compatibility")
        self.assertEqual(len(self.feed.calls), 132)
        manager = self.consumers[0].runtime_data
        manager.pjm_poll_contract = 1
        manager.closed = False
        self.assertEqual(self.update()["policy"], "optimized")
        manager.closed = True
        self.assertEqual(self.update()["policy"], "compatibility")

    def test_early_release_force_correction_failure_rollover(self):
        initial = self.update()
        self.feed.complete = True
        Clock.value += timedelta(minutes=5)
        self.assertEqual(self.update(), initial)
        self.sensor._force_price = True
        self.assertIsNone(self.update()["due"])
        self.feed.adjust = 5
        Clock.value += timedelta(minutes=5)
        self.update()
        self.assertEqual(self.sensor.native_value, -10)
        self.sensor._force_price = True
        success = self.update()
        self.assertEqual(self.sensor.native_value, -5)
        self.feed.fail = True
        self.sensor._force_price = True
        Clock.value += timedelta(minutes=5)
        failed = self.update()
        self.assertTrue(failed["failed"])
        self.assertEqual(failed["as_of"], success["as_of"])
        Clock.value += timedelta(days=1)
        self.update()
        self.assertTrue(self.sensor._da_hrl_stale)
        self.feed.fail = False
        self.assertFalse(self.update()["failed"])
        self.assertFalse(self.sensor._da_hrl_stale)

    def test_malformed_partial_recovery_and_unsupported_timezone(self):
        self.feed.hole = 0
        self.update()
        self.assertIsNone(self.sensor.native_value)
        self.feed.hole = None
        Clock.value += timedelta(minutes=5)
        self.assertEqual(self.update()["policy"], "optimized")
        self.feed.healthy = False
        Clock.value += timedelta(minutes=30)
        self.assertTrue(self.update()["failed"])
        Clock.value += timedelta(minutes=5)
        self.feed.healthy = True
        self.assertFalse(self.update()["failed"])
        self.assertEqual(len(self.feed.calls), 4)
        eastern = ZoneInfo("America/New_York")
        day = Clock.now().date()
        rows = [
            {"price": 0, "start_utc": t.isoformat()}
            for t in policy.starts(day, eastern)
        ]
        self.assertEqual(policy.classify(rows[:-1], day, eastern), "partial")
        self.assertEqual(
            policy.classify(rows[:-1] + [rows[0]], day, eastern), "partial"
        )
        self.assertEqual(
            policy.classify(rows + [{**rows[-1], "price": 3}], day, eastern), "invalid"
        )

    def test_duplicate_conflict_not_healthy(self):
        row = {"datetime_beginning_utc": "2026-07-01T06:00:00", "total_lmp_da": -1}
        result = module("prices").parse_prices([row, {**row, "total_lmp_da": 1}])
        self.assertFalse(result["healthy"])
