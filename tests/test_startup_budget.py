"""Bound restored declarations by elapsed usage and the original hour."""

import unittest
from datetime import timedelta

from support import Clock, Hass, finish, load_sensor
from test_peak_archive import stamp


class StartupBudgetTests(unittest.TestCase):
    def setUp(self):
        self.ns, self.timers = load_sensor()
        Clock.value = stamp(2026).replace(hour=15, minute=30)

    def sensor(self, saved=None):
        entity = self.ns.CoincidentPeakPredictionSensor(
            None,
            "COMED",
            10000,
            0.8,
            "coincident_peak_prediction_zone",
            Hass(),
            cover_mode="intermediate",
        )
        entity._budget_store.data = saved
        finish(entity.async_added_to_hass())
        return entity

    def active(self, minutes=0):
        entity = self.sensor()
        entity._budget.seconds = minutes * 60
        entity._budget.advance(Clock.now(), True, 7200)
        entity._peak_hour_active = True
        entity._high_risk_day = True
        finish(entity._async_save_budget())
        return entity

    def test_reload_and_repeat_preserve_first_activation(self):
        start = Clock.now()
        entity = self.active()
        for _ in range(2):
            Clock.value += timedelta(minutes=4)
            finish(entity.async_will_remove_from_hass())
            entity = self.sensor(entity._budget_store.data)
            entity._check_peak_hour_active(Clock.now())
            self.assertTrue(entity.available)
            self.assertIsNone(entity.native_value)
            self.assertTrue(entity.extra_state_attributes["peak_hour_active"])
            self.assertTrue(entity.extra_state_attributes["high_risk_day"])
            self.assertEqual(entity._budget.last_activation, start.isoformat())
            self.assertEqual(
                entity._budget.seconds, (Clock.now() - start).total_seconds()
            )
            self.assertEqual(
                entity._budget.resume_until, Clock.as_utc(start + timedelta(minutes=30))
            )
        Clock.value = start + timedelta(minutes=30, seconds=3)
        finish(entity._async_dispatch_boundary(Clock.now()))
        self.assertFalse(entity._peak_hour_active)
        self.assertEqual(entity._budget.seconds, 1800)

    def test_crash_and_budget_expiration(self):
        entity = self.active(117)
        Clock.value += timedelta(minutes=1)
        restored = self.sensor(entity._budget_store.data)
        self.assertTrue(restored._peak_hour_active)
        self.assertEqual(restored._budget.seconds, 118 * 60)
        self.assertEqual(
            restored._budget.deadline(Clock.now(), 7200),
            Clock.utcnow() + timedelta(minutes=2),
        )
        Clock.value += timedelta(minutes=2, seconds=1)
        finish(restored._async_budget_expired(Clock.now()))
        self.assertFalse(restored._peak_hour_active)
        self.assertEqual(restored._budget.seconds, 7200)
        self.assertFalse(self.sensor(entity._budget_store.data)._peak_hour_active)

    def test_raised_limit_does_not_extend_previous_deadline(self):
        original = self.active(117)
        saved = original._budget_store.data
        Clock.value += timedelta(minutes=1)
        budget = self.ns.CurtailmentBudget()
        budget.restore(saved, Clock.now(), 10800, resume=True)
        self.assertTrue(budget.active)
        self.assertEqual(
            budget.deadline(Clock.now(), 10800), Clock.utcnow() + timedelta(minutes=2)
        )

    def test_reduced_limit_charges_elapsed_time_before_reload(self):
        original = self.active(10)
        Clock.value += timedelta(minutes=4)
        budget = self.ns.CurtailmentBudget()
        budget.restore(original._budget_store.data, Clock.now(), 600, resume=True)
        self.assertEqual(budget.seconds, 840)
        self.assertFalse(budget.active)
        self.assertIsNone(budget.resume_until)

    def test_contiguous_fresh_extension_preserves_activation(self):
        original = self.active()
        Clock.value += timedelta(minutes=1)
        restored = self.sensor(original._budget_store.data)
        Clock.value += timedelta(minutes=29)
        restored._last_load_update = Clock.now()
        restored._compute_peak_hour_active = lambda now: setattr(
            restored, "_peak_hour_active", True
        )
        restored._check_peak_hour_active(Clock.now())
        self.assertTrue(restored._peak_hour_active)
        self.assertEqual(
            restored._budget.last_activation, original._budget.last_activation
        )
        self.assertEqual(restored._budget.seconds, 1800)
        self.assertIsNone(restored._budget.resume_until)

    def test_midnight_during_quiet_period(self):
        Clock.value = Clock.value.replace(hour=23, minute=59, second=25)
        original = self.active()
        original._cover5cp_armed_any = True
        original._cover5cp_first_arm_h = 23
        finish(original._async_save_budget())
        Clock.value += timedelta(seconds=15)
        restored = self.sensor(original._budget_store.data)
        self.assertTrue(restored._peak_hour_active)
        Clock.value += timedelta(seconds=20)
        finish(restored._async_dispatch_boundary(Clock.now()))
        self.assertFalse(restored._peak_hour_active)
        self.assertFalse(restored._high_risk_day)
        self.assertIsNone(restored._budget.last_activation)
        self.assertEqual(restored._budget.seconds, 0)
        self.assertFalse(self.sensor(original._budget_store.data)._peak_hour_active)
        reloaded = self.sensor(restored._budget_store.data)
        self.assertFalse(reloaded._cover5cp_armed_any)
        self.assertIsNone(reloaded._cover5cp_first_arm_h)

    def test_reload_keeps_dated_high_and_drops_prior_day(self):
        sensor = self.sensor()
        sensor._max_daily_load = 45000
        sensor._max_daily_load_time = Clock.now()
        finish(sensor.async_will_remove_from_hass())
        restored = self.sensor(sensor._budget_store.data)
        self.assertEqual(restored._max_daily_load, 45000)
        self.assertEqual(restored._max_daily_load_time, Clock.now())
        Clock.value += timedelta(days=1)
        self.assertIsNone(self.sensor(sensor._budget_store.data)._max_daily_load)

    def test_inactive_risk_is_not_authorization(self):
        saved = self.active()._budget_store.data
        saved["active"] = False
        restored = self.sensor(saved)
        restored._compute_peak_hour_active = lambda now: self.fail("No fresh load")
        restored._check_peak_hour_active(Clock.now())
        self.assertTrue(restored._high_risk_day)
        self.assertFalse(restored._peak_hour_active)

    def test_repeated_hour_does_not_extend_protection(self):
        Clock.value = Clock.value.replace(month=11, day=1, hour=1, minute=55, fold=0)
        saved = self.active()._budget_store.data
        Clock.value = Clock.value.replace(minute=5, fold=1)
        restored = self.sensor(saved)
        self.assertFalse(restored._peak_hour_active)
        self.assertEqual(restored._budget.seconds, 300)
