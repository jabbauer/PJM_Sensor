"""Exercise real HA flow classes without a live instance."""

import asyncio
import sys
import unittest
from datetime import UTC, datetime, timedelta
from pathlib import Path
from types import SimpleNamespace as NS
from unittest.mock import AsyncMock, Mock, patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from custom_components import pjm
from custom_components.pjm.config_flow import PJMOptionsFlowHandler
from custom_components.pjm.editor import GROUPS, schema
from custom_components.pjm.settings import Runtime, effective, validate


class Settings(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.entry = NS(
            entry_id="test",
            data={
                "zone": "COMED",
                "sensors": [
                    "total_short_forecast",
                    "zone_load_forecast",
                    "da_hrl_lmp",
                    "zonal_lmp",
                ],
                "api_key": "hidden-test",
                "cover_mode": "secure",
            },
            options={"cover_mode": "intermediate", "unrelated": 12},
            runtime_data=Runtime(),
        )
        self.entry.runtime_data.set()
        self.hass = NS(data={}, config_entries=Mock())
        self.start_flow()

    def start_flow(self):
        self.flow = PJMOptionsFlowHandler(self.entry)
        self.flow.hass = self.hass
        self.flow.flow_id = "test"
        self.flow.handler = "test"
        self.flow.context = {}

    async def test_legacy_pages_and_noop(self):
        self.assertIsNone(validate(effective(self.entry)))
        for page in ("sensors", "prediction", "protection", "connection"):
            fields = schema(page, effective(self.entry))
            values = fields({g: {} for g in GROUPS} if page == "sensors" else {})
            self.assertNotIn("hidden-test", str(values))
            if page == "connection":
                values["key_action"] = "replace"
            self.assertEqual(self.flow.edit(page, values)["reason"], "unchanged")
        self.hass.config_entries.async_update_entry.assert_not_called()

    async def test_published_settings_survive_unrelated_edit(self):
        self.entry.data.update(accuracy_threshold=95.0, peak_threshold_zone=0)
        self.start_flow()
        values = effective(self.entry)
        self.assertIsNone(validate(values))
        self.assertEqual(schema("prediction", values)({})["peak_threshold_zone"], 0)
        result = await self.flow.async_step_protection(
            {"cover_mode": "reliable", "max_daily_curtailment_minutes": 72}
        )
        self.assertEqual(result["reason"], "saved")
        saved = self.hass.config_entries.async_update_entry.call_args.kwargs
        self.assertEqual(saved["options"], {"unrelated": 12})
        self.assertEqual(
            saved["data"],
            {
                **self.entry.data,
                "cover_mode": "reliable",
                "max_daily_curtailment_minutes": 72,
            },
        )

    async def test_patch_and_stale(self):
        result = await self.flow.async_step_prediction(
            {"peak_threshold_system": 120000}
        )
        self.assertEqual(result["reason"], "saved")
        call = self.hass.config_entries.async_update_entry.call_args.kwargs
        self.assertEqual(
            call["data"], {**self.entry.data, "peak_threshold_system": 120000}
        )
        self.assertEqual(call["options"], self.entry.options)
        self.entry.options["unrelated"] = 45
        self.assertEqual(
            self.flow.edit("prediction", {"peak_threshold_zone": 19000})["reason"],
            "stale",
        )

    async def test_active_protection(self):
        self.entry.runtime_data.usage = lambda now: (
            "",
            datetime.now(UTC) + timedelta(minutes=5),
        )
        self.assertEqual(
            self.flow.edit("protection", {"cover_mode": "secure"})["reason"], "active"
        )
        self.hass.config_entries.async_update_entry.assert_not_called()

    async def test_coupled_connection(self):
        values = schema("connection", effective(self.entry))({})
        self.assertEqual(set(values), {"zone", "key_action"})
        values.update(key_action="remove", zone="AEP")
        form = await self.flow.async_step_connection(values)
        self.assertEqual(form["step_id"], "sensors")
        self.assertEqual(form["errors"]["base"], "max_sensors_exceeded_without_api_key")
        selected = form["data_schema"]({g: {} for g in GROUPS})
        self.assertEqual(set(selected), set(GROUPS))
        self.assertIn("base", (await self.flow.async_step_sensors(selected))["errors"])
        selected["prices"]["zonal_lmp"] = False
        with (
            patch("custom_components.pjm.editor.er.async_get"),
            patch(
                "custom_components.pjm.editor.er.async_entries_for_config_entry",
                return_value=[],
            ),
        ):
            self.assertEqual(
                (await self.flow.async_step_sensors(selected))["step_id"], "confirm"
            )
        self.hass.config_entries.async_update_entry.assert_not_called()
        self.assertEqual((await self.flow.async_step_confirm({}))["reason"], "saved")
        call = self.hass.config_entries.async_update_entry.call_args.kwargs
        self.assertEqual(call["data"]["api_key"], "")
        self.assertEqual(call["data"]["zone"], "AEP")
        self.assertEqual(len(call["data"]["sensors"]), 3)
        self.assertEqual(call["options"]["unrelated"], 12)

    async def test_peak_controls_and_plain_key_change(self):
        self.assertEqual(
            set(schema("prediction", effective(self.entry)).schema),
            {
                "peak_threshold_zone",
                "peak_threshold_system",
                "experimental_coincident_logic",
            },
        )
        self.assertEqual(
            set(schema("protection", effective(self.entry)).schema),
            {"cover_mode", "max_daily_curtailment_minutes"},
        )
        with (
            patch("custom_components.pjm.editor.er.async_get"),
            patch(
                "custom_components.pjm.editor.er.async_entries_for_config_entry",
                return_value=[],
            ),
        ):
            result = await self.flow.async_step_connection(
                {
                    "zone": "COMED",
                    "key_action": "replace",
                    "replacement": "private-test",
                }
            )
        self.assertEqual(result["step_id"], "confirm")
        self.assertNotIn("private-test", str(result["description_placeholders"]))
        self.assertEqual(self.flow.pending, {"api_key": "private-test"})
        self.hass.config_entries.async_update_entry.assert_not_called()

    async def test_reconfigure_unsupported_prices_and_stale_draft(self):
        from custom_components.pjm.config_flow import PJMConfigFlow

        flow = PJMConfigFlow()
        flow.hass = self.hass
        flow.handler = "pjm"
        flow.flow_id = "test"
        with patch.object(flow, "_get_reconfigure_entry", return_value=self.entry):
            form = await flow.async_step_reconfigure(
                {"zone": "PJM-RTO", "key_action": "keep"}
            )
        self.assertEqual(form["step_id"], "sensors")
        self.assertEqual(form["errors"]["base"], "unsupported_da_zone")
        selected = form["data_schema"]({g: {} for g in GROUPS})
        selected["prices"]["da_hrl_lmp"] = False
        self.entry.options["unrelated"] = 14
        self.assertEqual((await flow.async_step_sensors(selected))["reason"], "stale")
        self.hass.config_entries.async_update_entry.assert_not_called()

    async def test_authorized_roles_and_renames(self):
        from custom_components.pjm.history import sensors

        entries = [
            self.entry,
            NS(
                entry_id="other",
                data={"zone": "AEP", "sensors": ["da_hrl_lmp"]},
                options={},
            ),
        ]
        self.hass.config_entries.async_entries = lambda _: entries
        self.hass.states = {
            "sensor.renamed": 1,
            "sensor.denied": 1,
            "sensor.disabled": 1,
            "sensor.other": 1,
        }

        def row(name, suffix, disabled=None):
            return NS(
                entity_id="sensor." + name,
                unique_id="pjm_da_hrl_lmp_" + suffix,
                platform="pjm",
                disabled_by=disabled,
            )

        def rows(reg, entry):
            if entry == "test":
                return [
                    row("renamed", "COMED"),
                    row("denied", "COMED"),
                    row("disabled", "COMED", "user"),
                    row("old", "AEP"),
                ]
            return [row("other", "AEP")]

        c = Mock()
        c.user.permissions.check_entity.side_effect = lambda eid, kind: (
            eid != "sensor.denied"
        )
        with (
            patch("custom_components.pjm.history.er.async_get"),
            patch(
                "custom_components.pjm.history.er.async_entries_for_config_entry", rows
            ),
        ):
            await sensors.__wrapped__(self.hass, c, {"id": 1})
        data = c.send_result.call_args.args[1]
        self.assertEqual(
            [(x["entity"], x["zone"]) for x in data],
            [("sensor.renamed", "COMED"), ("sensor.other", "AEP")],
        )
        self.assertNotIn("hidden-test", str(data))

    async def test_polling_is_opt_in(self):
        values = (await self.flow.async_step_polling())["data_schema"]({})
        self.assertEqual(values["polling"], "compatibility")
        result = await self.flow.async_step_polling({"polling": "optimized"})
        self.assertEqual(result["data"], {**self.entry.options, "polling": "optimized"})
        self.assertNotIn("polling", self.entry.options)

    async def test_failed_reload_one_restore(self):
        old = dict(self.entry.options)
        self.entry.options["cover_mode"] = "reliable"
        manager = self.hass.config_entries
        manager.async_reload = AsyncMock(side_effect=[False, True])
        with patch(
            "homeassistant.components.persistent_notification.async_create"
        ) as note:
            await pjm._async_update_options(
                self.hass, self.entry, (self.entry.data, old)
            )
        manager.async_update_entry.assert_called_once_with(
            self.entry, data=self.entry.data, options=old
        )
        self.assertEqual(manager.async_reload.await_count, 2)
        note.assert_called_once()

    async def test_ten_saves_serialized_by_generation(self):
        manager = self.hass.config_entries
        manager.async_forward_entry_setups = AsyncMock()
        manager.async_reload = AsyncMock(return_value=True)
        self.entry.add_update_listener = lambda cb: setattr(self.entry, "listener", cb)
        self.entry.async_on_unload = Mock()
        for i in range(10):
            await pjm.async_setup_entry(self.hass, self.entry)
            self.entry.options["peak_threshold_zone"] = 18001 + i
            await asyncio.gather(
                *(self.entry.listener(self.hass, self.entry) for _ in range(2))
            )
        self.assertEqual(manager.async_reload.await_count, 10)
