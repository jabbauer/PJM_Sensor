"""Exercise Home Assistant's static file handler and frontend module registry."""

import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock, patch

from aiohttp.test_utils import TestClient, TestServer
from homeassistant.components import frontend
from homeassistant.components.http.server import (
    KEY_ALLOW_CONFIGURED_CORS,
    HomeAssistantHTTP,
)
from homeassistant.core import HomeAssistant

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from custom_components import pjm
from custom_components.pjm import dashboard


class Dashboard(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        folder = TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.hass = HomeAssistant(folder.name)

    async def test_headless(self):
        await dashboard.async_prepare(self.hass)
        self.assertNotIn(dashboard.DATA_KEY, self.hass.data)

    async def test_missing_module_is_optional(self):
        self.hass.config.components.add("frontend")
        with (
            patch.object(dashboard, "_module_url", side_effect=OSError),
            self.assertLogs(dashboard.__name__, level="ERROR"),
        ):
            await dashboard.async_prepare(self.hass)
        self.assertNotIn(dashboard.DATA_KEY, self.hass.data)

    async def test_failed_forward_never_advertises_module(self):
        attach = Mock()
        self.hass.data[dashboard.DATA_KEY] = attach
        entry = SimpleNamespace(
            data={}, options={}, async_on_unload=Mock(), add_update_listener=Mock()
        )
        self.hass.config_entries = SimpleNamespace(
            async_forward_entry_setups=AsyncMock(side_effect=ValueError)
        )
        with self.assertRaises(ValueError):
            await pjm.async_setup_entry(self.hass, entry)
        attach.assert_not_called()
        self.hass.config_entries.async_forward_entry_setups.side_effect = None
        self.assertTrue(await pjm.async_setup_entry(self.hass, entry))
        attach.assert_called_once_with(entry)

    async def test_multiple_entries_reload_and_http(self):
        hass = self.hass
        hass.config.components.add("frontend")
        hass.http = HomeAssistantHTTP(hass, None, None, None, None, 0, [], "modern")
        hass.http.app[KEY_ALLOW_CONFIGURED_CORS] = Mock()
        changed = Mock()
        other = "/local/my-other-card.js"
        manager = frontend.UrlManager(changed, [other])
        hass.data[frontend.DATA_EXTRA_MODULE_URL] = manager
        await dashboard.async_prepare(hass)
        await dashboard.async_prepare(hass)
        attach = hass.data[dashboard.DATA_KEY]
        cleanup = []
        entry = SimpleNamespace(async_on_unload=cleanup.append)
        attach(entry)
        attach(entry)
        url = await hass.async_add_executor_job(dashboard._module_url)
        self.assertEqual(manager.urls, {other, url})
        changed.assert_called_once_with("added", url)
        cleanup[0]()
        cleanup[0]()
        self.assertIn(url, manager.urls)
        cleanup[1]()
        self.assertEqual(manager.urls, {other})
        attach(entry)
        async with TestClient(TestServer(hass.http.app)) as client:
            response = await client.get(url)
            self.assertEqual(response.status, 200)
            self.assertIn("javascript", response.content_type)
            self.assertEqual(await response.read(), dashboard.MODULE.read_bytes())
            self.assertEqual(
                (await client.get("/pjm-static/manifest.json")).status, 404
            )
        cleanup[-1]()
        self.assertEqual(manager.urls, {other})
        await hass.async_block_till_done()
