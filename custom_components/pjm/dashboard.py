"""Serve one static module and advertise it while PJM has loaded entries."""

import hashlib
import logging
from pathlib import Path

from homeassistant.core import callback

_LOGGER = logging.getLogger(__name__)
DATA_KEY = "pjm.dashboard"
MODULE = Path(__file__).parent / "frontend" / "grid-watch.js"


def _module_url():
    """Invalidate browser caches on a card change, including pre-release builds."""
    digest = hashlib.sha256(MODULE.read_bytes()).hexdigest()[:16]
    return f"/pjm-static/grid-watch-{digest}.js"


async def async_prepare(hass):
    """Run once during domain setup. Headless installations need no frontend."""
    if "frontend" not in hass.config.components or DATA_KEY in hass.data:
        return
    try:
        from homeassistant.components import frontend
        from homeassistant.components.http import StaticPathConfig

        url = await hass.async_add_executor_job(_module_url)
        await hass.http.async_register_static_paths(
            [StaticPathConfig(url, str(MODULE), cache_headers=True)]
        )
    except Exception:
        _LOGGER.exception("Could not serve the optional PJM dashboard cards")
        return

    active = set()

    @callback
    def attach(entry):
        if not active:
            try:
                frontend.add_extra_js_url(hass, url)
            except Exception:
                _LOGGER.exception("Could not register the optional PJM cards")
                return
        token = object()
        active.add(token)

        @callback
        def detach():
            if token not in active:
                return
            active.remove(token)
            if not active:
                frontend.remove_extra_js_url(hass, url)

        entry.async_on_unload(detach)

    hass.data[DATA_KEY] = attach
