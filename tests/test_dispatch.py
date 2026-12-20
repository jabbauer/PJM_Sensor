"""Exercise actual client paths with deterministic admission and synthetic feeds."""

import ast
import asyncio
import unittest
from datetime import UTC, datetime, timedelta
from email.utils import format_datetime
from urllib.parse import parse_qs, urlsplit

import aiohttp
from support import SOURCE, Clock, Hass, load_sensor, module

transport = module("dispatch")


class Response:
    def __init__(self, body=None, status=200, retry=None, gate=None):
        self.body = body if body is not None else {"items": []}
        self.status = status
        self.headers = {"Retry-After": retry}
        self.gate = gate

    async def __aenter__(self):
        return self

    async def __aexit__(self, *args):
        pass

    async def json(self):
        if self.gate:
            await self.gate.wait()
        return self.body


class Timer:
    def __init__(self, at, run):
        self.at = at
        self.run = run
        self.cancelled = False

    def cancel(self):
        self.cancelled = True


class Tests(unittest.IsolatedAsyncioTestCase):
    @classmethod
    def setUpClass(cls):
        cls.ns, _ = load_sensor()

    def setUp(self):
        self.now = 0
        self.wall = 1700000000
        self.responses = []
        self.trace = []
        self.params = []
        self.timer = None
        self.d = transport.Dispatcher(
            self,
            clock=lambda: self.now,
            wall=lambda: self.wall,
            jitter=lambda: 1,
            later=self.later,
            quiet_seconds=0,
        )
        self.a = self.ns.PJMData(self.d, "a")
        self.b = self.ns.PJMData(self.d, "a")
        self.c = self.ns.PJMData(self.d, "b")
        Clock.value = datetime(2026, 7, 1, 15, tzinfo=Clock.DEFAULT_TIME_ZONE)

    def tearDown(self):
        self.assertFalse(self.d.pending)
        for a, b in zip(self.trace, self.trace[6:]):
            self.assertGreaterEqual(b - a, 61)

    def later(self, delay, run):
        self.timer = Timer(self.now + delay, run)
        return self.timer

    def get(self, url, **kwargs):
        self.trace.append(self.now)
        self.params.append(parse_qs(urlsplit(url).query))
        self.assertEqual(
            list(self.d.starts), [t for t in self.trace if t > self.now - 61]
        )
        response = self.responses.pop(0) if self.responses else Response()
        if isinstance(response, Exception):
            raise response
        return response

    async def settle(self):
        for _ in range(40):
            await asyncio.sleep(0)

    async def advance(self, seconds):
        await self.settle()
        target = self.now + seconds
        while self.timer and not self.timer.cancelled and self.timer.at <= target:
            self.now = self.timer.at
            self.timer.cancel()
            self.timer.run()
            await self.settle()
        self.now = target

    def read(self, i, owner=None, priority=0):
        return asyncio.create_task((owner or self.a)._read("feed", {"i": i}, priority))

    def reboot(self):
        self.d.shutdown()
        self.d = transport.Dispatcher(self, clock=lambda: self.now, later=self.later)
        self.a = self.ns.PJMData(self.d, "a")
        self.b = self.ns.PJMData(self.d, "a")

    async def test_restart_then_second_reboot_and_reload(self):
        await asyncio.gather(*(self.read(i) for i in range(6)))
        await self.advance(10)
        self.reboot()
        old = self.read(9)
        await self.advance(40)
        self.reboot()
        self.a._subscription_key = None
        self.responses = [Response({"subscriptionKey": "a"})]
        work = [self.read(i) for i in range(6)]
        await self.advance(60.999)
        self.assertTrue(old.cancelled())
        self.assertEqual(self.trace, [0] * 6)
        await self.advance(0.001)
        self.assertEqual(self.trace, [0] * 6 + [111] * 6)
        self.assertEqual(self.params[6], {})
        self.d.unload(self.a)
        self.a = self.ns.PJMData(self.d, "a")
        replacement = self.read(9)
        await self.advance(61)
        await asyncio.gather(*work, return_exceptions=True)
        self.assertEqual(await replacement, [])
        self.assertEqual(self.trace[-1], 172)
        self.assertEqual(self.d.attempts, 7)

    async def test_longer_cooldown_and_wall_adjustment(self):
        self.reboot()
        self.d.cooldown = 180
        work = self.read(1)
        await self.advance(61)
        self.wall -= 300
        await self.advance(118)
        self.assertFalse(self.trace)
        await self.advance(1)
        self.assertEqual(await work, [])
        self.assertEqual(self.trace, [180])
        self.assertEqual(self.d.queue_seconds, 180)
        self.assertEqual(self.d.rejections, 0)

    async def test_first_regular_poll_and_optional_load_sensors(self):
        self.reboot()
        entities = [
            self.ns.PJMSensor(self.a, kind, zone, None)
            for kind, zone in (
                ("instantaneous_zone_load", "COMED"),
                ("instantaneous_total_load", "PJM RTO"),
            )
        ]
        for entity in entities:
            self.assertIsNone(entity.extra_state_attributes["observed_rate_of_change"])
            self.assertFalse(entity.available)
            await entity.async_update()
        for target in (61, 300):
            Clock.value += timedelta(seconds=target - self.now)
            await self.advance(target - self.now)
            self.responses = [
                Response(
                    {
                        "items": [
                            {
                                "area": zone,
                                "instantaneous_load": value,
                                "datetime_beginning_utc": Clock.utcnow().isoformat(),
                            }
                            for zone, value in (("COMED", 200), ("PJM RTO", 500))
                        ]
                    }
                )
            ]
            await asyncio.gather(*(entity.async_update() for entity in entities))
            for entity in entities:
                await entity.async_update()
            self.assertEqual([e.native_value for e in entities], [200, 500])
        self.assertEqual(self.trace, [61, 300])
        self.assertEqual([len(e._load_history) for e in entities], [2, 2])

    async def test_midnight_rebuild_after_page_wait(self):
        self.reboot()
        Clock.value = Clock.value.replace(hour=23, minute=59)
        await self.advance(61)
        sensor = self.ns.PJMSensor(self.a, "da_hrl_lmp", "COMED", None)
        self.d.cooldown = 90
        work = asyncio.create_task(sensor.async_update())
        await self.settle()
        Clock.value += timedelta(minutes=1)
        await self.advance(29)
        await work
        self.assertEqual(self.trace, [90])
        self.assertTrue(
            self.params[0]["datetime_beginning_utc"][0].startswith("07/02/2026 05:00")
        )
        self.assertIsNone(sensor.native_value)
        self.assertFalse(sensor.available)

    async def test_seven_reads_two_entries(self):
        self.reboot()
        before = [self.read(1), self.read(1, self.b)]
        work = before + [self.read(n) for n in range(2, 8)]
        await self.advance(61)
        self.assertEqual(self.trace, [61] * 6)
        self.assertEqual(self.d.shared, 1)
        await self.advance(61)
        await asyncio.gather(*work)
        self.assertEqual(self.trace, [61] * 6 + [122])

    async def test_rolling_reload_priority_and_scopes(self):
        work = [self.read(i) for i in range(6)]
        work.extend([self.read(0, self.b), self.read(0, self.c)])
        low = self.read(8, self.c, 2)
        stale = self.read(9, self.b)
        await self.settle()
        self.assertEqual(self.trace, [0] * 6)
        self.d.unload(self.b)
        self.wall -= 3600
        replacement = self.ns.PJMData(self.d, "a")
        high = self.read(10, replacement)
        await self.advance(60.999)
        self.assertEqual(len(self.trace), 6)
        await self.advance(1)
        await asyncio.gather(*work, low, high)
        self.assertTrue(stale.cancelled())
        self.assertEqual(self.trace, [0] * 6 + [61] * 3)
        self.assertEqual([p["i"][0] for p in self.params[-3:]], ["0", "10", "8"])

    async def test_cooldown_survives_last_entry(self):
        for retry, delay in [
            ("90", 90),
            (
                format_datetime(
                    datetime.fromtimestamp(self.wall + 75, UTC), usegmt=True
                ),
                75,
            ),
        ]:
            self.responses.append(Response(status=429, retry=retry))
            start = self.now
            old = self.read(0)
            await self.settle()
            self.d.unload(self.a)
            self.a = self.ns.PJMData(self.d, "a")
            new = self.read(1)
            self.wall += 1000
            await self.advance(delay - 1)
            self.assertFalse(new.done())
            await self.advance(1)
            self.assertTrue(old.cancelled())
            self.assertEqual(await new, [])
            self.assertEqual(self.trace[-2:], [start, start + delay])
            self.wall -= 1000

    async def test_retry_and_no_failure_cache(self):
        self.responses = [
            Response(status=429, retry="bad"),
            Response(status=429),
            Response(status=403),
        ]
        a, b = self.read(1), self.read(1, self.b)
        await self.advance(182)
        self.assertEqual(await asyncio.gather(a, b), [None, None])
        self.assertEqual(self.trace, [0, 61, 182])
        self.assertEqual(await self.read(1), [])
        self.assertEqual(self.trace[-1], 182)

    async def test_dns_timeout_and_missing_node(self):
        self.responses = [
            aiohttp.ClientConnectionError(),
            TimeoutError(),
            Response({"items": [{"pnode_id": 2, "total_lmp_rt": 10}]}),
            Response(
                {
                    "items": [
                        {"pnode_id": 1, "total_lmp_rt": -10},
                        {"pnode_id": 1, "total_lmp_rt": 4},
                    ]
                }
            ),
        ]
        work = asyncio.gather(self.a.async_update_lmp(1), self.b.async_update_lmp(1))
        await self.advance(17)
        self.assertEqual(await work, [None, None])
        self.assertEqual(self.trace, [0, 6, 17])
        self.assertEqual(await self.a.async_update_lmp(1), -3)

    async def test_shared_cancellation_and_shutdown(self):
        gate = asyncio.Event()
        self.responses = [
            Response(gate=gate),
            Response(status=503),
            Response(gate=asyncio.Event()),
        ]
        x, y = self.read(1), self.read(1, self.b)
        await self.settle()
        x.cancel()
        gate.set()
        self.assertEqual(await y, [])
        self.assertTrue(x.cancelled())
        z = self.read(2)
        await self.settle()
        z.cancel()
        await self.advance(20)
        self.assertEqual(self.trace, [0, 0])
        stale = self.read(3)
        await self.settle()
        self.d.shutdown()
        await self.settle()
        self.assertTrue(stale.cancelled())
        self.assertEqual(list(self.d.starts), [0, 0, 20])

    async def test_queued_midnight_and_expiration(self):
        self.d.cooldown = 30
        old = self.read(1)
        await self.settle()
        Clock.value += timedelta(days=1)
        await self.advance(30)
        self.assertIsNone(await old)
        self.d.cooldown = 1000
        work = self.read(2)
        await self.advance(300)
        self.assertIsNone(await work)
        self.assertEqual(self.trace, [])

    async def test_load_key_recovery_and_history(self):
        def row(area, mw, age=0):
            return {
                "area": area,
                "instantaneous_load": mw,
                "datetime_beginning_utc": (
                    Clock.utcnow() - timedelta(minutes=age)
                ).isoformat(),
            }

        response = Response(
            {"items": [row("A", 100, 4), row("B", 200), row("A", 110), row("A", None)]}
        )
        self.responses = [
            Response({"subscriptionKey": "test"}),
            response,
            response,
            Response(),
            response,
        ]
        self.a._subscription_key = None
        sensor = self.ns.CoincidentPeakPredictionSensor(
            self.a, "A", 10, 0.8, "coincident_peak_prediction_zone", Hass()
        )
        self.assertTrue(await sensor._update_instantaneous_load())
        self.assertEqual(sensor._state, 110)
        self.assertEqual(await self.a.async_update_instantaneous("B"), 200)
        self.assertEqual(len(self.trace), 2)
        Clock.value += timedelta(minutes=5)
        self.assertFalse(await sensor._update_instantaneous_load())
        self.assertEqual(len(sensor._load_history), 1)
        self.assertIsNone(await self.a.async_update_instantaneous("C"))
        self.assertEqual(await self.b.async_update_instantaneous("A"), 110)
        self.assertEqual(len(self.trace), 5)

    async def test_forecast_filters_and_copies(self):
        row = {
            "forecast_datetime_ending_utc": "2026-07-01T21:00:00",
            "forecast_load_mw": 200,
        }
        self.responses = [Response({"items": [row, row]})] * 3
        one, two, other, daily = await asyncio.gather(
            self.a.async_update_short_forecast("A"),
            self.b.async_update_short_forecast("A"),
            self.a.async_update_short_forecast("B"),
            self.a.async_update_forecast("A"),
        )
        one[0].clear()
        self.assertEqual(two, await self.a.async_update_short_forecast("A"))
        self.assertEqual(
            two, await self.ns.PJMData(self.d, "a").async_update_short_forecast("A")
        )
        self.assertEqual(two, other)
        self.assertEqual(two, daily)
        self.assertEqual(len(self.trace), 3)

    async def test_pages_and_partial_failure(self):
        page = Response({"items": [{}] * 100})
        self.responses = [page] * 4 + [Response({"items": [{}]})]

        async def pages():
            return await self.a._fetch_da_hrl_lmp_items(
                1, "A", "time", Clock.now().date()
            )

        self.assertEqual(len(await pages()), 401)
        self.assertEqual(
            [int(p["startRow"][0]) for p in self.params], [1, 101, 201, 301, 401]
        )
        self.responses = [page, Response(status=503), Response(status=400)]
        work = asyncio.create_task(pages())
        await self.advance(67)
        self.assertIsNone(await work)
        self.assertEqual(self.trace, [0] * 6 + [61, 67])
        self.assertEqual(self.params[-1], self.params[-2])

    async def test_obsolete_price_window_and_failed_short_forecast(self):
        gate = asyncio.Event()
        self.responses = [
            Response({"items": [{"pnode_id": 1, "total_lmp_rt": 60}]}, gate=gate),
            Response(status=400),
        ]
        price = asyncio.create_task(self.a.async_update_lmp(1))
        await self.settle()
        Clock.value += timedelta(minutes=5)
        gate.set()
        self.assertIsNone(await price)
        sensor = self.ns.CoincidentPeakPredictionSensor(
            self.a, "A", 10, 0.8, "coincident_peak_prediction_zone", Hass()
        )
        previous = Clock.now() - timedelta(minutes=20)
        sensor._last_short_forecast_update = previous
        await sensor._update_short_forecast()
        self.assertEqual(sensor._last_short_forecast_update, previous)
        self.assertEqual(self.trace, [0, 0])

    async def test_live_unload_and_identical_query_order(self):
        gate = asyncio.Event()
        self.responses = [Response({"items": [{"mw": 1}]}, gate=gate)]
        one = asyncio.create_task(
            self.a._read("feed", {"area": "region", "page": 1}, 0)
        )
        two = asyncio.create_task(
            self.b._read("feed", {"page": "1", "area": "region"}, 0)
        )
        await self.settle()
        self.d.unload(self.a)
        gate.set()
        self.assertEqual(await two, [{"mw": 1}])
        self.assertTrue(one.cancelled())
        self.assertEqual(self.trace, [0])

    async def test_five_full_pages_never_request_sixth(self):
        self.responses = [Response({"items": [{}] * 100})] * 5
        self.assertIsNone(await self.a.async_update_da_hrl_lmp("COMED"))
        self.assertEqual(self.trace, [0] * 5)

    async def test_recovery_one_observation_per_source_interval(self):
        sensor = self.ns.CoincidentPeakPredictionSensor(
            self.a, "A", 10, 0.8, "coincident_peak_prediction_zone", Hass()
        )

        def sample():
            return Response(
                {
                    "items": [
                        {
                            "area": "A",
                            "instantaneous_load": 120,
                            "datetime_beginning_utc": Clock.utcnow().isoformat(),
                        }
                    ]
                }
            )

        self.responses = [TimeoutError(), TimeoutError(), TimeoutError(), sample()]
        work = asyncio.create_task(sensor._update_instantaneous_load())
        await self.advance(17)
        self.assertFalse(await work)
        self.assertFalse(sensor._load_history)
        self.assertTrue(await sensor._update_instantaneous_load())
        self.assertFalse(await sensor._update_instantaneous_load())
        Clock.value += timedelta(minutes=5)
        self.responses = [sample()]
        self.assertTrue(await sensor._update_instantaneous_load())
        self.assertEqual(len(sensor._load_history), 2)
        self.assertEqual(self.trace, [0, 6, 17, 17, 17])

    async def test_key_failure_stops_before_feed(self):
        self.a._subscription_key = None
        self.responses = [Response(status=403)]
        self.assertIsNone(await self.a.async_update_lmp(1))
        self.assertEqual(self.params, [{}])

    async def test_real_disconnect_no_library_resend(self):
        connections = []

        async def drop(reader, writer):
            await reader.readuntil(b"\r\n\r\n")
            connections.append(self.now)
            writer.close()
            await writer.wait_closed()

        async with await asyncio.start_server(drop, "127.0.0.1", 0) as server:
            port = server.sockets[0].getsockname()[1]
            async with aiohttp.ClientSession(
                middlewares=(transport.single_send,)
            ) as session:
                self.d.session = session
                work = asyncio.create_task(
                    self.a._read(f"http://127.0.0.1:{port}", {}, 0)
                )
                await self.advance(17)
                self.assertIsNone(await asyncio.wait_for(work, 2))
                self.assertEqual(connections, [0, 6, 17])
                self.assertEqual(connections, list(self.d.starts))

    def test_only_one_http_path(self):
        paths = []
        for path in SOURCE.rglob("*.py"):
            for node in ast.walk(ast.parse(path.read_text(encoding="utf8"))):
                if not isinstance(node, ast.Call) or not isinstance(
                    node.func, ast.Attribute
                ):
                    continue
                name = ast.unparse(node.func.value).lower()
                if node.func.attr in ("request", "urlopen") or (
                    node.func.attr in ("get", "post")
                    and any(
                        part in name
                        for part in (
                            "session",
                            "aiohttp",
                            "requests",
                            "httpx",
                            "client",
                        )
                    )
                ):
                    paths.append(path.name)
        self.assertEqual(paths, ["dispatch.py"])
