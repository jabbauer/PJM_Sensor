"""One event-loop dispatcher for every PJM config entry."""

import asyncio
import logging
import random
import time
from collections import deque
from copy import deepcopy
from email.utils import parsedate_to_datetime
from urllib.parse import urlencode

import aiohttp

DATA_KEY = "pjm.dispatch"
_LOGGER = logging.getLogger(__name__)


async def single_send(request, handler):
    """Hand persistent-connection retries back to the dispatcher."""
    try:
        return await handler(request)
    except aiohttp.ClientConnectorError:
        raise
    except (aiohttp.ClientOSError, aiohttp.ServerDisconnectedError) as error:
        raise aiohttp.ClientConnectionError("PJM connection interrupted") from error


def retry_delay(value, wall):
    """Convert a relative or absolute provider deadline once, on receipt."""
    if not value:
        return None
    value = value.strip()
    try:
        if value.isascii() and value.isdecimal():
            return float(int(value))
        date = parsedate_to_datetime(value)
        if date.tzinfo:
            return max(0, date.timestamp() - wall())
    except (ValueError, TypeError, OverflowError, OSError):
        pass
    return None


class _Read:
    def __init__(self, priority, now, valid):
        self.priority = priority
        self.queued = self.ready = now
        self.expires = now + 300
        self.valid = valid
        self.waiters = {}
        self.task = None
        self.attempts = 0


class Dispatcher:
    """Only the event loop modifies the queue, with no await during admission."""

    def __init__(
        self,
        session,
        *,
        clock=time.monotonic,
        wall=time.time,
        jitter=lambda: random.uniform(0.1, 3),
        later=None,
        quiet_seconds=61,
        sleep=asyncio.sleep,
    ):
        self.session = session
        self.clock = clock
        self.wall = wall
        self.jitter = jitter
        self.later = later
        self.sleep = sleep
        self.boot_until = clock() + quiet_seconds
        self.attempts = self.shared = self.rejections = 0
        self.queue_seconds = 0.0
        self.last_area = None
        self.starts = deque()
        self.cooldown = 0
        self.pending = {}
        self.timer = None
        self.closed = False
        self._cycle = None
        self._cache = {}

    def cache_for(self, cycle, credential):
        """Only validated load and forecast rows can be reused this poll."""
        if self.closed or not credential:
            return {}
        if self._cycle is None or cycle > self._cycle:
            self._cache.clear()
            self._cycle = cycle
        if cycle != self._cycle:
            return {}
        return self._cache.setdefault(credential, {})

    async def get(self, owner, endpoint, params, credential, priority, cycle, valid):
        key = (
            endpoint,
            tuple(sorted((k, str(v)) for k, v in params.items())),
            credential,
            cycle,
        )
        if self.closed or owner.closed:
            raise asyncio.CancelledError
        if not valid():
            return None
        job = self.pending.get(key)
        if job is not None and not any(not f.done() for f in job.waiters):
            self._finish(key, job)
            job = None
        if job is None:
            job = self.pending[key] = _Read(priority, self.clock(), valid)
        else:
            self.shared += 1
            job.priority = min(job.priority, priority)
        future = asyncio.get_running_loop().create_future()
        job.waiters[future] = owner
        self._wake()
        try:
            result = await future
            if self.closed or owner.closed:
                raise asyncio.CancelledError
            return deepcopy(result) if valid() else None
        finally:
            job.waiters.pop(future, None)
            if not job.waiters and self.pending.get(key) is job:
                self._finish(key, job)
                self._wake()

    def unload(self, owner):
        owner.closed = True
        self._cache.clear()
        for key, job in list(self.pending.items()):
            for future, client in job.waiters.items():
                if owner is client:
                    future.cancel()
            if all(f.done() for f in job.waiters):
                self._finish(key, job)
        self._wake()

    def shutdown(self, *_):
        self.closed = True
        self._cache.clear()
        for key, job in list(self.pending.items()):
            for future in job.waiters:
                future.cancel()
            self._finish(key, job)
        self._wake()

    def _finish(self, key, job, value=None):
        if self.pending.get(key) is not job:
            return
        del self.pending[key]
        if job.task and job.task is not asyncio.current_task():
            job.task.cancel()
        for future in job.waiters:
            if not future.done():
                future.set_result(value)

    def _wake(self):
        if self.timer:
            self.timer.cancel()
            self.timer = None
        if self.pending and not self.closed:
            self.timer = asyncio.get_running_loop().call_soon(self._pump)

    def _floor(self, now):
        while self.starts and now >= self.starts[0] + 61:
            self.starts.popleft()
        return max(
            self.boot_until,
            self.cooldown,
            self.starts[0] + 61 if len(self.starts) >= 6 else 0,
        )

    def _pump(self):
        self.timer = None
        now = self.clock()
        floor = self._floor(now)
        ready = []
        wake = None
        for key, job in list(self.pending.items()):
            if (
                now >= job.expires
                or not job.valid()
                or all(f.done() for f in job.waiters)
            ):
                self._finish(key, job)
                continue
            due = job.expires
            if job.task is None:
                due = min(due, max(floor, job.ready))
                if due <= now:
                    ready.append((key, job))
            wake = due if wake is None else min(wake, due)
        if ready:

            def order(pair):
                key, job = pair
                area = dict(key[1]).get("forecast_area")
                # Equal operational deadlines rotate regional forecast reads.
                return (
                    job.priority,
                    int(job.expires),
                    bool(area and area == self.last_area),
                    job.expires,
                )

            key, job = min(ready, key=order)
            job.task = asyncio.create_task(self._send(key, job), eager_start=False)
        elif wake is not None:
            later = self.later or asyncio.get_running_loop().call_later
            self.timer = later(wake - now, self._pump)

    async def _send(self, key, job):
        endpoint, params, credential, _ = key
        url = endpoint + ("?" + urlencode(params) if params else "")
        headers = (
            {
                "Ocp-Apim-Subscription-Key": credential,
                "Content-Type": "application/json",
            }
            if credential
            else {}
        )
        result = None
        retry = False
        throttled = False
        try:
            now = self.clock()
            if (
                self.pending.get(key) is not job
                or all(f.done() for f in job.waiters)
                or not job.valid()
                or now >= job.expires
            ):
                return
            if now < self._floor(now):
                throttled = True
                retry = True
                return
            self._wake()
            job.attempts += 1
            self.last_area = dict(params).get("forecast_area", self.last_area)
            self.attempts += 1
            self.queue_seconds += now - job.queued
            self.starts.append(self.clock())
            async with self.session.get(
                url,
                headers=headers,
                timeout=aiohttp.ClientTimeout(total=60),
                allow_redirects=False,
            ) as response:
                status = response.status
                if status == 429:
                    self.rejections += 1
                    throttled = True
                    delay = retry_delay(
                        getattr(response, "headers", {}).get("Retry-After"), self.wall
                    )
                    if delay is None:
                        delay = 60 * 2 ** (job.attempts - 1) + self.jitter()
                    self.cooldown = max(self.cooldown, self.clock() + delay)
                    _LOGGER.warning("PJM HTTP 429, shared cooldown %.1fs", delay)
                    retry = True
                elif status == 408 or 500 <= status < 600:
                    _LOGGER.warning("PJM transient HTTP %s", status)
                    retry = True
                elif 200 <= status < 300:
                    data = await response.json()
                    if isinstance(data, dict):
                        result = data
                else:
                    _LOGGER.error("PJM rejected request or redirect (HTTP %s)", status)
        except (aiohttp.ClientSSLError, aiohttp.ServerFingerprintMismatch):
            _LOGGER.error("PJM TLS validation failed")
        except (
            TimeoutError,
            aiohttp.ClientConnectionError,
            aiohttp.ClientPayloadError,
        ) as error:
            _LOGGER.warning(
                "PJM transient transport failure (%s)", type(error).__name__
            )
            retry = True
        except (aiohttp.ClientError, ValueError, TypeError, LookupError) as error:
            _LOGGER.error("PJM response failed (%s)", type(error).__name__)
        finally:
            if retry and job.attempts < 3:
                job.task = None
                job.queued = job.ready = self.clock()
                if not throttled:
                    job.ready += 5 * 2 ** (job.attempts - 1) + self.jitter()
            else:
                self._finish(key, job, result if self.clock() < job.expires else None)
            self._wake()
            _LOGGER.debug(
                "PJM dispatch totals: queue_seconds=%.3f shared=%d attempts=%d http_429=%d",
                self.queue_seconds,
                self.shared,
                self.attempts,
                self.rejections,
            )
