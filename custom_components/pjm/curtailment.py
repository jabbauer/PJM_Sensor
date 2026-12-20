"""Elapsed-time curtailment accounting, independent of HA and prediction locks."""
from datetime import datetime, timedelta, timezone
import math


class CurtailmentBudget:
    """Count all active intervals against a local calendar-day allowance.

    Checkpoints include activity. Explicit resumption charges elapsed time
    only through the saved deadline or the next hour, whichever comes first.
    """

    def __init__(self):
        self.day = None
        self.seconds = 0.0
        self.active = False
        self.checkpoint = None
        self.last_activation = None
        self.resume_until = None

    def advance(self, now, requested, limit_seconds):
        if now.tzinfo is None:
            raise ValueError("Curtailment accounting needs timezone-aware time")
        today = now.date().isoformat()
        if today != self.day:
            self.day = today
            self.seconds = 0.0
            self.active = False
            self.checkpoint = None
            self.last_activation = None
            self.resume_until = None
        if self.active and self.checkpoint is not None:
            end = now.astimezone(timezone.utc)
            if self.resume_until is not None:
                end = min(end, self.resume_until)
                if now.astimezone(timezone.utc) >= self.resume_until:
                    self.resume_until = None
            elapsed = max(0.0, (end -
                                self.checkpoint.astimezone(timezone.utc)).total_seconds())
            self.seconds += elapsed
        self.checkpoint = now
        active = bool(requested and self.seconds < limit_seconds)
        if active and not self.active:
            self.last_activation = now.isoformat()
        self.active = active
        if not active:
            self.resume_until = None
        return active

    def deadline(self, now, limit_seconds):
        if not self.active:
            return None
        deadline = self.checkpoint.astimezone(timezone.utc) + timedelta(
            seconds=max(0, limit_seconds-self.seconds))
        return min(deadline, self.resume_until) if self.resume_until else deadline

    def snapshot(self):
        return dict(day=self.day, seconds=self.seconds, active=self.active,
                    checkpoint=self.checkpoint.isoformat() if self.checkpoint else None,
                    last_activation=self.last_activation)

    def restore(self, data, now, limit_seconds, *, resume=False):
        if not data or data.get("day") != now.date().isoformat():
            self.advance(now, False, limit_seconds)
            return
        seconds = float(data.get("seconds", 0))
        if not math.isfinite(seconds) or seconds < 0:
            raise ValueError("Invalid saved curtailment usage")
        self.day = data["day"]
        self.seconds = seconds
        raw = data.get("checkpoint")
        self.checkpoint = datetime.fromisoformat(raw) if raw else now
        if self.checkpoint.tzinfo is None:
            raise ValueError("Invalid saved curtailment checkpoint")
        self.active = data.get("active") is True
        self.last_activation = data.get("last_activation")
        if resume and self.active and raw and self.last_activation:
            checkpoint = self.checkpoint.astimezone(now.tzinfo)
            activation = datetime.fromisoformat(self.last_activation)
            if (checkpoint.date() != now.date() or activation.tzinfo is None
                    or activation.astimezone(now.tzinfo).date() != now.date()
                    or activation.astimezone(timezone.utc) > self.checkpoint.astimezone(timezone.utc)
                    or self.checkpoint.astimezone(timezone.utc) > now.astimezone(timezone.utc)):
                raise ValueError("Inconsistent active checkpoint")
            # A new hour requires a fresh decision, even in a repeated DST hour.
            remaining = 3600 - (checkpoint.minute * 60 + checkpoint.second
                                + checkpoint.microsecond / 1e6)
            boundary = checkpoint.astimezone(timezone.utc) + timedelta(seconds=remaining)
            # Account the interval under the previous declaration's terms.
            # A newly lowered cap only limits what may continue from now.
            self.resume_until = boundary
            if data.get("resume_until"):
                saved = datetime.fromisoformat(data["resume_until"])
                if saved.tzinfo is None:
                    raise ValueError("Invalid protection deadline")
                self.resume_until = min(boundary, saved.astimezone(timezone.utc))
            else:
                # Legacy snapshots have no separate deadline.
                self.resume_until = self.deadline(now, limit_seconds)
        self.advance(now, bool(self.resume_until and now.astimezone(timezone.utc)
                               < self.resume_until), limit_seconds)
        if self.active:
            self.resume_until = self.deadline(now, limit_seconds)
