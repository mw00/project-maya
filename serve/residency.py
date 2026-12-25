"""One swap worker per listener. Tickets are private objects, never client rids (#330)."""
import contextlib
import math
import os
import threading
import time
from dataclasses import dataclass


class Unavailable(Exception):
    pass


class LoadDenied(Exception):
    """The caller's load authorization has already reported its rejection."""


class LoadRejected(Unavailable):
    """A target was rejected before the resident engine was touched."""


@dataclass(eq=False)
class _Ticket:
    target: str | None
    queued_at: float
    cancel: threading.Event
    bypasses: int = 0


class Residency:
    def __init__(self, current, swap, capacity=1):
        self.current = self.target = current
        self.swap = swap
        self.capacity = capacity
        self.cv = threading.Condition()
        self.active = 0
        self.queue = []
        self.requested = {}
        self.rejected = {}
        self.rejection = None
        self.observed = {}
        self.switch_total = 0.0
        self.cold_total = 0.0
        self.cold = False
        self.timeout = float(os.getenv('MAYA_HOLD_S', '150'))
        self.drain_timeout = float(os.getenv('MAYA_DRAIN_S', '1800'))
        self.limit = int(os.getenv('MAYA_HOLD_MAX', '64'))
        self.batch_enabled = os.getenv('MAYA_MODEL_BATCH', '0') == '1'
        try:
            self.batch_max = int(os.getenv('MAYA_MODEL_BATCH_MAX', '4'))
            self.batch_wait = float(os.getenv('MAYA_MODEL_BATCH_WAIT_S', '60'))
        except ValueError:
            self.batch_max, self.batch_wait = 0, 0.0
        if self.batch_max <= 0 or self.batch_wait <= 0 or not math.isfinite(self.batch_wait):
            self.batch_enabled = False
        self.failure = None
        self.state = 'ready'
        self.hold_started = None
        self.load_started = None
        self._automatic_drain = False
        self._automatic_ticket = None

    def load(self, target, *, automatic=False):
        with self.cv:
            self.target = target
            self.rejection = None
            self._automatic_drain = automatic and self.state == 'ready'
            self._automatic_ticket = self.queue[0] if self._automatic_drain else None
            self.cv.notify_all()
            if self.state != 'loading':
                self._before_load = self.state
                self.cold = self.state == 'unloaded'
                self.state = 'loading'
                self.hold_started = time.monotonic()
                self.load_started = None
                self.cv.notify_all()
                threading.Thread(target=self._worker, name='maya-swap', daemon=True).start()

    def _batch_candidate(self):
        """First explicit resident waiter; caller holds cv, never limits engine capacity."""
        if (not self.batch_enabled or not self._automatic_drain
                or self._before_load != 'ready' or self.load_started is not None
                or self.batch_max <= 0 or self.batch_wait <= 0):
            return None
        cutoff = time.monotonic() - self.batch_wait
        for i, ticket in enumerate(self.queue):
            if not ticket.target or ticket.cancel.is_set():
                break
            if ticket.target == self.current:
                return ticket if i else None
            if ticket.bypasses >= self.batch_max or ticket.queued_at <= cutoff:
                break
        return None

    def switch_clock(self, now):
        """Cumulative teardown/loading time, excluding drain and cold starts; caller holds cv."""
        return self.clocks(now)[0]

    def clocks(self, now):
        """Independent switch/cold-start clocks. Never charge old requests draining to either."""
        elapsed = max(0, now - self.load_started) if self.state == 'loading' and self.load_started is not None else 0
        return (self.switch_total + (0 if self.cold else elapsed),
                self.cold_total + (elapsed if self.cold else 0))

    def _time_left(self, queued_at):
        start, timeout = ((self.hold_started, self.drain_timeout) if self.load_started is None
                          else (self.load_started, self.timeout))
        left = max(queued_at, start) + timeout - time.monotonic()
        if left <= 0:
            phase = 'drain' if self.load_started is None else 'hold'
            raise Unavailable(f'model {phase} deadline expired')
        return left

    def wait(self):
        with self.cv:
            queued_at = time.monotonic()
            while self.state == 'loading':
                self.cv.wait(self._time_left(queued_at))
            if self.state == 'failed':
                raise Unavailable(str(self.failure))
            if self.rejection is not None:
                raise self.rejection
            return self.current

    def _worker(self):
        with self.cv:
            while self.active or self._batch_candidate() is not None:
                self.cv.wait(.1)
            if self._automatic_drain and (not self.queue
                    or self.queue[0] is not self._automatic_ticket
                    or self._automatic_ticket.cancel.is_set()):
                # The authorized load owner disappeared while draining. Return to
                # admission so the next head checks its own load authorization.
                self.target = self.current
                self.switch_total = self.switch_clock(time.monotonic())
                self.state = self._before_load
                self._automatic_drain = False
                self._automatic_ticket = None
                self.cv.notify_all()
                return
            self._automatic_drain = False
            self._automatic_ticket = None
            # A pinned reload can change unloaded/ready while this worker drains.
            # Rejection must restore the reconciled resident, not a stale snapshot.
            resident_state = self._before_load
            resident_failure = self.failure
            self.cold = resident_state == 'unloaded'
            self.load_started = time.monotonic()
            self.cv.notify_all()
        while True:
            with self.cv:
                target = self.target
            try:
                capacity = self.swap(target)
            except (Exception, SystemExit) as exc:
                with self.cv:
                    if not isinstance(exc, LoadRejected):
                        # A superseded attempt may already have destroyed the old
                        # runtime. A later harmless rejection cannot revive it.
                        resident_state = 'failed'
                        resident_failure = Unavailable(str(exc) or 'engine failed')
                    if target != self.target:
                        continue
                    if isinstance(exc, LoadRejected) and resident_state in ('ready', 'unloaded'):
                        self.rejection = exc
                        self.rejected.update({ticket: exc for ticket in self.queue
                                              if self.requested[ticket] == target})
                        self.target = self.current
                        self.switch_total, self.cold_total = self.clocks(time.monotonic())
                        self.state = resident_state
                        self.cv.notify_all()
                        return
                    self.failure = resident_failure or Unavailable(str(exc) or 'engine failed')
                    self.switch_total, self.cold_total = self.clocks(time.monotonic())
                    self.state = 'failed'
                    self.cv.notify_all()
                    return
            with self.cv:
                self.current, self.capacity = target, capacity
                resident_state = 'ready'
                if target == self.target:
                    self.switch_total, self.cold_total = self.clocks(time.monotonic())
                    self.state = 'ready'
                    self.cv.notify_all()
                    return
                # The first cold target is now resident; any superseding target is a switch.
                now = time.monotonic()
                self.switch_total, self.cold_total = self.clocks(now)
                self.cold = False
                self.load_started = now

    @contextlib.contextmanager
    def admit(self, cancel, target=None, observation=None, check_load=None):
        with self.cv:
            if self.state == 'loading' and len(self.queue) >= self.limit:
                raise Unavailable('model hold queue full')
            if self.state == 'failed':
                raise Unavailable(str(self.failure))
            previous = self.failure
            queued_at = time.monotonic()
            ticket = _Ticket(target, queued_at, cancel)
            self.queue.append(ticket)
            self.requested[ticket] = target
            if observation is not None:
                self.observed[ticket] = (observation, queued_at, self.clocks(queued_at))
            try:
                while True:
                    if cancel.is_set():
                        raise Unavailable('disconnected')
                    if ticket in self.rejected:
                        raise self.rejected[ticket]
                    if self.failure is not previous:
                        raise Unavailable(str(self.failure))
                    if self.queue[0] is ticket and self.state == 'unloaded':
                        if check_load is not None:
                            check_load()
                        self.load(target or self.current)
                    if self.queue[0] is ticket and self.state == 'ready':
                        if target and target != self.current:
                            if check_load is not None:
                                check_load()
                            self.load(target, automatic=True)
                        else:
                            # Pin the resident through preparation, FIFO waiting and every fair
                            # slice. Only the engine FIFO limits execution capacity: a second
                            # capacity gate here hides waiters and prevents runners yielding.
                            self.active += 1
                            break
                    if self._batch_candidate() is ticket:
                        self._time_left(queued_at)
                        for older in self.queue:
                            if older is ticket:
                                break
                            older.bypasses += 1
                        self.active += 1
                        break
                    poll = .1
                    if self.state == 'loading':
                        poll = min(poll, self._time_left(queued_at))
                    self.cv.wait(poll)
            finally:
                self.queue.remove(ticket)
                self.requested.pop(ticket)
                self.rejected.pop(ticket, None)
                entry = self.observed.pop(ticket, None)
                if entry is not None:
                    clocks = self.clocks(time.monotonic())
                    observation["switch_s"] = round(clocks[0] - entry[2][0], 3)
                    observation["load_s"] = round(clocks[1] - entry[2][1], 3)
                self.cv.notify_all()
        try:
            yield
        finally:
            with self.cv:
                self.active -= 1
                self.cv.notify_all()
