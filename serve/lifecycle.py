"""FIFO admission to the resident engine, including cancelled waiters.

The engine runs up to `capacity` requests at once (its sessions; one for an engine that takes one at a time). A
request takes one place, first come, first served. Whoever needs the engine to itself - a context reload, a shutdown
waiting for the requests in flight - takes the whole gate: acquire() / release() and `with gate:`. With a capacity of
one the two are the same thing, which is what the gate was before.
"""
from collections import deque
import threading
import time


class FifoGate:
    def __init__(self, capacity=1):
        self.condition = threading.Condition()
        self.pending = deque()
        self.capacity = max(1, int(capacity or 1))
        self.held = 0             # requests in flight
        self.exclusive = False    # the whole gate is one owner's

    @property
    def owned(self):
        return self.exclusive or self.held > 0

    def free_for(self, exclusive):
        return not self.exclusive and (self.held == 0 if exclusive else self.held < self.capacity)

    def waiter(self, exclusive=False):
        return Waiter(self, exclusive)

    def acquire(self, blocking=True, timeout=-1):
        """The whole gate: after the requests in flight, before the ones behind."""
        waiter = self.waiter(exclusive=True)
        try:
            return waiter.acquire(timeout=timeout if blocking else 0)
        finally:
            waiter.close()

    def release(self):
        """The whole gate back when one owner holds it, else one request's place."""
        with self.condition:
            if self.exclusive:
                self.exclusive = False
            elif self.held > 0:
                self.held -= 1
            else:
                raise RuntimeError('release of an unlocked FIFO gate')
            self.condition.notify_all()

    def locked(self):
        with self.condition:
            return self.owned

    def __enter__(self):
        self.acquire()
        return self

    def __exit__(self, *args):
        self.release()


class Waiter:
    def __init__(self, gate, exclusive=False):
        self.gate = gate
        self.exclusive = exclusive
        self.acquired = False
        self.closed = False
        with gate.condition:
            gate.pending.append(self)

    def acquire(self, timeout=-1):
        gate = self.gate
        deadline = None if timeout < 0 else time.monotonic() + timeout
        with gate.condition:
            while not self.closed:
                if gate.pending[0] is self and gate.free_for(self.exclusive):
                    gate.pending.popleft()
                    if self.exclusive:
                        gate.exclusive = True
                    else:
                        gate.held += 1
                    self.acquired = True
                    gate.condition.notify_all()   # (the next in line may have a place too)
                    return True
                remaining = None if deadline is None else deadline - time.monotonic()
                if remaining is not None and remaining <= 0:
                    return False
                gate.condition.wait(remaining)
        return False

    def close(self):
        with self.gate.condition:
            if not self.closed and not self.acquired:
                self.gate.pending.remove(self)
            self.closed = True
            self.gate.condition.notify_all()


class LockWaiter:
    """Adapter for a supplied lock, useful for lifecycle probes and tests."""
    def __init__(self, lock):
        self.acquire = lock.acquire

    def close(self):
        pass


def fifo_request(lock):
    return lock.waiter() if isinstance(lock, FifoGate) else LockWaiter(lock)
