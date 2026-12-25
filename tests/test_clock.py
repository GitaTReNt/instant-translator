"""The real clock and the simulated one."""
import time

from livesubs.clock import MonotonicClock, SimClock


class FakeTimer:
    """Stands in for time.perf_counter: time passes only when the test says so."""

    def __init__(self, t):
        self.t = t

    def __call__(self):
        return self.t


def test_sim_clock_starts_at_zero_and_follows_its_timer():
    timer = FakeTimer(1234.5)
    clock = SimClock(timer)
    assert clock.now() == 0.0

    timer.t += 0.25  # code computed for a quarter of a second
    assert clock.now() == 0.25


def test_sim_clock_sleep_jumps_ahead_without_waiting(monkeypatch):
    waited = []
    monkeypatch.setattr(time, "sleep", waited.append)
    timer = FakeTimer(50.0)
    clock = SimClock(timer)

    clock.sleep(3600.0)
    assert clock.now() == 3600.0
    assert waited == []  # nobody waited out the hour

    timer.t += 0.5  # half a second of computing, then another jump
    clock.sleep(1.5)
    assert clock.now() == 3602.0
    assert waited == []


def test_sleeping_for_no_time_or_less_does_nothing(monkeypatch):
    timer = FakeTimer(7.0)
    sim = SimClock(timer)
    sim.sleep(0)
    sim.sleep(-2.5)  # a pipeline that is behind asks for this: nothing is skipped, and time does not run backwards
    assert sim.now() == 0.0

    slept = []
    monkeypatch.setattr(time, "sleep", slept.append)
    real = MonotonicClock()
    real.sleep(0)
    real.sleep(-2.5)  # time.sleep() would raise ValueError
    assert slept == []


def test_monotonic_clock_sleep_really_waits():
    clock = MonotonicClock()
    # perf_counter, not time.monotonic: on Windows before Python 3.13 the latter moves in steps of
    # 15.6 ms, so a 10 ms wait can read as none at all. The bound leaves a millisecond for the timer.
    began = time.perf_counter()
    clock.sleep(0.01)
    assert time.perf_counter() - began >= 0.009


def test_monotonic_clock_reads_time_monotonic(monkeypatch):
    monkeypatch.setattr(time, "monotonic", lambda: 4321.0)
    assert MonotonicClock().now() == 4321.0
