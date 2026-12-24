"""The two clocks a pipeline can run on."""
from __future__ import annotations

import time
from collections.abc import Callable


class MonotonicClock:
    """Real time: what the app runs on."""

    def now(self) -> float:
        return time.monotonic()

    def sleep(self, seconds: float) -> None:
        if seconds > 0:
            time.sleep(seconds)


class SimClock:
    """Time for replaying a recording faster than it was spoken.

    Runs at the speed of the real clock while code computes, and jumps
    forward instead of waiting when asked to sleep. Starts at 0.0. Correct as
    long as one thread does the work (Pipeline.run()).
    """

    def __init__(self, timer: Callable[[], float] = time.perf_counter) -> None:
        self._timer = timer
        self._offset = -timer()

    def now(self) -> float:
        return self._timer() + self._offset

    def sleep(self, seconds: float) -> None:
        if seconds > 0:
            self._offset += seconds
