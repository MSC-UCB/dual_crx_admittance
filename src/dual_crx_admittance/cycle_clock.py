"""One arm's control cycle, locked to the controller's force updates (no ROS).

The controller updates its force estimate every 8 ms; the broadcaster republishes it at
500 Hz, so a new value arrives on a 2 ms grid, 6, 8 or 10 ms after the previous one
(hardware 2026-12-13), and the two arms have unrelated phases.

update() turns each arrival of a new value into a cycle time on a smooth grid: n whole
periods after the last cycle, pulled towards the arrival by PHASE_GAIN. Targets stamped
with these times are due at the same spacing as the integration steps, so the 2 ms
arrival jitter never reaches the interpolator. An arrival more than JUMP_SEC off the
grid JUMP_COUNT times in a row realigns the grid to it (the phase moved).

overdue() runs a cycle without a new value half a period after it was expected
(identical consecutive values, a dropped update, a constant test wrench).
"""
from collections import deque
import math

PHASE_GAIN = .1
JUMP_SEC = .0025          # beyond the ±2 ms arrival grid jitter
JUMP_COUNT = 3
MISMATCH = .1             # update interval this far from the period: warn
INTERVALS = 32


class CycleClock:
    def __init__(self, period):
        if not math.isfinite(period) or period <= 0:
            raise ValueError('cycle period must be positive')
        self.period = float(period)
        self.phase = None                     # time of the last cycle (monotonic)
        self.jumps = self.realigned = 0
        self.last_arrival = None
        self.intervals = deque(maxlen=INTERVALS)

    def update(self, arrival):
        """Cycle time for a new value arriving at `arrival`; None if its cycle already ran."""
        if self.last_arrival is not None:
            self.intervals.append(arrival - self.last_arrival)
        self.last_arrival = arrival
        if self.phase is None:
            self.phase = arrival
            return arrival
        n = round((arrival - self.phase) / self.period)
        if n <= 0:
            return None
        error = arrival - (self.phase + n * self.period)
        if abs(error) > JUMP_SEC:
            self.jumps += 1
            if self.jumps >= JUMP_COUNT:
                self.jumps, self.realigned = 0, self.realigned + 1
                self.phase = arrival
                return arrival
            error = 0.
        else:
            self.jumps = 0
        self.phase += n * self.period + PHASE_GAIN * error
        return self.phase

    def overdue(self, now):
        """Cycle time of a cycle whose value is half a period late; None otherwise."""
        if self.phase is None:
            return None
        n = math.floor((now - self.phase) / self.period - .5)
        if n < 1:
            return None
        self.phase += n * self.period
        return self.phase

    def update_interval(self):
        """Median interval between new values over the last INTERVALS arrivals (None before)."""
        if len(self.intervals) < INTERVALS // 2:
            return None
        return float(sorted(self.intervals)[len(self.intervals) // 2])

    def warning(self):
        interval = self.update_interval()
        if interval is None or abs(interval - self.period) <= MISMATCH * self.period:
            return ''
        return (f'force updates every {interval * 1e3:.1f} ms but control_rate_hz expects '
                f'{self.period * 1e3:.1f} ms; set control_rate_hz (and input_rate_hz) to the force rate')
