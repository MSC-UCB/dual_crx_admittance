"""CycleClock: cycle times locked to the controller's force updates."""
import numpy as np
import pytest

from dual_crx_admittance.cycle_clock import JUMP_COUNT, CycleClock

P = .008


def run(clock, arrivals):
    return [t for t in (clock.update(a) for a in arrivals) if t is not None]


def grid_arrivals(count, phase=.0019, start=10.):
    """Controller updates every 8 ms (0.3 ms jitter, 50 ppm slow), received on the next 2 ms
    publish tick (+0.1 ms transport). Near a tick this gives 6/8/10 ms intervals, as on hardware."""
    jitter = np.random.default_rng(0).normal(0., 3e-4, count)
    updates = start + phase + np.arange(count) * P * (1 + 5e-5) + jitter
    return np.ceil(updates / .002) * .002 + 1e-4


def test_grid_jitter_does_not_reach_the_cycle_times():
    arrivals = grid_arrivals(3000)
    assert {round(d * 1e3) for d in np.diff(arrivals)} >= {6, 8, 10}
    stamps = np.array(run(CycleClock(P), arrivals))
    assert len(stamps) == len(arrivals)
    assert np.max(np.abs(np.diff(stamps[50:]) - P)) < 5e-4
    assert np.max(np.abs(stamps - arrivals)[50:]) < 2.5e-3


def test_missed_update_gives_a_double_step():
    arrivals = list(10. + np.arange(10) * P)
    del arrivals[5]
    stamps = run(CycleClock(P), arrivals)
    assert np.diff(stamps).round(4).tolist() == [P] * 4 + [2 * P] + [P] * 3


def test_value_for_a_cycle_already_run_is_skipped():
    clock = CycleClock(P)
    assert clock.update(10.) == 10.
    assert clock.update(10. + .003) is None


def test_phase_jump_realigns_after_a_few_updates():
    clock = CycleClock(P)
    before = run(clock, 10. + np.arange(20) * P)
    shifted = 10. + 20 * P + .0035 + np.arange(10) * P
    after = run(clock, shifted)
    assert clock.realigned == 1
    assert after[JUMP_COUNT - 1] == pytest.approx(shifted[JUMP_COUNT - 1])
    assert np.diff(before + after).min() > 0


def test_overdue_runs_cycles_without_new_values():
    clock = CycleClock(P)
    assert clock.overdue(10.) is None
    clock.update(10.)
    assert clock.overdue(10. + 1.4 * P) is None
    assert clock.overdue(10. + 1.5 * P) == pytest.approx(10. + P)
    assert clock.overdue(10. + 2.4 * P) is None
    assert clock.overdue(10. + 4.6 * P) == pytest.approx(10. + 4 * P)       # missed cycles merge


def test_warns_when_the_force_rate_differs_from_the_control_rate():
    clock = CycleClock(.01)
    run(clock, 10. + np.arange(40) * P)
    assert '8.0 ms' in clock.warning()
    matched = CycleClock(P)
    run(matched, grid_arrivals(40))
    assert matched.warning() == '' and matched.update_interval() == pytest.approx(P, abs=2.1e-3)
