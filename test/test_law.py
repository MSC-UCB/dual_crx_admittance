import math

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from dual_crx_admittance.frames import se3_exp, se3_log
from dual_crx_admittance.law import (
    ACCELERATION_LIMIT, DEFAULT_DAMPING, DEFAULT_DEADBAND, DEFAULT_MASS, MAX_RATE, VELOCITY_LIMIT,
    LowPass, OscillationDetector, deadband, integrate, spring_force, validate_gains)

GAINS = validate_gains()


def run(offset, velocity, force, gains=GAINS, steps=500, dt=.01, axes=None):
    for _ in range(steps):
        offset, velocity = integrate(offset, velocity, force, gains, dt, axes=axes)
    return offset, velocity


@pytest.mark.parametrize('axis', range(6))
@pytest.mark.parametrize('sign', [-1, 1])
def test_continuous_deadband_per_axis(axis, sign):
    width = np.array(DEFAULT_DEADBAND)
    value = np.zeros(6)
    value[axis] = sign * width[axis]
    np.testing.assert_array_equal(deadband(value, width), np.zeros(6))
    value[axis] += sign * .01
    expected = np.zeros(6)
    expected[axis] = sign * .01
    np.testing.assert_allclose(deadband(value, width), expected, atol=1e-15)


def test_body_translation_uses_initial_rotation():
    initial = np.eye(4)
    initial[:3, :3] = Rotation.from_euler('z', 90, degrees=True).as_matrix()
    moved = initial @ se3_exp(np.array([.01, 0, 0, 0, 0, 0]))
    np.testing.assert_allclose(moved[:3, 3], [0, .01, 0], atol=1e-15)


@pytest.mark.parametrize('axis', range(6))
def test_single_axis_ignores_other_forces_and_residual_velocity(axis):
    mask = np.zeros(6, dtype=bool)
    mask[axis] = True
    offset, velocity = np.eye(4), np.full(6, .03)
    force = np.array([3., 6., 9., .3, .6, .9])
    for _ in range(100):
        offset, velocity = integrate(offset, velocity, force, GAINS, .01, axes=mask)
        np.testing.assert_array_equal(velocity[~mask], np.zeros(5))
    motion = se3_log(offset)
    assert abs(motion[axis]) > 1e-4
    np.testing.assert_allclose(motion[~mask], np.zeros(5), atol=1e-12)


@pytest.mark.parametrize('axis,input_value,steady', [(0, 10., .085), (3, .2, .14 / 30.)])
def test_hand_guiding_steady_speed_and_release_stays(axis, input_value, steady):
    raw = np.zeros(6)
    raw[axis] = input_value
    offset, velocity = run(np.eye(4), np.zeros(6), deadband(raw, DEFAULT_DEADBAND))
    assert velocity[axis] == pytest.approx(steady, abs=1e-6)
    offset, velocity = run(offset, velocity, np.zeros(6))
    assert np.max(np.abs(velocity)) < 1e-10
    assert not np.allclose(offset, np.eye(4))
    settled, _ = run(offset, velocity, np.zeros(6), steps=50)
    np.testing.assert_allclose(settled, offset, atol=1e-10)


def test_limits_hold_during_multi_axis_force_and_reversal():
    offset, velocity = np.eye(4), np.zeros(6)
    for index in range(300):
        old = velocity.copy()
        force = np.array([500., -300., 200., 5., -8., 9.]) * (1 if index < 150 else -1)
        offset, velocity = integrate(offset, velocity, force, GAINS, .01)
        assert np.all(np.abs(velocity) <= VELOCITY_LIMIT + 1e-12)
        assert np.all(np.abs(velocity - old) <= ACCELERATION_LIMIT * .01 + 1e-12)
        assert np.linalg.norm(velocity[:3]) <= .1 + 1e-12
        assert np.linalg.norm(velocity[3:]) <= .5 + 1e-12


@pytest.mark.parametrize('field,value', [('mass', 0.), ('mass', -1.), ('mass', math.nan), ('mass', math.inf),
                                         ('mass', 1e-9), ('damping', 0.), ('stiffness', -1.),
                                         ('spring_force_limit', 0.)])
def test_invalid_or_unstable_gains_rejected(field, value):
    values = dict(mass=list(DEFAULT_MASS), damping=list(DEFAULT_DAMPING),
                  stiffness=[0.] * 6, spring_force_limit=[12.] * 6)
    values[field][0] = value
    with pytest.raises(ValueError):
        validate_gains(**values)


def test_stiffness_budget():
    validate_gains(stiffness=[MAX_RATE**2 * 20.] + [0.] * 5)
    with pytest.raises(ValueError, match='budget'):
        validate_gains(stiffness=[MAX_RATE**2 * 20. * 1.1] + [0.] * 5)


def test_mass_changes_transient_and_damping_changes_steady_speed():
    force = deadband(np.array([5., 0., 0., 0., 0., 0.]), DEFAULT_DEADBAND)
    initial = []
    for mass_x in (20., 40.):
        gains = validate_gains(mass=[mass_x] + list(DEFAULT_MASS[1:]))
        initial.append(integrate(np.eye(4), np.zeros(6), force, gains, .01)[1][0])
    assert initial[0] == pytest.approx(2 * initial[1])
    for damping_x in (100., 200.):
        gains = validate_gains(damping=[damping_x] + list(DEFAULT_DAMPING[1:]))
        _, velocity = run(np.eye(4), np.zeros(6), force, gains)
        assert velocity[0] == pytest.approx(3.5 / damping_x)


def test_spring_returns_to_reference_after_release():
    gains = validate_gains(stiffness=[400.] * 3 + [10.] * 3, damping=[2 * math.sqrt(400. * 20.)] * 3 + [10.] * 3)
    offset, velocity = run(np.eye(4), np.zeros(6), np.array([6., 0., 0., 0., 0., 0.]), gains, steps=600)
    assert se3_log(offset)[0] == pytest.approx(6. / 400., rel=1e-3)     # e = F / K
    offset, velocity = run(offset, velocity, np.zeros(6), gains, steps=600)
    np.testing.assert_allclose(se3_log(offset), np.zeros(6), atol=1e-6)


def test_spring_force_saturates():
    gains = validate_gains(stiffness=[1000.] * 6, spring_force_limit=[12.] * 3 + [1.] * 3)
    offset = se3_exp([.05, -.002, 0., .5, 0., 0.])
    force = spring_force(offset, gains)
    assert force[0] == pytest.approx(12.) and force[3] == pytest.approx(1.)
    assert abs(force[1]) < 12.
    # Pushed far beyond the reference, the arm yields with at most F_sat resisting.
    pushed, _ = run(np.eye(4), np.zeros(6), np.array([20., 0., 0., 0., 0., 0.]),
                    validate_gains(stiffness=[1000.] * 3 + [0.] * 3, damping=[400.] * 3 + [10.] * 3),
                    steps=1000)
    assert se3_log(pushed)[0] > .1      # (20 - 12) N / 400 N s/m * 10 s, minus the ramp up


def test_lowpass_restarts_after_gap_and_step_settles_like_butterworth():
    lowpass = LowPass(6., .1)
    raw = np.array([10., 0., 0., 0., 0., 0.])
    lowpass(np.zeros(6), 0.)
    first = lowpass(raw, .01)
    assert 0 < first[0] < 10 * (1 - np.exp(-2 * np.pi * 6. * .01))      # slower start than first order
    np.testing.assert_allclose(lowpass(raw * 2, .5), raw * 2)           # gap: restart at the sample
    lowpass = LowPass(6., .1)
    lowpass(np.zeros(6), 0.)
    response = [lowpass(raw, .002 * (k + 1))[0] for k in range(500)]
    assert max(response) == pytest.approx(10.43, abs=.02)               # 4.3 % overshoot
    assert response[-1] == pytest.approx(10., abs=1e-3)


@pytest.mark.parametrize('frequency, gain', [(1., 1.), (6., .7071), (9.6, .364), (14., .181)])
def test_lowpass_gain_is_second_order_at_irregular_sample_times(frequency, gain):
    rng = np.random.default_rng(1)
    lowpass, t, peak = LowPass(6., .1), 0., 0.
    while t < 5.:
        t += .002 * rng.uniform(.5, 1.5)
        value = lowpass(np.full(6, np.sin(2 * np.pi * frequency * t)), t)[0]
        if t > 2.:
            peak = max(peak, abs(value))
    # Held samples (zero-order hold) lag by half an interval: slightly less than the ideal gain.
    assert peak == pytest.approx(gain, rel=.05)


JITTER = np.random.default_rng(3).uniform(-6., 6., 400)      # one new value every 8 ms


def feed_detector(signal, seconds=3., rate=500.):
    detector = OscillationDetector([3.] * 3 + [.375] * 3, 3., 15., 2., 24, .1)
    for k in range(int(seconds * rate)):
        t = k / rate
        hit = detector(signal(t), t)
        if hit:
            return t, hit
    return None, None


def test_oscillation_detector_finds_a_sustained_fast_oscillation():
    at, hit = feed_detector(lambda t: np.array([0., 9. * np.sin(2 * np.pi * 9.6 * t), 0., 0., 0., 0.]))
    assert at < 1.5 and hit[0] == 1 and hit[1] == pytest.approx(9.6, rel=.05)
    at, hit = feed_detector(lambda t: np.array([0., 0., 0., .8 * np.sin(2 * np.pi * 7. * t), 0., 0.]))
    assert at < 2. and hit[0] == 3


@pytest.mark.parametrize('signal', [
    lambda t: np.array([15. * (int(t / .5) % 2), 0., 0., 0., 0., 0.]),              # pushes every second
    lambda t: np.array([3. * np.sin(2 * np.pi * 10. * t), 0., 0., 0., 0., 0.]),     # ripple below threshold
    lambda t: np.array([20. * min(1., t / .4, max(0., (2.6 - t) / .2))              # firm push with the ±6 N
                        + JITTER[int(t / .008)], 0., 0., 0., 0., 0.]),              # jitter of the estimate
    lambda t: np.array([12. * np.sin(2 * np.pi * 2. * t), 0., 0., 0., 0., 0.]),     # shaking by hand
    lambda t: np.array([9. * np.sin(2 * np.pi * 9.6 * t) * (t < .4), 0., 0., 0., 0., 0.]),   # short burst
])
def test_oscillation_detector_ignores_pushes_ripple_and_bursts(signal):
    assert feed_detector(signal) == (None, None)


def test_ramp_scales_force_and_spring():
    gains = validate_gains()
    force = np.array([4., 0., 0., 0., 0., 0.])       # 0.2 m/s², below the limit
    _, full = integrate(np.eye(4), np.zeros(6), force, gains, .01)
    _, half = integrate(np.eye(4), np.zeros(6), force, gains, .01, ramp=.5)
    assert half[0] == pytest.approx(full[0] / 2)


def test_gains_blend():
    a, b = validate_gains(), validate_gains(mass=[40.] * 6, damping=[200.] * 6)
    mixed = a.blend(b, .25)
    np.testing.assert_allclose(mixed.mass[:3], [25.] * 3)
    assert not mixed.equals(a) and a.blend(b, 1.).equals(b)
