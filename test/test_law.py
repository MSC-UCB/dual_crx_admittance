import math

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from dual_crx_admittance.frames import se3_exp, se3_log
from dual_crx_admittance.law import (
    DEFAULT_DAMPING, DEFAULT_DEADBAND, DEFAULT_LIMITS, DEFAULT_MASS, MAX_RATE,
    SPEED_NORM_LIMIT, VELOCITY_LIMIT, LowPass, OscillationDetector, deadband, integrate, spring_force,
    validate_gains, validate_limits)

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


SLOW = validate_limits([.05, .05, .02, .2, .2, .2], [.2, .2, .2, .5, .5, .5], .3, 1.)


@pytest.mark.parametrize('limits', [DEFAULT_LIMITS, SLOW])
def test_limits_hold_during_multi_axis_force_and_reversal(limits):
    offset, velocity = np.eye(4), np.zeros(6)
    peak = 0.
    for index in range(300):
        old = velocity.copy()
        force = np.array([500., -300., 200., 5., -8., 9.]) * (1 if index < 150 else -1)
        offset, velocity = integrate(offset, velocity, force, GAINS, .01, limits=limits)
        assert np.all(np.abs(velocity) <= limits.velocity + 1e-12)
        assert np.all(np.abs(velocity - old) <= limits.acceleration * .01 + 1e-12)
        speed = limits.speed_norm()
        assert np.linalg.norm(velocity[:3]) <= speed[0] + 1e-12
        assert np.linalg.norm(velocity[3:]) <= speed[1] + 1e-12
        peak = max(peak, np.linalg.norm(velocity[:3]))
    assert peak == pytest.approx(limits.speed_norm()[0])        # the cap is reached, not just respected


def test_default_limits():
    np.testing.assert_allclose(DEFAULT_LIMITS.velocity, VELOCITY_LIMIT)
    assert DEFAULT_LIMITS.speed_norm() == SPEED_NORM_LIMIT == (.25, .5)
    np.testing.assert_allclose(DEFAULT_LIMITS.acceleration[:3], [.5] * 3)


@pytest.mark.parametrize('kwargs,match', [
    (dict(velocity_limit=[.1] * 5), 'six finite'),
    (dict(velocity_limit=[0.] + [.1] * 5), 'positive'),
    (dict(acceleration_limit=[math.nan] * 6), 'six finite'),
    (dict(joint_velocity_limit=1.5), 'faults above'),
    (dict(joint_velocity_limit=math.nan), 'faults above'),
    (dict(joint_acceleration_limit=-1.), 'positive'),
    (dict(joint_acceleration_limit='a'), 'numbers')])
def test_invalid_limits_are_rejected(kwargs, match):
    with pytest.raises(ValueError, match=match):
        validate_limits(**kwargs)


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


# ----- joint law ---------------------------------------------------------------------
from dataclasses import replace  # noqa: E402

from dual_crx_admittance.law import (  # noqa: E402
    DEFAULT_REGULARIZATION, JOINT_VELOCITY_LIMIT, integrate_joint,
    singular_value)

# A well-conditioned, coupled Jacobian (twist = J·q̇), fixed for the linear tests.
COUPLED = np.eye(6) + .2 * np.random.default_rng(7).standard_normal((6, 6))


def run_joint(q, v, force, gains, jacobian, steps=500, dt=.01):
    """Linear kinematics: e = J·Δq."""
    for _ in range(steps):
        q, v = integrate_joint(q, v, force, gains, jacobian, jacobian @ q, dt)
    return q, v


def tiny(gains):
    return replace(gains, regularization=1e-6)


def test_joint_law_with_identity_jacobian_matches_the_cartesian_law():
    force = deadband(np.array([10., 0., 0., .2, 0., 0.]), DEFAULT_DEADBAND)
    _, cartesian = run(np.eye(4), np.zeros(6), force)
    _, joint = run_joint(np.zeros(6), np.zeros(6), force, tiny(GAINS), np.eye(6))
    np.testing.assert_allclose(joint, cartesian, rtol=1e-4, atol=1e-9)


def test_joint_law_steady_speed_is_the_weighted_least_squares_solution():
    force = np.array([3., -2., 4., .1, .05, -.1])
    _, velocity = run_joint(np.zeros(6), np.zeros(6), force, GAINS, COUPLED, steps=800)
    m0, d0, _, _ = GAINS.joint_terms()
    expected = np.linalg.solve(COUPLED.T @ np.diag(GAINS.damping) @ COUPLED + d0 * np.eye(6), COUPLED.T @ force)
    np.testing.assert_allclose(velocity, expected, rtol=1e-6, atol=1e-10)


def test_joint_law_release_stays_without_stiffness():
    q, v = run_joint(np.zeros(6), np.zeros(6), np.array([5., 0., 0., 0., 0., .2]), GAINS, COUPLED)
    q, v = run_joint(q, v, np.zeros(6), GAINS, COUPLED)
    assert np.max(np.abs(v)) < 1e-10 and np.linalg.norm(q) > .05
    settled, _ = run_joint(q, v, np.zeros(6), GAINS, COUPLED, steps=100)
    np.testing.assert_allclose(settled, q, atol=1e-10)


def test_joint_law_spring_offset_and_return():
    gains = validate_gains(stiffness=[400.] * 3 + [10.] * 3, damping=[2 * math.sqrt(400. * 20.)] * 3 + [12.] * 3)
    force = np.array([6., 0., -3., 0., .1, 0.])
    q, v = run_joint(np.zeros(6), np.zeros(6), force, gains, COUPLED, steps=3000)
    _, _, k_r, _ = gains.joint_terms()
    stiffness = COUPLED.T @ np.diag(gains.stiffness) @ COUPLED + gains.regularization * k_r * np.eye(6)
    np.testing.assert_allclose(q, np.linalg.solve(stiffness, COUPLED.T @ force), rtol=1e-4, atol=1e-9)
    q, v = run_joint(q, v, np.zeros(6), gains, COUPLED, steps=3000)
    np.testing.assert_allclose(q, np.zeros(6), atol=1e-6)


def test_joint_law_spring_saturates_and_yields():
    gains = validate_gains(stiffness=[1000.] * 3 + [0.] * 3, damping=[400.] * 3 + [10.] * 3)
    q, _ = run_joint(np.zeros(6), np.zeros(6), np.array([20., 0., 0., 0., 0., 0.]), gains, np.eye(6), steps=1000)
    assert q[0] > .1                                  # (20 - 12) N / 400 N s/m for ~10 s


def test_joint_law_rank_deficient_jacobian_is_finite_and_bounded():
    jacobian = COUPLED.copy()
    jacobian[:, 4] = 0.                               # joint 5 moves nothing
    q, v = run_joint(np.zeros(6), np.zeros(6), np.array([8., 8., 8., 1., 1., 1.]), GAINS, jacobian)
    assert np.isfinite(q).all() and abs(v[4]) < 1e-12 and abs(q[4]) < 1e-12
    assert np.max(np.abs(v)) <= JOINT_VELOCITY_LIMIT + 1e-12


def test_joint_law_is_stable_at_the_rate_limit():
    gains = validate_gains(damping=[MAX_RATE * 20.] * 3 + [MAX_RATE * 3.] * 3)
    force = np.array([30., 0., 0., 0., 0., 0.])
    previous, q, v = 0., np.zeros(6), np.zeros(6)
    for _ in range(200):
        q, v = integrate_joint(q, v, force, gains, COUPLED, COUPLED @ q, .01)
        speed = (COUPLED @ v)[0]
        assert speed >= previous - 1e-12            # monotonic rise, no ringing
        previous = speed


@pytest.mark.parametrize('limits', [DEFAULT_LIMITS, SLOW])
@pytest.mark.parametrize('scale', [1., .05])         # .05: small transmission -> joint limits bind
def test_joint_law_limits_hold(scale, limits):
    jacobian = scale * COUPLED
    q, v = np.zeros(6), np.zeros(6)
    h = .01
    for index in range(300):
        old = v.copy()
        force = np.array([500., -300., 200., 5., -8., 9.]) * (1 if index < 150 else -1)
        q, v = integrate_joint(q, v, force, GAINS, jacobian, jacobian @ q, h, limits=limits)
        twist, change = jacobian @ v, jacobian @ (v - old)
        assert np.all(np.abs(twist) <= limits.velocity + 1e-12)
        assert np.linalg.norm(twist[:3]) <= limits.speed_norm()[0] + 1e-12
        assert np.linalg.norm(twist[3:]) <= limits.speed_norm()[1] + 1e-12
        assert np.all(np.abs(v) <= limits.joint_velocity + 1e-12)
        assert np.all(np.abs(change) <= limits.acceleration * h + 1e-12)
        assert np.all(np.abs(v - old) <= limits.joint_acceleration * h + 1e-12)


def test_joint_law_ramp_scales_force():
    force = np.array([4., 0., 0., 0., 0., 0.])
    _, full = integrate_joint(np.zeros(6), np.zeros(6), force, GAINS, np.eye(6), np.zeros(6), .01)
    _, half = integrate_joint(np.zeros(6), np.zeros(6), force, GAINS, np.eye(6), np.zeros(6), .01, ramp=.5)
    np.testing.assert_allclose(half, full / 2)


@pytest.mark.parametrize('value', [0., .001, .6, math.nan, math.inf, 'a', None])
def test_regularization_validated(value):
    with pytest.raises(ValueError, match='joint_regularization'):
        validate_gains(regularization=value)


def test_regularization_default_blend_and_terms():
    assert GAINS.regularization == DEFAULT_REGULARIZATION
    other = validate_gains(regularization=.1)
    assert not GAINS.equals(other)
    assert GAINS.blend(other, .5).regularization == pytest.approx((DEFAULT_REGULARIZATION + .1) / 2)
    m0, d0, k_r, tau_r = validate_gains(stiffness=[0.] * 3 + [6.] * 3).joint_terms()
    eps = DEFAULT_REGULARIZATION
    assert (m0, d0, k_r, tau_r) == pytest.approx((eps * 3., eps * 30., 6., 1.))


def test_singular_value():
    assert singular_value(np.eye(6), GAINS) == pytest.approx(1.)
    jacobian = np.eye(6)
    jacobian[:, 5] = 0.
    assert singular_value(jacobian, GAINS) == pytest.approx(0., abs=1e-7)
    with pytest.raises(ValueError, match='6x6'):
        integrate_joint(np.zeros(6), np.zeros(6), np.zeros(6), GAINS, np.eye(5), np.zeros(6), .01)
