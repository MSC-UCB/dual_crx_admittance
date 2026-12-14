"""Arm state machine on the real URDF, with ideal tracking (feedback = last command)."""
import math

import numpy as np
import pytest
from conftest import HOME, assert_pose_close

from dual_crx_admittance.arm import (
    DEVIATION_HOLD_SEC, ENABLE_RAMP_SEC, FAULT, ArmAdmittance)
from dual_crx_admittance.frames import inverse, se3_exp, se3_log
from dual_crx_admittance.law import validate_gains

DT = .01


def flange_wrench(arm, control):
    """Flange wrench that equals `control` at the control point (inverse of wrench_at)."""
    rotation, r = arm.flange_rotation, arm.flange_offset
    force = rotation @ np.asarray(control[:3], float)
    return np.r_[force, rotation @ np.asarray(control[3:], float) + np.cross(r, force)]


@pytest.fixture
def make_arm(description):
    def make(side='left', q=None, **kwargs):
        arm = ArmAdmittance(side, **kwargs)
        arm.configure(description)
        arm.force_threshold = 20.
        for k in range(-50, 1):                  # 0.5 s at rest: enough for the tare at enable
            feed(arm, k * DT, q=HOME[side] if q is None else q)
        return arm
    return make


def feed(arm, now, q=None, control=(0.,) * 6):
    q = arm.command_q if q is None else q
    arm.feedback(q, np.zeros(6), now)
    arm.wrench(flange_wrench(arm, control), arm.flange_frame, now)


def step(arm, now, control=(0.,) * 6):
    feed(arm, now, control=control)
    candidate = arm.candidate(now)
    arm.commit(candidate)
    return candidate


def enabled(arm, now=0.):
    arm.enable(now)
    return step(arm, now)


def test_control_point_transform_from_urdf(make_arm, description):
    from dual_crx_control.robot.kinematics import CRXKinematics
    arm = make_arm()
    flange = CRXKinematics(description, 'left_fanuc_flange').fk(HOME['left'])
    expected = inverse(flange) @ arm.model.fk(HOME['left'])
    np.testing.assert_allclose(arm.flange_rotation, expected[:3, :3], atol=1e-9)
    np.testing.assert_allclose(arm.flange_offset, expected[:3, 3], atol=1e-9)
    assert np.linalg.norm(arm.flange_offset) > .01


def test_control_frame_must_be_below_the_flange(description):
    with pytest.raises(ValueError):
        ArmAdmittance('left', control_frame='right_tcp').configure(description)


def test_free_mode_first_target_is_the_measured_joints(make_arm):
    arm = make_arm()
    arm.enable(0.)
    candidate = arm.candidate(0.)
    assert arm.mode == 'free' and arm.state == 'Enabling'
    np.testing.assert_array_equal(candidate.q, HOME['left'])
    np.testing.assert_array_equal(candidate.qdot, np.zeros(6))


@pytest.mark.parametrize('axis', range(3))
def test_push_moves_along_the_control_points_own_axis(make_arm, axis):
    arm = make_arm()
    start = arm.actual_pose.copy()
    enabled(arm)
    control = np.zeros(6)
    control[axis] = 10.
    for k in range(1, 101):
        step(arm, k * DT, control)
    motion = se3_log(inverse(start) @ arm.command_pose)
    assert motion[axis] > .02                       # ~0.085 m/s after the ramp
    assert np.max(np.abs(np.delete(motion, axis))) < 1e-9
    assert arm.state == 'Enabled'


def test_reference_mode_tracks_the_reference_exactly(make_arm):
    arm = make_arm()
    reference = arm.actual_pose.copy()
    arm.reference(reference, None, 0.)
    enabled(arm)
    assert arm.mode == 'reference'
    for k in range(1, 31):
        now = k * DT
        reference = reference @ se3_exp([0., 0., .001, 0., .002, 0.])
        arm.reference(reference, None, now)
        candidate = step(arm, now)
        assert candidate.qdot is None               # positions-only reference -> positions only
        assert_pose_close(arm.model.fk(candidate.q), reference, 1e-5, 1e-5)


def test_reference_velocity_becomes_joint_velocity(make_arm):
    arm = make_arm()
    reference = arm.actual_pose.copy()
    twist = np.array([.02, -.01, .015, .05, -.03, .02])     # world axes
    arm.reference(reference, twist, 0.)
    enabled(arm)
    for k in range(1, 6):
        now = k * DT
        arm.reference(reference, twist, now)
        candidate = step(arm, now)
        np.testing.assert_allclose(arm.model.jacobian(candidate.q) @ candidate.qdot, twist, atol=1e-4)


def test_enable_refused_when_the_reference_is_far(make_arm):
    arm = make_arm()
    arm.reference(arm.actual_pose @ se3_exp([.01, 0., 0., 0., 0., 0.]), None, 0.)
    with pytest.raises(ValueError, match='Move the reference'):
        arm.enable(0.)
    assert not arm.active


def test_small_reference_mismatch_is_absorbed_without_a_jump(make_arm):
    arm = make_arm()
    arm.reference(arm.actual_pose @ se3_exp([.003, 0., 0., 0., 0., 0.]), None, 0.)
    enabled(arm)
    candidate = step(arm, DT)
    assert_pose_close(arm.model.fk(candidate.q), arm.actual_pose, 1e-6, 1e-6)


def test_reference_jump_faults(make_arm):
    arm = make_arm()
    reference = arm.actual_pose.copy()
    arm.reference(reference, None, 0.)
    enabled(arm)
    arm.reference(reference @ se3_exp([.02, 0., 0., 0., 0., 0.]), None, DT)
    assert arm.state == FAULT and 'jumped' in arm.error


def test_stale_reference_holds_the_last_pose(make_arm):
    arm = make_arm()
    reference = arm.actual_pose.copy()
    twist = np.array([.01, 0., 0., 0., 0., 0.])
    arm.reference(reference, twist, 0.)
    enabled(arm)
    for k in range(1, 11):                           # 100 ms without a new reference
        held = step(arm, k * DT)
    assert any('stale' in w for w in arm.warnings(.1))
    np.testing.assert_allclose(held.qdot, np.zeros(6), atol=1e-12)
    assert_pose_close(arm.model.fk(held.q), reference)


def test_free_mode_ignores_a_late_reference(make_arm):
    arm = make_arm()
    start = arm.actual_pose.copy()
    enabled(arm)
    arm.reference(start @ se3_exp([.003, 0., 0., 0., 0., 0.]), None, DT)
    candidate = step(arm, DT)
    assert any('ignored' in w for w in arm.warnings(DT))
    assert_pose_close(arm.model.fk(candidate.q), start)


def test_spring_pulls_back_to_the_anchor(make_arm):
    arm = make_arm()
    arm.apply_gains(validate_gains(stiffness=[300.] * 3 + [5.] * 3, damping=[160.] * 3 + [10.] * 3))
    start = arm.actual_pose.copy()
    enabled(arm)
    for k in range(1, 301):
        step(arm, k * DT, (8., 0., 0., 0., 0., 0.))
    pushed = se3_log(inverse(start) @ arm.command_pose)[0]
    assert pushed == pytest.approx((8. - 1.5) / 300., rel=.01)    # (F - deadband) / K
    for k in range(301, 601):
        step(arm, k * DT)
    assert abs(se3_log(inverse(start) @ arm.command_pose)[0]) < 1e-4


def test_output_velocity_matches_the_position_steps(make_arm):
    """q̇ comes from the Cartesian twist, not differences, yet agrees with the command steps."""
    arm = make_arm()
    enabled(arm)
    qs, qdots = [], []
    for k in range(1, 121):
        now = k * DT
        force = 8. * math.sin(math.pi * now / 1.2)
        candidate = step(arm, now, (force, .6 * force, 0., 0., 0., .02 * force))
        qs.append(candidate.q)
        qdots.append(candidate.qdot)
    differences = np.diff(qs, axis=0) / DT
    error = np.max(np.abs(differences - np.array(qdots[1:])))
    assert error < .01 * np.max(np.abs(qdots))


def test_joint_limit_wall_holds_without_fault(make_arm):
    arm = make_arm()
    lower, upper = arm.limits['left']
    upper = upper.copy()
    upper[0] = HOME['left'][0] + math.radians(1.3)          # only 0.3° left before the 1° margin
    arm.limits = {'left': (lower, upper)}
    enabled(arm)
    # Wrench whose admittance twist (F/D, τ/D) is the J1 column: it turns J1 up.
    column, rotation = arm.model.jacobian(arm.command_q)[:, 0], arm.command_pose[:3, :3]
    push = .15 * np.r_[100. * rotation.T @ column[:3], 10. * rotation.T @ column[3:]]
    for k in range(1, 81):
        candidate = step(arm, k * DT, push)
    assert arm.active and candidate.wall and 'left_J1' in candidate.wall
    assert arm.command_q[0] <= upper[0] - math.radians(1.) + 1e-9
    assert not np.any(arm.velocity)
    for k in range(81, 161):                                # pushing back leaves the wall
        candidate = step(arm, k * DT, -push)
    assert arm.active and not candidate.wall
    assert arm.command_q[0] < HOME['left'][0]


def test_deviation_from_the_interpolator_faults(make_arm):
    arm = make_arm()
    enabled(arm)
    step(arm, DT)
    q = arm.command_q.copy()
    arm.interpolator_command(q + math.radians(1.), .02)
    arm.interpolator_command(q + math.radians(1.), .2)
    assert arm.active
    far = q.copy()
    far[2] += math.radians(3.)
    arm.interpolator_command(far, .02)
    arm.interpolator_command(far, .02 + DEVIATION_HOLD_SEC)
    assert arm.state == FAULT and 'J3' in arm.error


def test_wrong_frame_timeouts_and_bad_feedback_fault(make_arm):
    arm = make_arm()
    enabled(arm)
    arm.wrench((0.,) * 6, 'left_tcp', DT)
    assert arm.state == FAULT and 'frame' in arm.error
    arm = make_arm()
    enabled(arm)
    arm.wrench((0.,) * 6, arm.flange_frame, .2)
    assert arm.state == FAULT and 'timeout' in arm.error
    arm = make_arm()
    enabled(arm)
    arm.feedback([math.nan] * 6, None, DT)
    assert arm.state == FAULT


def test_enable_needs_rest_and_an_axis(make_arm):
    arm = make_arm()
    arm.feedback(HOME['left'], np.full(6, .05), 0.)
    with pytest.raises(ValueError, match='stationary'):
        arm.enable(0.)
    arm.feedback(HOME['left'], np.zeros(6), 0.)
    arm.select_axes(np.zeros(6, dtype=bool))
    with pytest.raises(ValueError, match='axis'):
        arm.enable(0.)


def test_axis_change_disables_and_masks_motion(make_arm):
    arm = make_arm()
    enabled(arm)
    arm.select_axes(np.array([True, False, False, False, False, False]))
    assert arm.state == 'Disabled' and arm.command_q is None
    start = arm.actual_pose.copy()
    enabled(arm, .01)
    for k in range(2, 60):
        step(arm, k * DT, (6., 6., 6., .3, .3, .3))
    motion = se3_log(inverse(start) @ arm.command_pose)
    assert motion[0] > .005 and np.max(np.abs(motion[1:])) < 1e-6


def test_gains_change_smoothly_while_enabled(make_arm):
    arm = make_arm()
    enabled(arm)
    target = validate_gains(mass=[40.] * 3 + [2.] * 3, damping=[200.] * 3 + [20.] * 3)
    arm.apply_gains(target)
    candidate = step(arm, DT)
    assert np.all(candidate.gains.mass[:3] > 20.) and np.all(candidate.gains.mass[:3] < 40.)
    for k in range(2, 300):
        step(arm, k * DT)
    np.testing.assert_allclose(arm.gains.mass, target.mass, rtol=1e-3)


def test_ramp_reaches_enabled(make_arm):
    arm = make_arm()
    enabled(arm)
    steps = int(round(ENABLE_RAMP_SEC / DT))
    for k in range(1, steps):
        step(arm, k * DT)
    assert arm.state == 'Enabling'
    step(arm, steps * DT)
    assert arm.state == 'Enabled'


def test_force_warning_near_the_limiter(make_arm):
    arm = make_arm()
    arm.wrench((16., 0., 0., 0., 0., 0.), arm.flange_frame, 0.)
    assert any('collision limiter' in w for w in arm.warnings(0.))


def test_force_oscillation_faults_an_enabled_arm_only(make_arm):
    wave = lambda t: [0., 9. * np.sin(2 * np.pi * 9.6 * t), 0., 0., 0., 0.]
    idle = make_arm('left')
    for k in range(1000):                        # 2 s at 500 Hz while disabled: no fault
        idle.wrench(wave(.002 * k), idle.flange_frame, .002 * k)
    assert idle.state == 'Disabled' and not idle.error
    arm = make_arm('left')
    enabled(arm)
    now = 0.
    for k in range(1, 1000):
        now = .002 * k
        arm.wrench(wave(now), arm.flange_frame, now)
        if k % 5 == 0:
            arm.feedback(HOME['left'], np.zeros(6), now)
        if not arm.active:
            break
    assert arm.state == 'Fault' and 'force oscillation: flange Fy at about 10 Hz' in arm.error
    assert now < 1.5


# ----- joint law ---------------------------------------------------------------------
from dual_crx_admittance.arm import ENABLE_JOINT_REFERENCE_TOLERANCE, JOINT_REFERENCE_MAX_STEP  # noqa: E402
from dual_crx_admittance.law import JOINT_VELOCITY_LIMIT  # noqa: E402


def near_wrist_singularity(degrees=-2.):
    q = HOME['left'].copy()
    q[4] = math.radians(degrees)
    return q


def test_unknown_law_rejected():
    with pytest.raises(ValueError, match='law'):
        ArmAdmittance('left', law='impedance')


def test_joint_law_first_target_is_the_measured_joints(make_arm):
    arm = make_arm(law='joint')
    candidate = enabled(arm)
    assert arm.mode == 'free' and arm.law == 'joint'
    np.testing.assert_array_equal(candidate.q, HOME['left'])
    np.testing.assert_array_equal(candidate.qdot, np.zeros(6))
    np.testing.assert_array_equal(candidate.delta_q, np.zeros(6))


def test_joint_law_without_force_sends_the_reference_exactly(make_arm):
    arm = make_arm(law='joint')
    enabled(arm)
    for k in range(1, 101):
        candidate = step(arm, k * DT)
        np.testing.assert_array_equal(candidate.q, HOME['left'])     # no IK, no drift
    assert arm.state == 'Enabled'


@pytest.mark.parametrize('axis', range(6))
def test_joint_law_push_moves_along_the_control_points_own_axis(make_arm, axis):
    arm = make_arm(law='joint')
    start = arm.actual_pose.copy()
    enabled(arm)
    control = np.zeros(6)
    control[axis] = 10. if axis < 3 else .5
    for k in range(1, 101):
        step(arm, k * DT, control)
    motion = se3_log(inverse(start) @ arm.command_pose)
    assert motion[axis] > (.02 if axis < 3 else .006)     # 0.085 m/s; (0.5 - 0.06) / 30 rad/s
    # Off-axis motion: the regularization (ε) and the Jacobian change within the push.
    assert np.max(np.abs(np.delete(motion, axis))) < .1 * motion[axis]


def test_joint_law_follows_the_cartesian_law_at_home(make_arm):
    paths = {}
    for law in ('cartesian', 'joint'):
        arm = make_arm(law=law)
        enabled(arm)
        paths[law] = np.array([step(arm, k * DT, (8., 0., 4., 0., .3, 0.)).pose[:3, 3] for k in range(1, 151)])
    travel = np.linalg.norm(paths['cartesian'][-1] - paths['cartesian'][0])
    assert np.max(np.linalg.norm(paths['joint'] - paths['cartesian'], axis=1)) < .1 * travel


def test_joint_law_velocity_matches_the_position_steps(make_arm):
    arm = make_arm(law='joint')
    enabled(arm)
    previous = arm.command_q.copy()
    for k in range(1, 121):
        force = 8. * math.sin(math.pi * k * DT / 1.2)
        candidate = step(arm, k * DT, (force, .6 * force, 0., 0., 0., .02 * force))
        np.testing.assert_allclose((candidate.q - previous) / DT, candidate.qdot, atol=1e-9)
        previous = candidate.q.copy()


def test_joint_law_spring_pulls_back(make_arm):
    arm = make_arm(law='joint')
    arm.apply_gains(validate_gains(stiffness=[300.] * 3 + [5.] * 3, damping=[160.] * 3 + [10.] * 3))
    start = arm.actual_pose.copy()
    enabled(arm)
    for k in range(1, 301):
        step(arm, k * DT, (8., 0., 0., 0., 0., 0.))
    assert se3_log(inverse(start) @ arm.command_pose)[0] == pytest.approx((8. - 1.5) / 300., rel=.05)
    for k in range(301, 1001):
        step(arm, k * DT)
    assert np.max(np.abs(arm.command_q - HOME['left'])) < 1e-4


def test_joint_law_near_the_wrist_singularity_stays_bounded(description):
    from dual_crx_admittance.sim_joint import weakest_push
    q = near_wrist_singularity()
    result = weakest_push(description, 'joint', validate_gains(), q)
    assert result['alive'] and result['qdot_peak'] <= JOINT_VELOCITY_LIMIT + 1e-9
    cartesian = weakest_push(description, 'cartesian', validate_gains(), q)
    assert not cartesian['alive']                 # the IK path faults on the same push


def test_joint_law_warns_near_a_singularity(make_arm):
    arm = make_arm(law='joint', q=near_wrist_singularity())
    enabled(arm)
    step(arm, DT)
    assert arm.sigma_min < .05
    assert any('singularity' in w for w in arm.warnings(DT))
    arm = make_arm(law='joint')
    enabled(arm)
    step(arm, DT)
    assert not any('singularity' in w for w in arm.warnings(DT))


def test_joint_law_needs_all_axes(make_arm):
    arm = make_arm(law='joint')
    arm.select_axes(np.array([True] * 5 + [False]))
    with pytest.raises(ValueError, match='six axes'):
        arm.enable(0.)


def test_joint_law_wall_holds_without_fault(make_arm):
    arm = make_arm(law='joint')
    lower, upper = arm.limits['left']
    upper = upper.copy()
    upper[0] = HOME['left'][0] + math.radians(1.3)
    arm.limits = {'left': (lower, upper)}
    enabled(arm)
    column, rotation = arm.model.jacobian(arm.command_q)[:, 0], arm.command_pose[:3, :3]
    push = .15 * np.r_[100. * rotation.T @ column[:3], 30. * rotation.T @ column[3:]]
    for k in range(1, 81):
        candidate = step(arm, k * DT, push)
    assert arm.active and candidate.wall and 'left_J1' in candidate.wall
    assert arm.command_q[0] <= upper[0] - math.radians(1.) + 1e-9
    assert not np.any(arm.delta_qdot)
    for k in range(81, 161):
        candidate = step(arm, k * DT, -push)
    assert arm.active and not candidate.wall and arm.command_q[0] < HOME['left'][0]


def test_joint_law_gains_and_regularization_blend(make_arm):
    arm = make_arm(law='joint')
    enabled(arm)
    arm.apply_gains(validate_gains(regularization=.2))
    candidate = step(arm, DT)
    assert validate_gains().regularization < candidate.gains.regularization < .2
    for k in range(2, 300):
        step(arm, k * DT)
    assert arm.gains.regularization == pytest.approx(.2, rel=1e-3)


# Joint reference -------------------------------------------------------------------
def test_joint_reference_is_followed_exactly(make_arm):
    arm = make_arm(law='joint')
    reference = HOME['left'].copy()
    arm.joint_reference(reference, None, 0.)
    enabled(arm)
    assert arm.mode == 'reference'
    for k in range(1, 31):
        reference = reference + np.radians([.1, -.05, .05, .1, .1, -.1])
        arm.joint_reference(reference, None, k * DT)
        candidate = step(arm, k * DT)
        assert candidate.qdot is None                  # positions-only reference
        np.testing.assert_allclose(candidate.q, reference, atol=1e-15)


def test_joint_reference_velocity_is_passed_on(make_arm):
    arm = make_arm(law='joint')
    rate = np.array([.05, -.02, .03, .1, -.1, .05])
    arm.joint_reference(HOME['left'], rate, 0.)
    enabled(arm)
    for k in range(1, 6):
        arm.joint_reference(HOME['left'] + rate * k * DT, rate, k * DT)
        candidate = step(arm, k * DT)
        np.testing.assert_allclose(candidate.qdot, rate, atol=1e-15)


def test_joint_reference_enable_tolerance_and_absorption(make_arm):
    arm = make_arm(law='joint')
    far = HOME['left'].copy()
    far[2] += ENABLE_JOINT_REFERENCE_TOLERANCE * 1.5
    arm.joint_reference(far, None, 0.)
    with pytest.raises(ValueError, match='Move the reference'):
        arm.enable(0.)
    near = HOME['left'].copy()
    near[2] += ENABLE_JOINT_REFERENCE_TOLERANCE * .5
    arm.joint_reference(near, None, 0.)
    enabled(arm)
    arm.joint_reference(near, None, DT)
    candidate = step(arm, DT)
    np.testing.assert_allclose(candidate.q, HOME['left'], atol=1e-12)     # no jump


def test_joint_reference_jump_faults(make_arm):
    arm = make_arm(law='joint')
    arm.joint_reference(HOME['left'], None, 0.)
    enabled(arm)
    jumped = HOME['left'].copy()
    jumped[3] += JOINT_REFERENCE_MAX_STEP * 1.2
    arm.joint_reference(jumped, None, DT)
    assert arm.state == FAULT and 'J4' in arm.error


def test_stale_joint_reference_holds_the_last_joints(make_arm):
    arm = make_arm(law='joint')
    rate = np.full(6, .02)
    arm.joint_reference(HOME['left'], rate, 0.)
    enabled(arm)
    for k in range(1, 11):
        held = step(arm, k * DT)
    assert any('stale' in w for w in arm.warnings(.1))
    np.testing.assert_array_equal(held.qdot, np.zeros(6))
    np.testing.assert_allclose(held.q, HOME['left'], atol=1e-15)


def test_reference_of_the_other_kind_is_ignored_with_a_warning(make_arm):
    joint = make_arm(law='joint')
    joint.reference(joint.actual_pose, None, 0.)
    enabled(joint)
    assert joint.mode == 'free' and any('pose reference ignored' in w for w in joint.warnings(0.))
    cartesian = make_arm()
    cartesian.joint_reference(HOME['left'], None, 0.)
    enabled(cartesian)
    assert cartesian.mode == 'free' and any('joint reference ignored' in w for w in cartesian.warnings(0.))


def test_joint_oscillation_thresholds_follow_the_pose(make_arm, description):
    from dual_crx_control.robot.kinematics import CRXKinematics
    from dual_crx_admittance.arm import OSCILLATION_THRESHOLD, control_jacobian
    flange = CRXKinematics(description, 'left_fanuc_flange')
    arm = make_arm(law='joint')
    for degrees in ([0., 30., -30., 0., 60., 0.], [-10., 37., -21., 14., 59., -7.], [0., 10., -20., 0., 2., 0.]):
        q = np.radians(degrees)
        arm.feedback(q, np.zeros(6), 1.)
        jacobian = control_jacobian(flange.jacobian(q), flange.fk(q))   # τ = Jᵀ W at the flange
        mapped = np.max(np.abs(jacobian.T) * np.array(OSCILLATION_THRESHOLD), axis=1)
        np.testing.assert_allclose(arm.oscillation.threshold, mapped, rtol=1e-9)
    np.testing.assert_allclose(make_arm().oscillation.threshold, OSCILLATION_THRESHOLD)   # cartesian: flange


def test_joint_law_watches_joint_torque(make_arm):
    arm = make_arm(law='joint')
    wrench = flange_wrench(arm, (1., -2., 3., .1, -.2, .3))
    from dual_crx_admittance.arm import control_jacobian
    expected = control_jacobian(arm.model.jacobian(HOME['left']), arm.model.fk(HOME['left'])).T @ (
        1., -2., 3., .1, -.2, .3)
    np.testing.assert_allclose(arm.wrench_to_torque @ wrench, expected, atol=1e-9)


def oscillate(arm, wave, q, seconds=2.):
    now = 0.
    for k in range(1, int(seconds / .002)):
        now = .002 * k
        if k % 5 == 0:
            arm.feedback(q, np.zeros(6), now)
        arm.wrench(wave(now), arm.flange_frame, now)
        if not arm.active:
            break
    return now


def test_joint_law_oscillation_faults_on_joint_torque(make_arm):
    arm = make_arm(law='joint')
    enabled(arm)
    now = oscillate(arm, lambda t: [0., 9. * np.sin(2 * np.pi * 9.6 * t), 0., 0., 0., 0.], HOME['left'])
    assert arm.state == 'Fault' and 'force oscillation: J' in arm.error and 'torque at about 10 Hz' in arm.error
    assert now < 1.5


def test_joint_law_ignores_the_singular_amplification(make_arm):
    """Near the wrist singularity a small joint-torque ripple shows up as a large flange torque."""
    q = near_wrist_singularity(2.)
    arm = make_arm(law='joint', q=q)
    to_torque = arm.wrench_to_torque
    _, _, vt = np.linalg.svd(to_torque.T)        # weakest joint direction ↔ largest flange response
    ripple = .1 * vt[-1]                         # 0.1 N·m in joint space, below every joint threshold
    flange = np.linalg.solve(to_torque, ripple)  # what a J⁻ᵀ force estimate reports
    assert np.max(np.abs(flange[3:])) > 1.       # far beyond the 0.375 N·m flange threshold
    wave = lambda t: flange * np.sin(2 * np.pi * 8. * t)
    enabled(arm)
    oscillate(arm, wave, q)
    assert arm.active, arm.error
    cartesian = make_arm(q=q)
    enabled(cartesian)
    oscillate(cartesian, wave, q)
    assert cartesian.state == 'Fault' and 'flange T' in cartesian.error


# ----- tare at enable ------------------------------------------------------------------
def rest(arm, control, start, count=51, q=None):
    if q is None:
        q = HOME[arm.side] if arm.command_q is None else arm.command_q
    for k in range(count):
        feed(arm, start + k * DT, q=q, control=control)
    return start + (count - 1) * DT


@pytest.mark.parametrize('law', ['cartesian', 'joint'])
def test_tare_removes_a_resting_bias(make_arm, law):
    bias = (3., -2., 2.5, .3, -.25, .35)           # well outside it: the arm would drift
    drifting = make_arm(law=law, tare=False)
    arm = make_arm(law=law)
    for a in (drifting, arm):
        now = rest(a, bias, .01, q=HOME['left'])
        a.enable(now)
        for k in range(1, 200):
            step(a, now + k * DT, control=bias)
    assert np.max(np.abs(arm.command_q - HOME['left'])) < 1e-8
    assert np.max(np.abs(drifting.command_q - HOME['left'])) > 1e-3
    np.testing.assert_allclose(arm.tare_control(), bias, atol=1e-9)
    np.testing.assert_allclose(arm.snapshot(2.)['tare'], bias, atol=1e-6)
    assert arm.snapshot(2.)['tare_on_enable'] and drifting.snapshot(2.)['tare'] is None


def test_tare_is_a_joint_torque_offset(make_arm):
    """Tared at one pose, the bias follows a constant joint-torque offset to another pose."""
    arm = make_arm(law='joint')
    offset = np.array([.4, -.6, .3, .05, -.04, .03])         # N·m per joint
    flange_at = lambda q: np.linalg.solve(arm.wrench_to_torque, offset)

    def rest_raw(q, start):
        for k in range(51):
            arm.feedback(q, np.zeros(6), start + k * DT)
            arm.wrench(flange_at(q), arm.flange_frame, start + k * DT)
        return start + 50 * DT
    now = rest_raw(HOME['left'], .01)
    arm.enable(now)
    arm.stop()
    other = HOME['left'] + np.radians([10., -8., 12., 20., 25., -15.])
    rest_raw(other, now + DT)
    np.testing.assert_allclose(arm.tare_flange, flange_at(other), atol=1e-9)
    control, _ = arm.measure()
    np.testing.assert_allclose(control, 0., atol=1e-6)


def test_tare_refuses_a_held_arm(make_arm):
    arm = make_arm()
    now = rest(arm, (6., 0., 0., 0., 0., 0.), .01)
    with pytest.raises(ValueError, match='tare limit'):
        arm.enable(now)
    assert arm.state == 'Disabled'
    now = rest(arm, (0., 0., 0., 0., 1.2, 0.), now + DT)
    with pytest.raises(ValueError, match='tare limit'):
        arm.enable(now)
    now = rest(arm, (4., 0., 0., 0., .8, 0.), now + DT)
    arm.enable(now)                                 # inside the limit: tared
    np.testing.assert_allclose(arm.tare_control(), (4., 0., 0., 0., .8, 0.), atol=1e-9)


def test_tare_near_a_singularity_keeps_the_previous_one(make_arm):
    arm = make_arm(law='joint')
    now = rest(arm, (1., 0., 0., 0., .1, 0.), .01)
    arm.enable(now)                                  # normal pose: tared
    arm.stop()
    tare = arm.tare_torque.copy()
    q = near_wrist_singularity(2.)
    now = rest(arm, (0., 0., 0., 0., 3., 0.), now + DT, q=q)   # amplified, far above the limit
    arm.enable(now)                                  # not refused, not re-tared
    assert arm.active
    np.testing.assert_allclose(arm.tare_torque, tare)
    assert any('kept the previous tare' in w for w in arm.warnings(now))
    fresh = make_arm(law='joint', q=q)
    fresh.enable(.0)
    assert fresh.tare_torque is None and any('no tare yet' in w for w in fresh.warnings(0.))


def test_tare_refuses_an_unsteady_wrench_and_too_few_samples(make_arm):
    arm = make_arm()
    for k in range(51):
        feed(arm, .01 + k * DT, q=HOME['left'], control=(1.5 * (-1) ** k, 0., 0., 0., 0., 0.))
    with pytest.raises(ValueError, match='not steady'):
        arm.enable(.01 + 50 * DT)
    fresh = make_arm()
    fresh.recent.clear()
    feed(fresh, 1., q=HOME['left'])
    with pytest.raises(ValueError, match='not enough wrench samples'):
        fresh.enable(1.)


def test_tare_off_keeps_the_raw_wrench(make_arm):
    arm = make_arm(tare=False)
    now = rest(arm, (3., 0., 0., 0., 0., 0.), .01)
    arm.enable(now)
    feed(arm, now + DT, control=(3., 0., 0., 0., 0., 0.))
    assert arm.tare_control() is None and not arm.snapshot(now)['tare_on_enable']
    control, _ = arm.measure()
    assert control[0] == pytest.approx(3., abs=1e-6)
