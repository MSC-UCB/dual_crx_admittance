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
        feed(arm, 0., q=HOME[side] if q is None else q)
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
