import math

import numpy as np
import pytest
from geometry_msgs.msg import Transform, Twist
from trajectory_msgs.msg import MultiDOFJointTrajectoryPoint

from dual_crx_admittance.frames import se3_exp
from dual_crx_admittance.reference import make_pose_reference, parse_pose_reference

FRAMES = {'left': 'left_tcp', 'right': 'right_tcp'}
POSE = se3_exp([.4, .2, .6, .3, -.2, .1])


def test_round_trip_both_arms_with_velocity():
    twist = np.array([.01, -.02, .03, .1, .2, -.3])
    message = make_pose_reference({'left': POSE, 'right': POSE}, FRAMES, {'left': twist, 'right': -twist})
    parsed = parse_pose_reference(message, FRAMES)
    assert set(parsed) == {'left', 'right'}
    np.testing.assert_allclose(parsed['left'][0], POSE, atol=1e-12)
    np.testing.assert_allclose(parsed['right'][1], -twist)


def test_positions_only_has_no_twist():
    parsed = parse_pose_reference(make_pose_reference({'left': POSE}, FRAMES), {'left': 'left_tcp'})
    assert parsed['left'][1] is None


def broken(change):
    message = make_pose_reference({'left': POSE}, FRAMES, {'left': np.zeros(6)})
    change(message)
    return message


@pytest.mark.parametrize('change,match', [
    (lambda m: setattr(m.header, 'frame_id', 'base_link'), 'frame_id'),
    (lambda m: m.points.append(MultiDOFJointTrajectoryPoint()), 'exactly one point'),
    (lambda m: setattr(m, 'joint_names', ['left_fanuc_flange']), 'unknown control point'),
    (lambda m: setattr(m, 'joint_names', ['right_tcp']), 'unknown control point'),
    (lambda m: m.points[0].accelerations.append(Twist()), 'accelerations'),
    (lambda m: m.points[0].transforms.append(Transform()), 'transforms must match'),
    (lambda m: m.points[0].velocities.append(Twist()), 'velocities must'),
    (lambda m: setattr(m.points[0].transforms[0].translation, 'x', math.nan), 'finite'),
    (lambda m: setattr(m.points[0].transforms[0].rotation, 'w', 2.), 'unit length'),
    (lambda m: setattr(m.points[0].velocities[0].angular, 'z', math.inf), 'finite'),
])
def test_rejects_messages_outside_the_contract(change, match):
    # Only the left arm is active: right_tcp is unknown here.
    with pytest.raises(ValueError, match=match):
        parse_pose_reference(broken(change), {'left': 'left_tcp'})
