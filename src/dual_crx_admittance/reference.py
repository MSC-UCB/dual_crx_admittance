"""Parse the references: Cartesian pose (MultiDOFJointTrajectory) and joints (JointTrajectory).

One message per control period, both arms in one message when both move.

Pose reference (cartesian law):
- header.frame_id == 'world'; header.stamp = send time (informational).
- joint_names: the control-point link of each arm (e.g. left_tcp, right_tcp).
- exactly one point; transforms required (control-point pose in world);
  velocities optional (linear velocity of the control-point origin and angular
  velocity, world axes; exact derivatives of the upstream trajectory);
  accelerations must be empty.

Joint reference (joint law): the /crx5ia/joint_targets contract without
accelerations; see parse_joint_reference.
"""
import numpy as np
from scipy.spatial.transform import Rotation

REFERENCE_FRAME = 'world'
QUATERNION_NORM_TOLERANCE = 1e-3


def _vector(v):
    return np.array([v.x, v.y, v.z], dtype=float)


def parse_pose_reference(message, control_frames):
    """Return {side: (pose 4x4, world twist [v; w] or None)}.

    control_frames: {side: control-point link} of the active arms.
    Raises ValueError for anything outside the contract.
    """
    if message.header.frame_id != REFERENCE_FRAME:
        raise ValueError(f'header.frame_id must be {REFERENCE_FRAME!r}, got {message.header.frame_id!r}')
    if len(message.points) != 1:
        raise ValueError(f'expected exactly one point, got {len(message.points)}')
    names = list(message.joint_names)
    sides = {frame: side for side, frame in control_frames.items()}
    if not names or len(set(names)) != len(names):
        raise ValueError('joint_names must list one or two distinct control points')
    unknown = [n for n in names if n not in sides]
    if unknown:
        raise ValueError(f'unknown control point(s) {unknown}; expected {sorted(sides)}')
    point = message.points[0]
    if len(point.transforms) != len(names):
        raise ValueError('transforms must match joint_names')
    if len(point.velocities) not in (0, len(names)):
        raise ValueError('velocities must be empty or match joint_names')
    if len(point.accelerations):
        raise ValueError('accelerations are not supported')
    result = {}
    for index, name in enumerate(names):
        transform = point.transforms[index]
        translation = _vector(transform.translation)
        q = transform.rotation
        quaternion = np.array([q.x, q.y, q.z, q.w], dtype=float)
        if not np.isfinite(translation).all() or not np.isfinite(quaternion).all():
            raise ValueError(f'{name}: transform must be finite')
        if abs(np.linalg.norm(quaternion) - 1.) > QUATERNION_NORM_TOLERANCE:
            raise ValueError(f'{name}: rotation quaternion must be unit length')
        pose = np.eye(4)
        pose[:3, :3] = Rotation.from_quat(quaternion / np.linalg.norm(quaternion)).as_matrix()
        pose[:3, 3] = translation
        twist = None
        if point.velocities:
            velocity = point.velocities[index]
            twist = np.concatenate((_vector(velocity.linear), _vector(velocity.angular)))
            if not np.isfinite(twist).all():
                raise ValueError(f'{name}: velocity must be finite')
        result[sides[name]] = (pose, twist)
    return result


def make_pose_reference(poses, control_frames, twists=None, stamp=None):
    """Build a reference message: poses/twists are {side: 4x4 / [v; w] world}. For senders and tests."""
    from geometry_msgs.msg import Transform, Twist
    from trajectory_msgs.msg import MultiDOFJointTrajectory, MultiDOFJointTrajectoryPoint
    message = MultiDOFJointTrajectory()
    message.header.frame_id = REFERENCE_FRAME
    if stamp is not None:
        message.header.stamp = stamp
    point = MultiDOFJointTrajectoryPoint()
    for side, pose in poses.items():
        message.joint_names.append(control_frames[side])
        transform = Transform()
        transform.translation.x, transform.translation.y, transform.translation.z = map(float, pose[:3, 3])
        x, y, z, w = Rotation.from_matrix(pose[:3, :3]).as_quat()
        transform.rotation.x, transform.rotation.y, transform.rotation.z, transform.rotation.w = map(float, (x, y, z, w))
        point.transforms.append(transform)
        if twists is not None:
            twist, value = Twist(), np.asarray(twists[side], dtype=float)
            twist.linear.x, twist.linear.y, twist.linear.z = map(float, value[:3])
            twist.angular.x, twist.angular.y, twist.angular.z = map(float, value[3:])
            point.velocities.append(twist)
    message.points.append(point)
    return message


def parse_joint_reference(message, active_arms):
    """Joint reference (trajectory_msgs/JointTrajectory) -> {side: (q, q̇ or None)}.

    Same contract as dual_crx_control's /crx5ia/joint_targets: exactly one point;
    joint_names hold complete J1..J6 of one or both active arms (any order);
    positions required; velocities optional (exact derivatives of the upstream
    trajectory); accelerations and effort empty. Raises ValueError otherwise.
    """
    from dual_crx_control.robot.joint_config import JOINT_NAMES
    if len(message.points) != 1:
        raise ValueError(f'expected exactly one point, got {len(message.points)}')
    names = list(message.joint_names)
    if len(set(names)) != len(names):
        raise ValueError('joint_names must be unique')
    arms = tuple(s for s in active_arms if set(JOINT_NAMES[s]).issubset(names))
    if not arms or set(names) != {n for s in arms for n in JOINT_NAMES[s]}:
        raise ValueError(f'joint_names must be complete J1..J6 of {list(active_arms)} (one or both)')
    point = message.points[0]
    if len(point.accelerations) or len(point.effort):
        raise ValueError('accelerations and effort are not supported')

    def ordered(values, label):
        if len(values) != len(names):
            raise ValueError(f'{label} must match joint_names')
        values = np.asarray(values, dtype=float)
        if not np.isfinite(values).all():
            raise ValueError(f'{label} must be finite')
        by_name = dict(zip(names, values))
        return {s: np.array([by_name[n] for n in JOINT_NAMES[s]]) for s in arms}

    positions = ordered(point.positions, 'positions')
    velocities = ordered(point.velocities, 'velocities') if len(point.velocities) else None
    return {s: (positions[s], None if velocities is None else velocities[s]) for s in arms}


def make_joint_reference(positions, velocities=None, stamp=None):
    """Build a joint reference: positions/velocities are {side: six values}. For senders and tests."""
    from dual_crx_control.robot.joint_config import JOINT_NAMES
    from trajectory_msgs.msg import JointTrajectory, JointTrajectoryPoint
    message, point = JointTrajectory(), JointTrajectoryPoint()
    if stamp is not None:
        message.header.stamp = stamp
    for side, q in positions.items():
        message.joint_names.extend(JOINT_NAMES[side])
        point.positions.extend(float(v) for v in q)
        if velocities is not None:
            point.velocities.extend(float(v) for v in velocities[side])
    message.points.append(point)
    return message
