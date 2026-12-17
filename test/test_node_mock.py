"""Opt-in end-to-end test against the dual_crx_control mock stack (ADMITTANCE_ROS_MOCK=1).

Starts dual_arm.launch.py (mock, Ruckig, input_rate_hz 125, collision limiter on) with the
limiter's wrench remapped to synthetic test topics, and runs the admittance node in-process
on the same topics. The synthetic wrench is published every 2 ms and changes value every
8 ms, the two arms 4 ms apart, like the controller's force estimate. Never run on a real
robot's domain.
"""
from contextlib import contextmanager
import os
import signal
import subprocess
import time

import numpy as np
import pytest
import rclpy
from geometry_msgs.msg import WrenchStamped
from rclpy.executors import SingleThreadedExecutor
from rclpy.node import Node
from rclpy.parameter import Parameter
from std_srvs.srv import SetBool
from trajectory_msgs.msg import JointTrajectory

from dual_crx_control.robot.joint_config import JOINT_NAMES, JOINT_TARGETS_TOPIC, SIDES, arm_topic

from dual_crx_admittance.arm import TARE_WINDOW_SEC
from dual_crx_admittance.frames import inverse, se3_log
from dual_crx_admittance.node import (
    DEFAULT_CONTROL_RATE_HZ, JOINT_REFERENCE_TOPIC, REFERENCE_TOPIC, AdmittanceNode, admittance_topic)
from dual_crx_admittance.reference import make_joint_reference, make_pose_reference

pytestmark = pytest.mark.skipif(os.environ.get('ADMITTANCE_ROS_MOCK') != '1',
                                reason='opt-in mock stack test (ADMITTANCE_ROS_MOCK=1)')
DOMAIN = 193
WRENCH = '/admittance_test/{}/wrench'
UPDATE_SEC, PUBLISH_SEC = 1. / DEFAULT_CONTROL_RATE_HZ, .002
PHASE = {'left': 0., 'right': .004}


@contextmanager
def stack(tmp_path):
    wrapper = tmp_path / 'admittance_test.launch.py'
    wrapper.write_text('''
from launch import LaunchDescription
from launch.actions import GroupAction, IncludeLaunchDescription
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch_ros.actions import SetRemap
from ament_index_python.packages import get_package_share_directory

def generate_launch_description():
    remaps = [SetRemap(src=f'collision_force_limiter:/crx5ia/{side}/force_torque_sensor_broadcaster/wrench',
                       dst=f'/admittance_test/{side}/wrench') for side in ('left', 'right')]
    include = IncludeLaunchDescription(PythonLaunchDescriptionSource(
        get_package_share_directory('dual_crx_control') + '/launch/dual_arm.launch.py'))
    return LaunchDescription([GroupAction([*remaps, include])])
''')
    log_path = tmp_path / 'stack.log'
    environment = dict(os.environ, ROS_DOMAIN_ID=str(DOMAIN), ROS_AUTOMATIC_DISCOVERY_RANGE='LOCALHOST')
    with log_path.open('w') as log:
        process = subprocess.Popen(['ros2', 'launch', str(wrapper), 'mock:=true', 'rviz:=false',
                                    f'input_rate_hz:={DEFAULT_CONTROL_RATE_HZ}'],
                                   env=environment, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
    rclpy.init(domain_id=DOMAIN)
    try:
        yield process, log_path
    finally:
        rclpy.shutdown()
        if process.poll() is None:
            process.send_signal(signal.SIGINT)
            try:
                process.wait(timeout=15.)
            except subprocess.TimeoutExpired:
                os.killpg(process.pid, signal.SIGKILL)
                process.wait(timeout=5.)


class Harness:
    """Admittance node in-process plus a probe: synthetic wrenches, references, services."""

    def __init__(self, process, log, parameters=None):
        self.process, self.log = process, log
        remaps = []
        for side in SIDES:
            remaps += ['-r', f'{arm_topic(side, "force_torque_sensor_broadcaster/wrench")}:={WRENCH.format(side)}']
        self.node = node = AdmittanceNode(
            cli_args=['--ros-args', *remaps], use_global_arguments=False,
            parameter_overrides=[Parameter(k, value=v) for k, v in (parameters or {}).items()])
        self.probe = probe = Node('admittance_mock_probe')
        self.executor = SingleThreadedExecutor()
        self.executor.add_node(node)
        self.executor.add_node(probe)
        self.targets = []
        probe.create_subscription(JointTrajectory, JOINT_TARGETS_TOPIC, self.targets.append, 100)
        self.wrench_publishers = {s: probe.create_publisher(WrenchStamped, WRENCH.format(s), 1) for s in SIDES}
        self.control = {s: np.zeros(6) for s in SIDES}       # wanted wrench at each control point
        self.values = {s: None for s in SIDES}               # flange wrench of the current update
        self.updates = {s: 0 for s in SIDES}
        self.started = time.monotonic()
        probe.create_timer(PUBLISH_SEC, self.publish_wrenches)
        self.clients = {s: probe.create_client(SetBool, admittance_topic(s, 'enable')) for s in SIDES}
        self.pose_publisher = probe.create_publisher(type(make_pose_reference({}, {})), REFERENCE_TOPIC, 10)
        self.joint_publisher = probe.create_publisher(JointTrajectory, JOINT_REFERENCE_TOPIC, 10)
        self.stream = {}            # left reference at 100 Hz: pose + twist, or q + qdot
        probe.create_timer(.01, self.publish_reference)

    def publish_wrenches(self):
        """Every 2 ms; a new value every 8 ms per arm (with a 1e-6 N dither so it always changes)."""
        for side, publisher in self.wrench_publishers.items():
            arm, message = self.node.arms[side], WrenchStamped()
            update = int((time.monotonic() - self.started - PHASE[side]) // UPDATE_SEC)
            if update != self.updates[side] or self.values[side] is None:
                self.updates[side] = update
                force = arm.flange_rotation @ self.control[side][:3] + np.array([1e-6 * (update % 2), 0., 0.])
                torque = arm.flange_rotation @ self.control[side][3:] + np.cross(arm.flange_offset, force)
                self.values[side] = (force, torque)
            force, torque = self.values[side]
            message.header.frame_id = arm.flange_frame
            message.wrench.force.x, message.wrench.force.y, message.wrench.force.z = map(float, force)
            message.wrench.torque.x, message.wrench.torque.y, message.wrench.torque.z = map(float, torque)
            publisher.publish(message)

    def publish_reference(self):
        if 'pose' in self.stream:
            frames = {'left': self.node.arms['left'].control_frame}
            self.pose_publisher.publish(make_pose_reference({'left': self.stream['pose']}, frames,
                                                            {'left': self.stream['twist']}))
        elif 'q' in self.stream:
            self.joint_publisher.publish(make_joint_reference({'left': self.stream['q']},
                                                              {'left': self.stream['qdot']}))

    def spin(self, duration):
        until = time.monotonic() + duration
        while time.monotonic() < until:
            self.executor.spin_once(timeout_sec=.002)

    def wait(self, predicate, timeout=30.):
        deadline = time.monotonic() + timeout
        while not predicate() and time.monotonic() < deadline:
            self.executor.spin_once(timeout_sec=.002)
        assert predicate(), (self.node.status(time.monotonic()), self.log.read_text()[-3000:])

    def call(self, side, value):
        future = self.clients[side].call_async(SetBool.Request(data=value))
        self.wait(future.done, 5.)
        return future.result()

    def settled(self):
        return all(a.joint_velocity is not None and np.max(np.abs(a.joint_velocity)) < .02
                   for a in self.node.arms.values())

    def rest(self):
        """Arms at rest and the tare window (0.5 s) free of the last push."""
        self.wait(self.settled)
        self.spin(TARE_WINDOW_SEC)

    def ready(self):
        node = self.node
        self.wait(lambda: not node.blocked() and all(not a.readiness(time.monotonic()) for a in node.arms.values())
                  and node.interpolator is not None and node.force_threshold == 20.)

    def push_both_along_z(self):
        """Hand guiding: push along each control point's own z; returns {side: motion}."""
        node, control = self.node, self.control
        start = {s: a.actual_pose.copy() for s, a in node.arms.items()}
        assert all(self.call(s, True).success for s in SIDES)
        self.wait(lambda: all(a.state == 'Enabled' for a in node.arms.values()))
        control['left'][2], control['right'][2] = 6., -6.
        self.spin(.8)
        control['left'][:], control['right'][:] = 0., 0.
        return {s: se3_log(inverse(start[s]) @ node.arms[s].actual_pose) for s in SIDES}

    def trip_limiter(self):
        self.control['right'][:3] = self.node.arms['right'].flange_rotation.T @ np.array([21., 0., 0.])
        self.wait(lambda: self.node.limiter_state == 'TRIPPED')
        assert all(not a.active for a in self.node.arms.values())
        assert self.process.poll() is None

    def close(self):
        self.executor.shutdown()
        self.node.shutdown()
        self.node.destroy_node()
        self.probe.destroy_node()


def test_mock_hand_guiding_reference_and_limiter(tmp_path):
    with stack(tmp_path) as (process, log):
        h = Harness(process, log, {'left.law': 'cartesian', 'right.law': 'cartesian'})
        node, targets = h.node, h.targets
        try:
            h.ready()
            assert node.interpolator['method'] == 'ruckig'
            assert node.interpolator['input_rate_hz'] == DEFAULT_CONTROL_RATE_HZ
            assert not targets
            motions = h.push_both_along_z()
            for side, sign in (('left', 1.), ('right', -1.)):
                motion = motions[side]
                assert sign * motion[2] > .01, motion
                assert np.max(np.abs(motion[[0, 1, 3, 4, 5]])) < .05 * abs(motion[2]), motion
            assert all(len(m.joint_names) == 6 for m in targets)                  # one arm per target
            assert {m.joint_names[0] for m in targets if m.points[0].velocities} == {'left_J1', 'right_J1'}
            status = node.status(time.monotonic())['arms']
            assert all(status[s]['force_update_ms'] == pytest.approx(8., abs=1.) for s in SIDES), status
            assert all(status[s]['cycle_realigned'] <= 1 for s in SIDES), status
            # Disable left: only right targets follow.
            assert h.call('left', False).success
            h.spin(.1)
            since = len(targets)
            h.spin(.1)
            assert targets[since:] and all(m.joint_names == JOINT_NAMES['right'] for m in targets[since:])
            assert h.call('right', False).success
            h.rest()
            # Reference mode on the left arm: follow a 2 cm, 2 cm/s move along world x.
            arm = node.arms['left']
            start_pose = arm.actual_pose.copy()
            h.stream.update(pose=start_pose.copy(), twist=np.zeros(6))
            h.spin(.05)
            assert h.call('left', True).message == 'enabled (reference)'
            began = time.monotonic()
            while (elapsed := time.monotonic() - began) < 1.:      # 2 cm/s along world x for 1 s
                pose = start_pose.copy()
                pose[0, 3] += .02 * elapsed
                h.stream.update(pose=pose, twist=np.array([.02, 0., 0., 0., 0., 0.]))
                h.executor.spin_once(timeout_sec=.002)
            final = start_pose.copy()
            final[0, 3] += .02
            h.stream.update(pose=final, twist=np.zeros(6))
            h.spin(.5)
            assert arm.active and arm.mode == 'reference', node.status(time.monotonic())['arms']['left']
            assert np.linalg.norm(arm.actual_pose[:3, 3] - final[:3, 3]) < .002
            # Collision limiter trip (> 20 N on a flange axis) stops both arms.
            h.trip_limiter()
        finally:
            h.close()


def test_mock_joint_law(tmp_path):
    """Joint law on both arms: hand guiding, joint reference following, limiter trip."""
    with stack(tmp_path) as (process, log):
        h = Harness(process, log, {'left.law': 'joint', 'right.law': 'joint'})
        node = h.node
        try:
            h.ready()
            motions = h.push_both_along_z()
            for side, sign in (('left', 1.), ('right', -1.)):
                motion = motions[side]
                assert sign * motion[2] > .01, motion
                assert np.max(np.abs(motion[[0, 1, 3, 4, 5]])) < .1 * abs(motion[2]), motion
            assert all(h.call(s, False).success for s in SIDES)
            h.rest()
            # Joint reference on the left arm: J1 +2° at 2°/s, with velocities.
            arm = node.arms['left']
            start = arm.q.copy()
            rate = np.radians([2., 0., 0., 0., 0., 0.])
            h.stream.update(q=start.copy(), qdot=np.zeros(6))
            h.spin(.05)
            assert h.call('left', True).message == 'enabled (reference)'
            began = time.monotonic()
            while (elapsed := time.monotonic() - began) < 1.:
                h.stream.update(q=start + rate * elapsed, qdot=rate)
                h.executor.spin_once(timeout_sec=.002)
            h.stream.update(q=start + rate, qdot=np.zeros(6))
            h.spin(.5)
            assert arm.active and arm.mode == 'reference', node.status(time.monotonic())['arms']['left']
            assert np.max(np.abs(arm.q - (start + rate))) < np.radians(.05)
            assert h.call('right', True).success
            h.spin(.6)
            h.trip_limiter()
        finally:
            h.close()
