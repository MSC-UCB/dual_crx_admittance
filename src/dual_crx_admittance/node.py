"""Admittance node: wrench + reference -> joint targets for dual_crx_control.

Interfaces (all absolute):
  in   /crx5ia/<side>/force_torque_sensor_broadcaster/wrench, /crx5ia/<side>/joint_states,
       /crx5ia/robot_description, /crx5ia/collision_force_limiter/state,
       /crx5ia/interpolated_joint_commands,
       /crx5ia/admittance/pose_reference (cartesian law), /crx5ia/admittance/joint_reference (joint law)
  out  /crx5ia/joint_targets (q, plus q̇ unless the reference has positions only)
       /crx5ia/admittance/state (JSON in std_msgs/String, latched)
       /crx5ia/admittance/<side>/wrench_filtered, /crx5ia/admittance/<side>/offset_twist
  srv  /crx5ia/admittance/<side>/enable (std_srvs/SetBool)
  par  <side>.mass/.damping/.stiffness/.spring_force_limit/.joint_regularization/.axes,
       <side>.velocity_limit/.acceleration_limit/.joint_velocity_limit/.joint_acceleration_limit
       (settable while running); <side>.law, <side>.control_frame, tare_on_enable (read-only)

Timing: each arm runs one control cycle per controller force update (every 8 ms), right
when the new wrench value arrives, and publishes its own target stamped with the
phase-locked cycle time (cycle_clock). A watchdog timer runs a cycle without new data
half a period late and does the slow housekeeping (chain checks, state).

One executor thread runs every callback, so service calls, parameter changes and the
control cycles never interleave.
"""
from functools import partial
import json
import math
import time

import numpy as np
import rclpy
from rclpy.clock import Clock, ClockType
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, QoSProfile, ReliabilityPolicy
from rclpy.time import Time
from rcl_interfaces.msg import ParameterDescriptor, ParameterType, SetParametersResult
from rcl_interfaces.srv import GetParameters
from geometry_msgs.msg import TwistStamped, WrenchStamped
from sensor_msgs.msg import JointState
from std_msgs.msg import String
from std_srvs.srv import SetBool
from trajectory_msgs.msg import JointTrajectory, MultiDOFJointTrajectory

from dual_crx_control.interpolation.client import JointTargetClient
from dual_crx_control.robot.joint_config import (
    INTERPOLATED_COMMANDS_TOPIC, INTERPOLATION_NODE, JOINT_NAMES, JOINT_TARGETS_TOPIC,
    LIMITER_STATE_TOPIC, ROBOT_DESCRIPTION_TOPIC, arm_topic, declare_active_arms,
    ordered_feedback)

from dual_crx_admittance.arm import CARTESIAN, FAULT, LAWS, ArmAdmittance
from dual_crx_admittance.cycle_clock import CycleClock
from dual_crx_admittance.law import (
    DEFAULT_DAMPING, DEFAULT_DEADBAND, DEFAULT_FILTER_HZ, DEFAULT_MASS, DEFAULT_REGULARIZATION,
    DEFAULT_LIMITS, DEFAULT_SPRING_FORCE_LIMIT, DEFAULT_STIFFNESS, DT_MAX_SEC, validate_gains, validate_limits)
from dual_crx_admittance.reference import parse_joint_reference, parse_pose_reference

NAMESPACE, NODE_NAME = '/crx5ia', 'admittance'
PREFIX = f'{NAMESPACE}/{NODE_NAME}'
REFERENCE_TOPIC = f'{PREFIX}/pose_reference'
JOINT_REFERENCE_TOPIC = f'{PREFIX}/joint_reference'
STATE_TOPIC = f'{PREFIX}/state'
LIMITER_NODE = f'{NAMESPACE}/collision_force_limiter'
GAIN_KEYS = ('mass', 'damping', 'stiffness', 'spring_force_limit')
GAIN_DEFAULTS = dict(mass=DEFAULT_MASS, damping=DEFAULT_DAMPING, stiffness=DEFAULT_STIFFNESS,
                     spring_force_limit=DEFAULT_SPRING_FORCE_LIMIT)
REGULARIZATION_KEY = 'joint_regularization'
LIMIT_DEFAULTS = dict(velocity_limit=DEFAULT_LIMITS.velocity.tolist(),
                      acceleration_limit=DEFAULT_LIMITS.acceleration.tolist(),
                      joint_velocity_limit=DEFAULT_LIMITS.joint_velocity,
                      joint_acceleration_limit=DEFAULT_LIMITS.joint_acceleration)
LIMIT_KEYS = tuple(LIMIT_DEFAULTS)
INTERPOLATOR_PARAMETERS = ('method', 'input_rate_hz', 'acceleration_limit_fraction',
                           'jerk_limit_fraction', 'ruckig_target_timeout')
GRAPH_CHECK_SEC, STATE_PERIOD_SEC, PARAMETER_TIMEOUT_SEC = .5, .1, 2.
INTERPOLATOR_LOST = 'interpolator missing or not ACTIVE'
WATCHDOG_SEC = .002
DEFAULT_CONTROL_RATE_HZ = 125.    # the controller's force (and Stream Motion) update rate
WRENCH_TRIGGER, FREE_RUN = 'wrench', 'free'


def admittance_topic(side, suffix):
    return f'{PREFIX}/{side}/{suffix}'


def parameter_value(value):
    """rcl_interfaces/ParameterValue -> Python value (None when not set)."""
    return {ParameterType.PARAMETER_BOOL: value.bool_value,
            ParameterType.PARAMETER_INTEGER: value.integer_value,
            ParameterType.PARAMETER_DOUBLE: value.double_value,
            ParameterType.PARAMETER_STRING: value.string_value}.get(value.type)


class AdmittanceNode(Node):
    def __init__(self, **kwargs):
        kwargs.setdefault('namespace', NAMESPACE)
        super().__init__(NODE_NAME, **kwargs)
        read_only = ParameterDescriptor(read_only=True)
        self.active_arms = declare_active_arms(self)
        self.control_rate = float(self.declare_parameter('control_rate_hz', DEFAULT_CONTROL_RATE_HZ, read_only).value)
        if not 1. / DT_MAX_SEC <= self.control_rate <= 500.:
            raise ValueError(f'control_rate_hz must be in [{1. / DT_MAX_SEC:g}, 500]')
        deadband = self.declare_parameter('deadband', list(DEFAULT_DEADBAND), read_only).value
        filter_hz = float(self.declare_parameter('filter_hz', DEFAULT_FILTER_HZ, read_only).value)
        self.record = bool(self.declare_parameter('record', False, read_only).value)
        self.tare_on_enable = bool(self.declare_parameter('tare_on_enable', True, read_only).value)
        self.arms = {}
        for side in self.active_arms:
            frame = self.declare_parameter(f'{side}.control_frame', f'{side}_tcp', read_only).value
            law = self.declare_parameter(f'{side}.law', CARTESIAN, read_only).value
            if law not in LAWS:
                raise ValueError(f'{side}.law must be one of {list(LAWS)}, got {law!r}')
            arm = ArmAdmittance(side, frame, deadband, filter_hz, 1. / self.control_rate, law, self.tare_on_enable)
            values = {key: self.declare_parameter(f'{side}.{key}', list(default)).value
                      for key, default in GAIN_DEFAULTS.items()}
            values['regularization'] = self.declare_parameter(
                f'{side}.{REGULARIZATION_KEY}', DEFAULT_REGULARIZATION).value
            arm.apply_gains(validate_gains(**values))
            arm.motion_limits = validate_limits(**{key: self.declare_parameter(f'{side}.{key}', default).value
                                                   for key, default in LIMIT_DEFAULTS.items()})
            arm.axes = self.axes_mask(self.declare_parameter(f'{side}.axes', [True] * 6).value)
            self.arms[side] = arm

        self.clocks = {side: CycleClock(1. / self.control_rate) for side in self.active_arms}
        self.target_clients = {side: JointTargetClient(self, arms=(side,)) for side in self.active_arms}
        self.limiter_state, self.description, self.model_error = '', '', ''
        self.chain_error, self.next_graph_check = 'waiting for control stack', 0.
        self.reference_error = ''
        self.interpolator, self.force_threshold = None, None
        self.pending = {}                 # parameter requests: name -> (future, sent_at)
        self.next_state_publish = 0.
        self.reported_fault = {}          # side -> fault reason already logged
        self.recorder = None
        if self.record:
            self.start_recorder(deadband, filter_hz)

        sensor = QoSProfile(depth=1, reliability=ReliabilityPolicy.BEST_EFFORT)
        latched = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL)
        self.wrench_publishers, self.twist_publishers = {}, {}
        for side in self.active_arms:
            self.create_subscription(JointState, arm_topic(side, 'joint_states'),
                                     partial(self.receive_feedback, side), sensor)
            self.create_subscription(WrenchStamped, arm_topic(side, 'force_torque_sensor_broadcaster/wrench'),
                                     partial(self.receive_wrench, side), sensor)
            self.create_service(SetBool, admittance_topic(side, 'enable'), partial(self.enable_service, side))
            self.wrench_publishers[side] = self.create_publisher(
                WrenchStamped, admittance_topic(side, 'wrench_filtered'), 10)
            self.twist_publishers[side] = self.create_publisher(
                TwistStamped, admittance_topic(side, 'offset_twist'), 10)
        self.create_subscription(String, ROBOT_DESCRIPTION_TOPIC, self.configure, latched)
        self.create_subscription(String, LIMITER_STATE_TOPIC, self.limiter, latched)
        self.create_subscription(JointState, INTERPOLATED_COMMANDS_TOPIC, self.receive_interpolated, 10)
        self.create_subscription(MultiDOFJointTrajectory, REFERENCE_TOPIC, self.receive_reference, 10)
        self.create_subscription(JointTrajectory, JOINT_REFERENCE_TOPIC, self.receive_joint_reference, 10)
        self.state_publisher = self.create_publisher(String, STATE_TOPIC, latched)
        self.parameter_clients = {
            'interpolator': self.create_client(GetParameters, f'{INTERPOLATION_NODE}/get_parameters'),
            'limiter': self.create_client(GetParameters, f'{LIMITER_NODE}/get_parameters')}
        self.add_on_set_parameters_callback(self.on_parameters)
        self.timer = self.create_timer(WATCHDOG_SEC, self.watchdog, clock=Clock(clock_type=ClockType.STEADY_TIME))
        self.get_logger().info(
            f'Admittance for {list(self.active_arms)} at {self.control_rate:g} Hz; laws '
            f'{ {s: a.law for s, a in self.arms.items()} }; control points '
            f'{ {s: a.control_frame for s, a in self.arms.items()} }. Enable with '
            f'{admittance_topic("<side>", "enable")}.')
        self.publish_state(time.monotonic())

    @staticmethod
    def axes_mask(values):
        mask = np.asarray(list(values))
        if mask.shape != (6,) or mask.dtype != np.bool_:
            raise ValueError('axes must contain six booleans')
        return mask

    def start_recorder(self, deadband, filter_hz):
        from dual_crx_admittance.recording import Recorder
        from dual_crx_admittance.runs import new_run_dir
        directory = new_run_dir('admittance')
        self.recorder = Recorder(directory, dict(
            active_arms=list(self.active_arms), control_rate_hz=self.control_rate, trigger=WRENCH_TRIGGER,
            deadband=list(deadband), filter_hz=filter_hz, tare_on_enable=self.tare_on_enable,
            laws={s: a.law for s, a in self.arms.items()},
            control_frames={s: a.control_frame for s, a in self.arms.items()},
            parameters={name: p.value for name, p in sorted(self.get_parameters_by_prefix('').items())}))
        self.create_timer(1., self.recorder.flush, clock=Clock(clock_type=ClockType.STEADY_TIME))
        self.get_logger().info(f'Recording to {directory}')

    # ----- inputs ----------------------------------------------------------
    def receive_wrench(self, side, message):
        arm = self.arms[side]
        if message.header.frame_id != arm.received_frame:
            self.get_logger().info(f'{side}: wrench frame {message.header.frame_id!r} '
                                   f'(expected {arm.flange_frame!r})')
        f, t = message.wrench.force, message.wrench.torque
        now = time.monotonic()
        if arm.wrench((f.x, f.y, f.z, t.x, t.y, t.z), message.header.frame_id, now):
            stamp = self.clocks[side].update(now)
            if stamp is not None:
                self.step(side, stamp, WRENCH_TRIGGER)

    def receive_feedback(self, side, message):
        arm, now = self.arms[side], time.monotonic()
        try:
            q = ordered_feedback(message, side)
            velocity = None
            if len(message.velocity) == len(message.name) and len(message.velocity):
                values = dict(zip(message.name, message.velocity))
                velocity = [values[n] for n in JOINT_NAMES[side]]
        except (ValueError, KeyError) as exc:
            arm.feedback_failed(f'joint feedback: {exc}')
            return
        arm.feedback(q, velocity, now)

    def receive_interpolated(self, message):
        if len(message.name) != len(message.position):
            return
        values, now = dict(zip(message.name, message.position)), time.monotonic()
        for side, arm in self.arms.items():
            if all(n in values for n in JOINT_NAMES[side]):
                arm.interpolator_command([values[n] for n in JOINT_NAMES[side]], now)

    def receive_reference(self, message):
        now = time.monotonic()
        try:
            parsed = parse_pose_reference(message, {s: a.control_frame for s, a in self.arms.items()})
        except ValueError as exc:
            self.reference_error = f'reference rejected: {exc}'
            self.get_logger().warning(self.reference_error, throttle_duration_sec=2.)
            return
        self.reference_error = ''
        for side, (pose, twist) in parsed.items():
            self.arms[side].reference(pose, twist, now)

    def receive_joint_reference(self, message):
        now = time.monotonic()
        try:
            parsed = parse_joint_reference(message, self.active_arms)
        except ValueError as exc:
            self.reference_error = f'joint reference rejected: {exc}'
            self.get_logger().warning(self.reference_error, throttle_duration_sec=2.)
            return
        self.reference_error = ''
        for side, (q, qdot) in parsed.items():
            self.arms[side].joint_reference(q, qdot, now)

    def configure(self, message):
        if self.model_error or message.data == self.description:
            return
        try:
            if self.description:
                raise ValueError('robot description changed; restart the admittance node')
            for arm in self.arms.values():
                arm.configure(message.data)
            self.description = message.data
        except Exception as exc:  # any URDF/KDL problem disables the node for good
            self.model_error = f'robot description: {exc}'
            for arm in self.arms.values():
                arm.stop(self.model_error, fault=True)
            self.get_logger().error(self.model_error)

    def limiter(self, message):
        self.limiter_state = message.data
        if self.limiter_state != 'ARMED':
            for arm in self.arms.values():
                if arm.active:
                    arm.stop(f'collision limiter: {self.limiter_state}', fault=True)

    # ----- parameters --------------------------------------------------------
    def on_parameters(self, parameters):
        updates = {}
        for parameter in parameters:
            side, _, key = parameter.name.partition('.')
            if side in self.arms and (key in GAIN_KEYS or key in LIMIT_KEYS or key in ('axes', REGULARIZATION_KEY)):
                updates.setdefault(side, {})[key] = parameter.value
        accepted = {}
        try:
            for side, values in updates.items():
                arm = self.arms[side]
                gains = None
                if any(key in GAIN_KEYS or key == REGULARIZATION_KEY for key in values):
                    current = dict(zip(GAIN_KEYS, arm.target_gains.as_tuple()))
                    current.update({k: v for k, v in values.items() if k in GAIN_KEYS})
                    current['regularization'] = values.get(REGULARIZATION_KEY, arm.target_gains.regularization)
                    gains = validate_gains(**current)
                    self.check_spring_limit(gains)
                limits = None
                if any(key in LIMIT_KEYS for key in values):
                    current = arm.motion_limits
                    limits = validate_limits(**{
                        'velocity_limit': values.get('velocity_limit', current.velocity),
                        'acceleration_limit': values.get('acceleration_limit', current.acceleration),
                        'joint_velocity_limit': values.get('joint_velocity_limit', current.joint_velocity),
                        'joint_acceleration_limit': values.get('joint_acceleration_limit', current.joint_acceleration)})
                axes = self.axes_mask(values['axes']) if 'axes' in values else None
                accepted[side] = (gains, limits, axes)
        except (ValueError, TypeError) as exc:
            return SetParametersResult(successful=False, reason=f'{side}: {exc}')
        for side, (gains, limits, axes) in accepted.items():
            arm = self.arms[side]
            if gains is not None:
                arm.apply_gains(gains)
                self.get_logger().info(f'{side}: accepted M={gains.mass.tolist()} D={gains.damping.tolist()} '
                                       f'K={gains.stiffness.tolist()} F_sat={gains.spring_force_limit.tolist()} '
                                       f'eps={gains.regularization:g}')
            if limits is not None:
                arm.motion_limits = limits        # takes effect from the next cycle
                self.get_logger().info(
                    f'{side}: accepted velocity_limit={limits.velocity.tolist()} '
                    f'acceleration_limit={limits.acceleration.tolist()} joint_velocity_limit={limits.joint_velocity:g} '
                    f'joint_acceleration_limit={limits.joint_acceleration:g}')
            if axes is not None and not np.array_equal(axes, arm.axes):
                arm.select_axes(axes)
                self.get_logger().info(f'{side}: axes {axes.tolist()}; arm disabled, enable again')
        if self.recorder is not None:
            self.recorder.parameters(time.monotonic(), {p.name: p.value for p in parameters})
        return SetParametersResult(successful=True)

    def check_spring_limit(self, gains):
        if self.force_threshold is not None and np.any(gains.spring_force_limit[:3] >= self.force_threshold):
            raise ValueError(f'spring_force_limit must stay below the collision limiter threshold '
                             f'({self.force_threshold:g} N)')

    def request_parameters(self, now):
        """Read the interpolator's and limiter's (read-only) parameters once per connection."""
        wanted = {'interpolator': (self.interpolator is None, INTERPOLATOR_PARAMETERS),
                  'limiter': (self.force_threshold is None, ('collision_force_threshold_n',))}
        for key, (needed, names) in wanted.items():
            pending = self.pending.get(key)
            if pending is not None:
                future, sent = pending
                if future.done():
                    del self.pending[key]
                    try:
                        self.store_parameters(key, dict(zip(names, map(parameter_value, future.result().values))))
                    except Exception as exc:
                        self.get_logger().warning(f'{key} parameters: {exc}', throttle_duration_sec=5.)
                elif now - sent > PARAMETER_TIMEOUT_SEC:
                    self.parameter_clients[key].remove_pending_request(future)
                    del self.pending[key]
            elif needed and self.parameter_clients[key].service_is_ready():
                future = self.parameter_clients[key].call_async(GetParameters.Request(names=list(names)))
                self.pending[key] = (future, now)

    def store_parameters(self, key, values):
        if key == 'limiter':
            threshold = values['collision_force_threshold_n']
            if threshold is None or not threshold > 0:
                raise ValueError('collision_force_threshold_n missing')
            self.force_threshold = float(threshold)
            for arm in self.arms.values():
                arm.force_threshold = self.force_threshold
            return
        if values['method'] is None or values['input_rate_hz'] is None:
            raise ValueError('interpolator method/input_rate_hz missing')
        self.interpolator = values
        if values['method'] == 'ruckig':
            for arm in self.arms.values():
                arm.set_interpolator(values['acceleration_limit_fraction'], values['jerk_limit_fraction'],
                                     values['ruckig_target_timeout'])

    # ----- control -----------------------------------------------------------
    def check_chain(self, now):
        if not all(client.available() for client in self.target_clients.values()):
            self.interpolator_lost()
            return
        self.request_parameters(now)
        info = self.interpolator
        spring = [s for s, a in self.arms.items() if self.force_threshold is not None
                  and np.any(a.target_gains.spring_force_limit[:3] >= self.force_threshold)]
        self.chain_error = (
            'collision limiter unavailable' if self.count_publishers(LIMITER_STATE_TOPIC) == 0 else
            'another joint-target publisher is active'
            if self.count_publishers(JOINT_TARGETS_TOPIC) > len(self.target_clients) else
            'reading interpolator parameters' if info is None else
            f'interpolator method must be ruckig (is {info["method"]})' if info['method'] != 'ruckig' else
            f'interpolator input_rate_hz {info["input_rate_hz"]:g} must equal control_rate_hz '
            f'{self.control_rate:g}' if abs(info['input_rate_hz'] - self.control_rate) > 1e-6 else
            'reading collision limiter threshold' if self.force_threshold is None else
            f'{spring}: spring_force_limit must stay below the collision limiter threshold' if spring else '')

    def interpolator_lost(self):
        self.interpolator = None           # re-read after a restart
        self.chain_error = INTERPOLATOR_LOST

    def interpolator_active(self):
        """Last state the interpolator published (cheap: no graph query), checked every cycle."""
        return all(client.interpolation_state.split(':', 1)[0] == 'ACTIVE'
                   for client in self.target_clients.values())

    def blocked(self):
        return self.model_error or self.chain_error or (
            '' if self.limiter_state == 'ARMED' else f'collision limiter {self.limiter_state or "unknown"}')

    def enable_service(self, side, request, response):
        arm, now = self.arms[side], time.monotonic()
        if not request.data:
            arm.stop()
            response.success, response.message = True, 'disabled'
        elif arm.active:
            response.success, response.message = True, f'already enabled ({arm.mode})'
        else:
            try:
                reason = self.blocked()
                if reason:
                    raise ValueError(reason)
                arm.enable(now)
                response.success, response.message = True, f'enabled ({arm.mode})'
            except ValueError as exc:
                response.success, response.message = False, str(exc)
        self.get_logger().info(f'{side}: enable={request.data}: {response.message}')
        self.publish_state(now)
        return response

    def watchdog(self):
        """Cycles whose force update is overdue, then the slow checks."""
        now = time.monotonic()
        for side, clock in self.clocks.items():
            stamp = clock.overdue(now)
            if stamp is not None:
                self.step(side, stamp, FREE_RUN)
        if now >= self.next_graph_check:
            self.next_graph_check = now + GRAPH_CHECK_SEC
            self.check_chain(now)
        self.report_faults()
        if now >= self.next_state_publish:
            self.publish_state(now)

    def step(self, side, stamp, trigger):
        """One control cycle of one arm at cycle time `stamp` (monotonic)."""
        arm = self.arms[side]
        arm.measure()
        if arm.active:
            candidate = None
            try:
                if not self.interpolator_active():
                    self.interpolator_lost()      # at once, not at the next graph check
                blocked = self.blocked()
                if blocked:
                    raise ValueError(blocked)
                candidate = arm.candidate(stamp)
            except (ValueError, RuntimeError, FloatingPointError, np.linalg.LinAlgError) as exc:
                arm.stop(str(exc), fault=True)
            if candidate is not None:
                self.publish_target(side, candidate, stamp)
                arm.commit(candidate)
                if self.recorder is not None:
                    self.recorder.row(stamp, arm, candidate, trigger, time.monotonic() - arm.wrench_changed_at)
        self.report_faults()
        self.publish_diagnostics(side)

    def report_faults(self):
        """Log every new fault once, whichever callback raised it."""
        for side, arm in self.arms.items():
            reason = arm.error if arm.state == FAULT else ''
            if reason and reason != self.reported_fault.get(side):
                self.get_logger().error(f'{side}: fault: {reason}')
            self.reported_fault[side] = reason

    def ros_time(self, stamp):
        """Monotonic time -> builtin_interfaces/Time on this node's (system) clock."""
        offset = time.monotonic() - stamp
        return Time(nanoseconds=self.get_clock().now().nanoseconds - int(offset * 1e9)).to_msg()

    def publish_target(self, side, candidate, stamp):
        self.target_clients[side].publish(
            {side: candidate.q}, None if candidate.qdot is None else {side: candidate.qdot},
            stamp=self.ros_time(stamp))

    def publish_diagnostics(self, side):
        arm = self.arms[side]
        stamp = self.get_clock().now().to_msg()
        if arm.control_wrench is not None:
            message = WrenchStamped()
            message.header.stamp, message.header.frame_id = stamp, arm.control_frame
            w = arm.control_wrench
            message.wrench.force.x, message.wrench.force.y, message.wrench.force.z = map(float, w[:3])
            message.wrench.torque.x, message.wrench.torque.y, message.wrench.torque.z = map(float, w[3:])
            self.wrench_publishers[side].publish(message)
        if arm.active:
            message = TwistStamped()
            message.header.stamp, message.header.frame_id = stamp, arm.control_frame
            v = arm.velocity
            message.twist.linear.x, message.twist.linear.y, message.twist.linear.z = map(float, v[:3])
            message.twist.angular.x, message.twist.angular.y, message.twist.angular.z = map(float, v[3:])
            self.twist_publishers[side].publish(message)

    def status(self, now):
        arms = {}
        for side, arm in self.arms.items():
            clock = self.clocks[side]
            snapshot = arm.snapshot(now)
            interval = clock.update_interval()
            snapshot.update(force_update_ms=None if interval is None else round(interval * 1e3, 2),
                            cycle_realigned=clock.realigned)
            if clock.warning():
                snapshot['warnings'].append(clock.warning())
            arms[side] = snapshot
        return dict(
            blocked=self.blocked(), reference_error=self.reference_error,
            limiter=self.limiter_state, force_threshold=self.force_threshold,
            control_rate_hz=self.control_rate, arms=arms)

    def publish_state(self, now):
        self.next_state_publish = now + STATE_PERIOD_SEC
        self.state_publisher.publish(String(data=json.dumps(self.status(now))))

    def shutdown(self):
        for arm in self.arms.values():
            arm.stop('shutdown')
        if self.recorder is not None:
            self.recorder.close()


def main():
    rclpy.init()
    node = None
    try:
        node = AdmittanceNode()
        rclpy.spin(node)
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        if node is not None:
            node.shutdown()
            node.destroy_node()
        rclpy.try_shutdown()
