"""Node logic in-process (no control stack): services, parameters, per-arm cycles, chain checks."""
import json
import math
import time

import numpy as np
import pytest
import rclpy
from conftest import HOME
from geometry_msgs.msg import WrenchStamped
from rclpy.parameter import Parameter
from sensor_msgs.msg import JointState
from std_msgs.msg import String
from std_srvs.srv import SetBool

from dual_crx_control.robot.joint_config import JOINT_NAMES

from dual_crx_admittance.frames import se3_exp
from dual_crx_admittance.node import DEFAULT_CONTROL_RATE_HZ, AdmittanceNode
from dual_crx_admittance.reference import make_joint_reference, make_pose_reference


def joint_state(side, q):
    return JointState(name=JOINT_NAMES[side], position=list(map(float, q)), velocity=[0.] * 6)


def wrench(side, force=(0., 0., 0.)):
    message = WrenchStamped()
    message.header.frame_id = f'{side}_fanuc_flange'
    message.wrench.force.x, message.wrench.force.y, message.wrench.force.z = map(float, force)
    return message


@pytest.fixture
def make_node(description, tmp_path, monkeypatch):
    nodes = []
    rclpy.init(domain_id=191)

    def make(law='cartesian', **parameters):
        """law: both arms' law unless a parameter sets it; None keeps the node's default."""
        if law is not None:
            parameters = {'left.law': law, 'right.law': law, **parameters}
        node = AdmittanceNode(parameter_overrides=[Parameter(k, value=v) for k, v in parameters.items()])
        node.timer.cancel()
        node.configure(String(data=description))
        node.limiter_state, node.chain_error, node.next_graph_check = 'ARMED', '', math.inf
        node.force_threshold = 20.
        for arm in node.arms.values():
            arm.force_threshold = 20.
        node.sent = []
        for client in node.target_clients.values():
            client.interpolation_state = 'ACTIVE'
            client.publish = lambda commands, velocities=None, stamp=None: node.sent.append(
                (commands, velocities, stamp))
        nodes.append(node)
        for _ in range(25):                      # samples for the tare at enable
            feed(node)
        return node
    monkeypatch.setenv('DUAL_CRX_ADMITTANCE_RUNS_DIR', str(tmp_path))
    try:
        yield make
    finally:
        for node in nodes:
            node.shutdown()
            node.destroy_node()
        rclpy.shutdown()


def feed(node, forces=None, dither=0.):
    for side, arm in node.arms.items():
        q = HOME[side] if arm.command_q is None else arm.command_q
        node.receive_feedback(side, joint_state(side, q))
        force = np.add((forces or {}).get(side, (0., 0., 0.)), (dither, 0., 0.))
        node.receive_wrench(side, wrench(side, force))


def cycle(node, count=1, forces=None):
    """One controller force update per call: a new wrench value one period later -> one cycle per arm."""
    for _ in range(count):
        time.sleep(1. / DEFAULT_CONTROL_RATE_HZ)
        node.updates = getattr(node, 'updates', 0) + 1
        feed(node, forces, dither=1e-9 * (node.updates % 2 + 1))


def enable(node, side, value=True):
    return node.enable_service(side, SetBool.Request(data=value), SetBool.Response())


def test_each_arm_publishes_its_own_stamped_target(make_node):
    node = make_node()
    assert enable(node, 'left').success and enable(node, 'right').success
    cycle(node)
    by_arm = {tuple(c): (c, v, stamp) for c, v, stamp in node.sent[-2:]}
    assert set(by_arm) == {('left',), ('right',)}
    commands, velocities, stamp = by_arm[('left',)]
    assert set(velocities) == {'left'} and stamp.sec > 0
    np.testing.assert_allclose(commands['left'], HOME['left'])


def test_cycles_follow_new_force_values_only(make_node):
    node = make_node(active_arms=['left'])
    enable(node, 'left')
    cycle(node, 2)
    count = len(node.sent)
    time.sleep(1. / DEFAULT_CONTROL_RATE_HZ)
    feed(node, dither=1e-9 * (node.updates % 2 + 1))     # the same value republished: no cycle
    assert len(node.sent) == count
    cycle(node)
    assert len(node.sent) == count + 1
    stamps = [stamp.sec + 1e-9 * stamp.nanosec for *_, stamp in node.sent[-2:]]
    assert stamps[1] - stamps[0] == pytest.approx(2. / DEFAULT_CONTROL_RATE_HZ, abs=2e-3)   # on the cycle grid


def test_watchdog_runs_a_cycle_without_new_force_values(make_node):
    node = make_node(active_arms=['left'])
    enable(node, 'left')
    cycle(node)
    count = len(node.sent)
    time.sleep(2. / DEFAULT_CONTROL_RATE_HZ)
    node.watchdog()
    assert len(node.sent) == count + 1 and node.arms['left'].active


def test_mixed_output_levels_are_sent_separately(make_node):
    node = make_node()
    right = node.arms['right']
    node.receive_reference(make_pose_reference({'right': right.actual_pose}, {'right': 'right_tcp'}))
    assert enable(node, 'left').message == 'enabled (free)'
    assert enable(node, 'right').message == 'enabled (reference)'
    node.receive_reference(make_pose_reference({'right': right.actual_pose}, {'right': 'right_tcp'}))
    cycle(node)
    by_arm = {tuple(c): v for c, v, _ in node.sent[-2:]}
    assert by_arm[('left',)] is not None and by_arm[('right',)] is None


def test_enable_refused_while_blocked(make_node):
    node = make_node()
    node.limiter_state = 'WARMUP'
    response = enable(node, 'left')
    assert not response.success and 'WARMUP' in response.message
    node.limiter_state, node.chain_error = 'ARMED', 'another joint-target publisher is active'
    assert 'another' in enable(node, 'left').message


def test_limiter_trip_faults_both_and_needs_explicit_enable(make_node):
    node = make_node()
    enable(node, 'left'), enable(node, 'right')
    cycle(node)
    count = len(node.sent)
    node.limiter(String(data='TRIPPED'))
    cycle(node)
    assert all(a.state == 'Fault' for a in node.arms.values()) and len(node.sent) == count
    node.limiter(String(data='ARMED'))
    cycle(node)
    assert len(node.sent) == count


def test_faults_from_any_callback_are_logged_once(make_node):
    node = make_node()
    logged = []
    node.get_logger().error = logged.append
    enable(node, 'left')
    cycle(node, 3)
    assert not logged
    node.arms['left'].stop('force oscillation: test', fault=True)   # as raised inside the wrench callback
    node.watchdog(), node.watchdog()
    assert logged == ['left: fault: force oscillation: test']
    enable(node, 'left')
    cycle(node, 2)
    node.limiter(String(data='TRIPPED'))
    cycle(node, 2)
    assert len(logged) == 2 and 'TRIPPED' in logged[1]


def test_ik_failure_isolates_one_arm(make_node):
    node = make_node()
    enable(node, 'left'), enable(node, 'right')
    cycle(node)

    def fail(*_):
        raise ValueError('test IK failure')
    node.arms['left'].solver.solve = fail
    cycle(node)
    assert node.arms['left'].state == 'Fault' and node.arms['right'].active
    assert set(node.sent[-1][0]) == {'right'}


def test_gain_parameters_validated_and_applied(make_node):
    node = make_node()
    result = node.set_parameters([Parameter('left.damping', value=[200.] * 3 + [20.] * 3)])[0]
    assert result.successful
    np.testing.assert_allclose(node.arms['left'].target_gains.damping[:3], [200.] * 3)
    np.testing.assert_allclose(node.arms['left'].gains.damping[:3], [200.] * 3)   # disabled: at once
    for name, value, match in [('left.mass', [-1.] * 6, 'positive'),
                               ('left.spring_force_limit', [25.] * 3 + [1.] * 3, 'collision limiter'),
                               ('left.damping', [1e4] * 6, 'budget')]:
        result = node.set_parameters([Parameter(name, value=value)])[0]
        assert not result.successful and match in result.reason
    np.testing.assert_allclose(node.arms['left'].target_gains.damping[:3], [200.] * 3)
    assert node.get_parameter('left.damping').value[0] == 200.


def test_motion_limits_change_while_running(make_node, tmp_path):
    node = make_node(record=True)
    arm = node.arms['left']
    np.testing.assert_allclose(arm.motion_limits.velocity[:3], [.25] * 3)       # yaml/declared default
    assert enable(node, 'left').success
    cycle(node, 5, forces={'left': (30., 0., 0.)})
    assert node.set_parameters_atomically([Parameter('left.velocity_limit', value=[.02] * 3 + [.5] * 3),
                                           Parameter('left.acceleration_limit', value=[5.] * 3 + [1.] * 3)]).successful
    assert arm.active                                                           # no re-enable needed
    np.testing.assert_allclose(arm.motion_limits.velocity[:3], [.02] * 3)
    np.testing.assert_allclose(node.arms['right'].motion_limits.velocity[:3], [.25] * 3)
    cycle(node, 20, forces={'left': (30., 0., 0.)})
    assert np.linalg.norm(arm.velocity[:3]) == pytest.approx(.02)
    left = node.status(time.monotonic())['arms']['left']
    assert left['velocity_limit'][0] == .02 and left['joint_velocity_limit'] == .5
    for name, value, match in [('left.velocity_limit', [-.1] * 6, 'positive'),
                               ('left.acceleration_limit', [1.] * 5, 'six finite'),
                               ('left.joint_velocity_limit', 2., 'faults above')]:
        result = node.set_parameters([Parameter(name, value=value)])[0]
        assert not result.successful and match in result.reason
    np.testing.assert_allclose(arm.motion_limits.velocity[:3], [.02] * 3)
    run = next(tmp_path.glob('*_admittance'))
    lines = [json.loads(line) for line in (run / 'params.jsonl').read_text().splitlines()]
    assert len(lines) == 1 and set(lines[0]['changes']) == {'left.velocity_limit', 'left.acceleration_limit'}


def test_axes_parameter_disables_only_that_arm(make_node):
    node = make_node()
    enable(node, 'left'), enable(node, 'right')
    cycle(node)
    assert node.set_parameters([Parameter('left.axes', value=[True] + [False] * 5)])[0].successful
    assert node.arms['left'].state == 'Disabled' and node.arms['right'].active
    assert not node.set_parameters([Parameter('left.axes', value=[True] * 5)])[0].successful


def test_reference_errors_are_reported(make_node):
    node = make_node()
    message = make_pose_reference({'left': np.eye(4)}, {'left': 'left_tcp'})
    message.header.frame_id = 'base'
    node.receive_reference(message)
    assert 'frame_id' in node.status(time.monotonic())['reference_error']


def test_interpolator_deviation_faults(make_node):
    node = make_node()
    enable(node, 'left')
    cycle(node, 2)
    q = node.arms['left'].command_q.copy()
    q[0] += math.radians(5.)
    message = JointState(name=JOINT_NAMES['left'], position=list(q))
    node.receive_interpolated(message)
    time.sleep(.12)
    node.receive_interpolated(message)
    assert node.arms['left'].state == 'Fault'


def test_interpolator_stop_faults_on_the_next_cycle(make_node):
    node = make_node()
    assert enable(node, 'left').success and enable(node, 'right').success
    cycle(node, 2)
    sent = len(node.sent)
    for client in node.target_clients.values():
        client.interpolation_state = 'STOPPING: left contact stop STOP'
    cycle(node)                                   # graph check is off (next_graph_check = inf)
    assert len(node.sent) == sent                 # nothing integrated or sent after the stop
    for arm in node.arms.values():
        assert arm.state == 'Fault' and 'not ACTIVE' in arm.error
    assert 'not ACTIVE' in enable(node, 'left').message


@pytest.mark.parametrize('info,match', [
    (dict(method='quintic', input_rate_hz=100.), 'ruckig'),
    (dict(method='ruckig', input_rate_hz=50.), 'input_rate_hz'),
])
def test_chain_checks_the_interpolator_configuration(make_node, info, match):
    node = make_node()
    for client in node.target_clients.values():
        client.available = lambda: True
    node.count_publishers = lambda topic: 1
    node.request_parameters = lambda now: None
    node.interpolator = info
    node.check_chain(time.monotonic())
    assert match in node.chain_error
    node.interpolator = dict(method='ruckig', input_rate_hz=DEFAULT_CONTROL_RATE_HZ)
    node.check_chain(time.monotonic())
    assert node.chain_error == ''
    node.count_publishers = lambda topic: 5
    node.check_chain(time.monotonic())
    assert 'another joint-target publisher' in node.chain_error


def test_state_and_diagnostics(make_node):
    node = make_node(active_arms=['left'])
    assert set(node.arms) == {'left'}
    enable(node, 'left')
    cycle(node, 3, forces={'left': (5., 0., 0.)})
    status = json.loads(json.dumps(node.status(time.monotonic())))
    left = status['arms']['left']
    assert left['state'] == 'Enabling' and left['mode'] == 'free' and left['wrench'] is not None
    assert status['blocked'] == ''


def test_recording_writes_one_row_per_arm_and_cycle(make_node, tmp_path):
    node = make_node(record=True)
    enable(node, 'left')
    cycle(node, 5)
    node.recorder.flush()
    run = next(tmp_path.glob('*_admittance'))
    rows = (run / 'admittance.csv').read_text().splitlines()
    assert len(rows) == 1 + 5 and rows[1].split(',')[1] == 'left'
    header, first = rows[0].split(','), rows[1].split(',')
    assert first[header.index('trigger')] == 'wrench' and 0 < float(first[header.index('wrench_age_ms')]) < 5
    assert json.loads((run / 'run.json').read_text())['control_frames']['left'] == 'left_tcp'


def test_recording_logs_all_parameters_and_each_change(make_node, tmp_path):
    node = make_node(record=True)
    run = next(tmp_path.glob('*_admittance'))
    parameters = json.loads((run / 'run.json').read_text())['parameters']
    assert parameters['left.damping'][0] == 100. and parameters['right.law'] == 'cartesian'
    assert not (run / 'params.jsonl').exists()
    assert node.set_parameters([Parameter('left.damping', value=[200.] * 3 + [20.] * 3)])[0].successful
    assert not node.set_parameters([Parameter('left.mass', value=[-1.] * 6)])[0].successful   # not logged
    lines = [json.loads(line) for line in (run / 'params.jsonl').read_text().splitlines()]
    assert len(lines) == 1 and lines[0]['changes'] == {'left.damping': [200.] * 3 + [20.] * 3}
    assert lines[0]['time'] <= time.monotonic()


def test_reference_pose_moves_the_command(make_node):
    node = make_node(active_arms=['left'])
    arm = node.arms['left']
    pose = arm.actual_pose.copy()
    node.receive_reference(make_pose_reference({'left': pose}, {'left': 'left_tcp'}))
    enable(node, 'left')
    for _ in range(10):
        pose = pose @ se3_exp([0., 0., .001, 0., 0., 0.])
        node.receive_reference(make_pose_reference({'left': pose}, {'left': 'left_tcp'}))
        cycle(node)
    np.testing.assert_allclose(arm.model.fk(arm.command_q)[:3, 3], pose[:3, 3], atol=1e-6)


# ----- joint law -----------------------------------------------------------------------
JOINT_LEFT = {'active_arms': ['left'], 'left.law': 'joint'}


def test_default_law_is_joint(make_node):
    node = make_node(law=None)
    assert {side: arm.law for side, arm in node.arms.items()} == {'left': 'joint', 'right': 'joint'}


def test_law_parameter_is_read_only_and_validated(make_node):
    node = make_node(**JOINT_LEFT)
    assert node.arms['left'].law == 'joint'
    assert json.loads(json.dumps(node.status(time.monotonic())))['arms']['left']['law'] == 'joint'
    assert not node.set_parameters([Parameter('left.law', value='cartesian')])[0].successful
    assert node.arms['left'].law == 'joint'
    with pytest.raises(ValueError, match='law'):
        make_node(**{'left.law': 'impedance'})


def test_joint_regularization_parameter(make_node):
    node = make_node(**JOINT_LEFT)
    assert node.set_parameters([Parameter('left.joint_regularization', value=.1)])[0].successful
    assert node.arms['left'].target_gains.regularization == .1
    result = node.set_parameters([Parameter('left.joint_regularization', value=1.)])[0]
    assert not result.successful and 'joint_regularization' in result.reason
    # Changing another gain keeps ε.
    assert node.set_parameters([Parameter('left.damping', value=[200.] * 3 + [20.] * 3)])[0].successful
    assert node.arms['left'].target_gains.regularization == .1


def test_joint_law_follows_the_joint_reference(make_node):
    node = make_node(**JOINT_LEFT)
    arm, q = node.arms['left'], HOME['left'].copy()
    node.receive_joint_reference(make_joint_reference({'left': q}))
    assert enable(node, 'left').message == 'enabled (reference)'
    for _ in range(10):
        q = q + np.radians([.05, 0., .05, 0., .05, 0.])
        node.receive_joint_reference(make_joint_reference({'left': q}))
        cycle(node)
    np.testing.assert_allclose(arm.command_q, q, atol=1e-12)
    assert node.sent[-1][1] is None                    # positions-only reference


def test_joint_law_hand_guiding_and_axis_rule(make_node):
    node = make_node(**JOINT_LEFT)
    assert enable(node, 'left').message == 'enabled (free)'
    cycle(node, 20, forces={'left': (10., 0., 0.)})
    assert node.sent[-1][1] is not None and np.any(node.arms['left'].delta_q)
    left = node.status(time.monotonic())['arms']['left']
    assert left['delta_q'] is not None and left['sigma_min'] > 0
    enable(node, 'left', False)
    assert node.set_parameters([Parameter('left.axes', value=[True] * 5 + [False])])[0].successful
    assert 'six axes' in enable(node, 'left').message


def test_reference_kinds_are_checked(make_node):
    node = make_node(**JOINT_LEFT)
    broken = make_joint_reference({'left': HOME['left']})
    broken.points[0].accelerations = [0.] * 6
    node.receive_joint_reference(broken)
    assert 'joint reference rejected' in node.status(time.monotonic())['reference_error']
    node.receive_reference(make_pose_reference({'left': node.arms['left'].actual_pose}, {'left': 'left_tcp'}))
    warnings = node.status(time.monotonic())['arms']['left']['warnings']
    assert any('pose reference ignored' in w for w in warnings)


def test_recording_has_the_joint_law_columns(make_node, tmp_path):
    node = make_node(record=True, **JOINT_LEFT)
    enable(node, 'left')
    cycle(node, 3)
    node.recorder.flush()
    run = next(tmp_path.glob('*_admittance'))
    header, row = [line.split(',') for line in (run / 'admittance.csv').read_text().splitlines()[:2]]
    values = dict(zip(header, row))
    assert values['law'] == 'joint' and values['q_ref_J1'] != '' and values['delta_q_J6'] != ''
    assert json.loads((run / 'run.json').read_text())['laws'] == {'left': 'joint'}
