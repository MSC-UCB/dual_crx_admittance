"""GUI client: the ROS path to a real node, and an opt-in window test (ADMITTANCE_GUI_TEST=1)."""
import json
import os

import pytest
import rclpy

display = pytest.mark.skipif(os.environ.get('ADMITTANCE_GUI_TEST') != '1',
                             reason='opt-in display test (ADMITTANCE_GUI_TEST=1)')


def test_client_reaches_the_node_services_and_parameters(description):
    import time
    from rclpy.executors import SingleThreadedExecutor
    from std_msgs.msg import String
    from dual_crx_admittance.gui import GuiNode
    from dual_crx_admittance.node import AdmittanceNode
    rclpy.init(domain_id=195)
    admittance, client = AdmittanceNode(), GuiNode()
    admittance.configure(String(data=description))
    executor = SingleThreadedExecutor()
    executor.add_node(admittance)
    executor.add_node(client)

    def wait(predicate, timeout=5.):
        deadline = time.monotonic() + timeout
        while not predicate() and time.monotonic() < deadline:
            executor.spin_once(timeout_sec=.01)
        assert predicate()
    try:
        wait(lambda: client.parameters.services_are_ready() and client.read()[0] is not None)
        client.set_parameters('left', {'damping': [150.] * 3 + [10.] * 3})
        wait(lambda: client.read()[1]['left'] == 'accepted')
        assert admittance.arms['left'].target_gains.damping[0] == 150.
        client.set_parameters('left', {'mass': [-1.] * 6})
        wait(lambda: client.read()[1]['left'].startswith('rejected'))
        wait(lambda: all(c.service_is_ready() for c in client.enable_clients.values()))
        client.enable('right', True)                  # no stack: refused with the reason
        wait(lambda: 'interpolator' in client.read()[1]['right'] or 'waiting' in client.read()[1]['right'])
        assert not admittance.arms['right'].active
    finally:
        executor.shutdown()
        admittance.destroy_node()
        client.destroy_node()
        rclpy.shutdown()


def arm_status(state='Disabled', law='cartesian'):
    row = [1.] * 6
    return dict(state=state, mode=None, law=law, control_frame='left_tcp', error='', warnings=['near limiter'],
                joint_regularization=.02, target_joint_regularization=.02, delta_q=None, sigma_min=None,
                axes=[True] * 6, mass=row, damping=row, stiffness=[0.] * 6, spring_force_limit=row,
                target_mass=[20.] * 6, target_damping=[100.] * 6, target_stiffness=[0.] * 6,
                target_spring_force_limit=[12.] * 6, wrench=None, effective=None, velocity=[0.] * 6,
                offset=None, wrench_age=None, pose_age=None, reference_age=None,
                tare=[.5, 0., 0., 0., .1, 0.], tare_on_enable=True)


@display
def test_window_shows_status_and_sends_requests():
    import tkinter as tk
    from std_msgs.msg import String
    from dual_crx_admittance.gui import AdmittanceWindow, GuiNode
    rclpy.init(domain_id=194)
    node = GuiNode()
    try:
        window = AdmittanceWindow(node)
    except tk.TclError as error:
        node.destroy_node()
        rclpy.shutdown()
        pytest.skip(f'no display: {error}')
    window.root.withdraw()
    sent = []
    node.set_parameters = lambda side, values: sent.append((side, values))
    node.enable = lambda side, value: sent.append((side, value))
    try:
        window.refresh()
        assert window.labels['left']['state'].get() == 'No admittance node'
        node.receive_state(String(data=json.dumps(dict(
            blocked='', reference_error='', limiter='ARMED', force_threshold=20., control_rate_hz=100.,
            arms={'left': arm_status()}))))
        window.refresh()
        assert window.labels['left']['state'].get().startswith('Disabled')
        assert window.labels['right']['state'].get() == 'Not active'
        assert window.entries['left']['mass'][0].get() == '20'
        window.entries['left']['damping'][0].set('150')
        window.apply_gains('left')
        assert sent[-1][0] == 'left' and sent[-1][1]['damping'][0] == 150.
        window.axis_variables['left'][5].set(False)
        window.apply_axes('left')
        assert sent[-1] == ('left', {'axes': [True] * 5 + [False]})
        window.buttons['left'][0].invoke()
        assert sent[-1] == ('left', True)
        assert 'joint_regularization' not in sent[-3][1]        # cartesian law: ε not sent
        window.entries['left']['mass'][0].set('abc')
        window.apply_gains('left')
        assert 'numbers' in node.read()[1]['left']
        # Joint law: the state shows it and Apply also sends ε.
        node.receive_state(String(data=json.dumps(dict(
            blocked='', reference_error='', limiter='ARMED', force_threshold=20., control_rate_hz=100.,
            arms={'left': arm_status('Enabled', 'joint') | dict(delta_q=[0.] * 6, sigma_min=.3)}))))
        window.refresh()
        assert 'joint law' in window.labels['left']['state'].get()
        assert 'sigma_min' in window.labels['left']['values'].get()
        window.load('left', force=True)
        window.regularization['left'].set('0.05')
        window.apply_gains('left')
        assert sent[-1][1]['joint_regularization'] == .05
    finally:
        window.close()
        node.destroy_node()
        rclpy.shutdown()
