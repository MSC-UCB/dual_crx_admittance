"""Tk client for the admittance node. A separate process: it only uses the node's state
topic, enable services and parameters, so closing or crashing it never affects control.

Closing the window disables nothing; use Disable (or stop the node) to stop.
"""
import json
import threading

from rclpy.executors import SingleThreadedExecutor
from rclpy.node import Node
from rclpy.parameter import Parameter
from rclpy.parameter_client import AsyncParameterClient
from rclpy.qos import DurabilityPolicy, QoSProfile
from std_msgs.msg import String
from std_srvs.srv import SetBool

from dual_crx_control.robot.joint_config import SIDES

from dual_crx_admittance.node import PREFIX, STATE_TOPIC, admittance_topic

AXES = ('x', 'y', 'z', 'rx', 'ry', 'rz')
GAIN_COLUMNS = (('mass', 'M'), ('damping', 'D'), ('stiffness', 'K'), ('spring_force_limit', 'F_sat'))
REFRESH_MS = 100


class GuiNode(Node):
    def __init__(self, **kwargs):
        super().__init__('admittance_gui', **kwargs)
        self.lock = threading.Lock()
        self.status, self.messages = None, {side: '' for side in SIDES}
        latched = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL)
        self.create_subscription(String, STATE_TOPIC, self.receive_state, latched)
        self.enable_clients = {side: self.create_client(SetBool, admittance_topic(side, 'enable'))
                               for side in SIDES}
        self.parameters = AsyncParameterClient(self, PREFIX)

    def receive_state(self, message):
        try:
            status = json.loads(message.data)
        except ValueError:
            return
        with self.lock:
            self.status = status

    def note(self, side, text):
        with self.lock:
            self.messages[side] = text

    def read(self):
        with self.lock:
            return self.status, dict(self.messages)

    def enable(self, side, value):
        client = self.enable_clients[side]
        if not client.service_is_ready():
            self.note(side, 'admittance node not available')
            return
        future = client.call_async(SetBool.Request(data=value))
        future.add_done_callback(lambda f: self.note(
            side, f.result().message if f.exception() is None else str(f.exception())))

    def set_parameters(self, side, values):
        """values: {name: python value}; names relative to the side (mass, axes, ...)."""
        if not self.parameters.services_are_ready():
            self.note(side, 'admittance node parameters not available')
            return
        parameters = [Parameter(f'{side}.{name}', value=value) for name, value in values.items()]

        def done(future):
            if future.exception() is not None:
                self.note(side, str(future.exception()))
                return
            failed = [r.reason for r in future.result().results if not r.successful]
            self.note(side, 'rejected: ' + '; '.join(failed) if failed else 'accepted')
        self.parameters.set_parameters(parameters).add_done_callback(done)


class AdmittanceWindow:
    def __init__(self, node):
        import tkinter as tk
        from tkinter import ttk
        self.node, self.tk = node, tk
        self.root = tk.Tk()
        self.root.title('Dual CRX — admittance')
        self.closing = False
        self.labels, self.entries, self.axis_variables, self.buttons = {}, {}, {}, {}
        self.regularization = {}
        ttk.Label(self.root, text='Stop other joint-target senders first. Axes are the control '
                  "point's own axes. Closing this window does not disable the arms.").grid(
            row=0, column=0, columnspan=2, padx=12, pady=8)
        for col, side in enumerate(SIDES):
            panel = ttk.LabelFrame(self.root, text=side.upper(), padding=10)
            panel.grid(row=1, column=col, sticky='nsew', padx=8, pady=8)
            labels = {key: tk.StringVar() for key in ('state', 'message', 'values', 'warnings')}
            self.labels[side] = labels
            ttk.Label(panel, textvariable=labels['state'], font=('TkDefaultFont', 11, 'bold')).grid(
                row=0, column=0, columnspan=6, sticky='w')
            enable = ttk.Button(panel, text='Enable', command=lambda s=side: node.enable(s, True))
            disable = ttk.Button(panel, text='Disable', command=lambda s=side: node.enable(s, False))
            enable.grid(row=1, column=0, pady=4)
            disable.grid(row=1, column=1, pady=4)
            self.buttons[side] = (enable, disable)
            for index, title in enumerate(('Axis', 'On') + tuple(t for _, t in GAIN_COLUMNS)):
                ttk.Label(panel, text=title).grid(row=2, column=index)
            self.entries[side] = {key: [] for key, _ in GAIN_COLUMNS}
            self.axis_variables[side] = []
            for row, axis in enumerate(AXES, start=3):
                ttk.Label(panel, text=axis).grid(row=row, column=0)
                selected = tk.BooleanVar(value=True)
                self.axis_variables[side].append(selected)
                ttk.Checkbutton(panel, variable=selected, command=lambda s=side: self.apply_axes(s)).grid(
                    row=row, column=1)
                for column, (key, _) in enumerate(GAIN_COLUMNS, start=2):
                    variable = tk.StringVar(value='')
                    ttk.Entry(panel, textvariable=variable, width=9).grid(row=row, column=column)
                    self.entries[side][key].append(variable)
            ttk.Button(panel, text='Apply gains', command=lambda s=side: self.apply_gains(s)).grid(
                row=9, column=0, columnspan=2, pady=6)
            ttk.Button(panel, text='Load current', command=lambda s=side: self.load(s, force=True)).grid(
                row=9, column=2, columnspan=2, pady=6)
            # ε of the joint law; the law itself is fixed at node start.
            self.regularization[side] = tk.StringVar(value='')
            ttk.Label(panel, text='ε (joint law)').grid(row=9, column=4)
            ttk.Entry(panel, textvariable=self.regularization[side], width=9).grid(row=9, column=5)
            ttk.Label(panel, justify='left', text=(
                'x/y/z: M [kg], D [N s/m], K [N/m], F_sat [N]\n'
                'rx/ry/rz: M [kg m²], D [N m s/rad], K [N m/rad], F_sat [N m]\n'
                'K = 0: hand guiding. Changing axes disables the arm.')).grid(
                row=10, column=0, columnspan=6, sticky='w')
            for row, key in enumerate(('message', 'warnings', 'values'), start=11):
                ttk.Label(panel, textvariable=labels[key], justify='left', wraplength=560).grid(
                    row=row, column=0, columnspan=6, sticky='w', pady=2)
        self.loaded = set()
        self.root.protocol('WM_DELETE_WINDOW', self.close)
        self.refresh()

    def arm_status(self, side):
        status, _ = self.node.read()
        return None if status is None else status['arms'].get(side)

    def load(self, side, force=False):
        arm = self.arm_status(side)
        if arm is None or (side in self.loaded and not force):
            return
        for key, _ in GAIN_COLUMNS:
            for variable, value in zip(self.entries[side][key], arm[f'target_{key}']):
                variable.set(f'{value:g}')
        for variable, value in zip(self.axis_variables[side], arm['axes']):
            variable.set(value)
        self.regularization[side].set(f"{arm['target_joint_regularization']:g}")
        self.loaded.add(side)

    def apply_gains(self, side):
        try:
            values = {key: [float(v.get()) for v in self.entries[side][key]] for key, _ in GAIN_COLUMNS}
            arm = self.arm_status(side)
            if arm is not None and arm['law'] == 'joint':
                values['joint_regularization'] = float(self.regularization[side].get())
        except ValueError:
            self.node.note(side, 'gains must be numbers')
            return
        self.node.set_parameters(side, values)

    def apply_axes(self, side):
        self.node.set_parameters(side, {'axes': [bool(v.get()) for v in self.axis_variables[side]]})

    def refresh(self):
        if self.closing:
            return
        status, messages = self.node.read()
        for side in SIDES:
            labels = self.labels[side]
            arm = None if status is None else status['arms'].get(side)
            if arm is None:
                labels['state'].set('No admittance node' if status is None else 'Not active')
                continue
            self.load(side)
            blocked = status['blocked']
            labels['state'].set(f"{arm['state']}" + (f" ({arm['mode']})" if arm['mode'] else '') +
                                f" — {arm['law']} law — {arm['control_frame']}")
            labels['message'].set('\n'.join(t for t in (messages[side], arm['error'] or blocked,
                                                        status['reference_error']) if t))
            labels['warnings'].set('\n'.join(arm['warnings']))
            row = lambda v: 'n/a' if v is None else ' '.join(f'{x: .3f}' for x in v)
            labels['values'].set(
                f"In use M: {row(arm['mass'])}\nIn use D: {row(arm['damping'])}\n"
                f"In use K: {row(arm['stiffness'])}\n"
                f"Wrench at control point [N, Nm]: {row(arm['wrench'])}\n"
                f"Tare removed [N, Nm]: {row(arm.get('tare'))}\n"
                f"Effective [N, Nm]: {row(arm['effective'])}\n"
                f"Offset velocity [m/s, rad/s]: {row(arm['velocity'])}\n"
                f"Offset [m, rad]: {row(arm['offset'])}" +
                (f"\nJoint offset Δq [rad]: {row(arm['delta_q'])}\n"
                 f"ε in use: {arm['joint_regularization']:g}   sigma_min: {arm['sigma_min']}"
                 if arm['law'] == 'joint' else ''))
        self.root.after(REFRESH_MS, self.refresh)

    def close(self):
        self.closing = True
        self.root.destroy()


def main():
    import rclpy
    rclpy.init()
    node = GuiNode()
    executor = SingleThreadedExecutor()
    executor.add_node(node)
    stop = threading.Event()

    def spin():
        while rclpy.ok() and not stop.is_set():
            executor.spin_once(timeout_sec=.05)
    worker = threading.Thread(target=spin, name='admittance-gui-ros', daemon=True)
    worker.start()
    try:
        window = AdmittanceWindow(node)
        window.root.mainloop()
    except KeyboardInterrupt:
        pass
    finally:
        stop.set()
        worker.join(timeout=1.)
        executor.shutdown()
        node.destroy_node()
        rclpy.try_shutdown()
