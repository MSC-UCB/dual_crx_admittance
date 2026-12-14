"""Offline 6-DOF comparison of the cartesian and joint laws on the real URDF.

Both laws run inside ArmAdmittance exactly as on the robot (filter, deadband, limits,
wall, faults). The arm is kinematic: the measured joints are the command after a pure
delay T (0 = ideal tracking). The force estimate updates every 8 ms, control every 10 ms.

Studies:
  S1  free push at HOME (K = 0 and K > 0, then release): trajectory difference between laws
  S2  contact stability at HOME: critical wall stiffness along the control point's x axis
  S3  near the singularity found by search: push along the weakest direction
  S4  time per control cycle
"""
import argparse
from dataclasses import replace
import json
import math
import time

import numpy as np

from dual_crx_admittance.arm import FAULT, ArmAdmittance, control_jacobian
from dual_crx_admittance.law import singular_value, validate_gains

FORCE_PERIOD, CONTROL_PERIOD, DT = .008, .01, .001
# Same well-conditioned pose as the tests (degrees).
HOME = np.radians([0., 10., -20., 0., -60., 0.])


def flange_wrench(arm, control):
    """Flange wrench that equals `control` at the control point (inverse of frames.wrench_at)."""
    rotation, r = arm.flange_rotation, arm.flange_offset
    force = rotation @ np.asarray(control[:3], float)
    return np.r_[force, rotation @ np.asarray(control[3:], float) + np.cross(r, force)]


def make_gains(regularization=None, **values):
    gains = validate_gains(**values)
    return gains if regularization is None else replace(gains, regularization=float(regularization))


class Drive:
    """One left arm under a law, fed with a world force at the control point."""

    def __init__(self, description, law, gains, q0, delay=0.):
        self.arm = arm = ArmAdmittance('left', law=law, tare=False)   # ideal sensor: no bias
        arm.configure(description)
        arm.apply_gains(gains)
        self.delay_steps = int(round(delay / DT))
        self.history = [np.array(q0, float)]
        self.now = 0.
        self.measured = np.array(q0, float)
        arm.feedback(q0, np.zeros(6), 0.)
        arm.wrench(np.zeros(6), arm.flange_frame, 0.)
        arm.enable(0.)
        arm.commit(arm.candidate(0.))
        self.start_pose = arm.command_pose.copy()
        self.qdot_peak = 0.
        self.cycle_times = []

    def run(self, duration, world_wrench, record=None):
        """Advance; world_wrench(t, measured control pose) -> [f; τ] in world axes at the control point.

        Returns False when the arm faulted.
        """
        arm = self.arm
        steps = int(round(duration / DT))
        for _ in range(steps):
            self.now += DT
            index = len(self.history) - 1 - self.delay_steps
            self.measured = self.history[max(index, 0)]
            on_grid = lambda period: abs(self.now / period - round(self.now / period)) < 1e-6
            if on_grid(FORCE_PERIOD):
                pose = arm.model.fk(self.measured)
                w = world_wrench(self.now, pose)
                rotation = pose[:3, :3].T
                arm.wrench(flange_wrench(arm, np.r_[rotation @ w[:3], rotation @ w[3:]]),
                           arm.flange_frame, self.now)
            if on_grid(CONTROL_PERIOD):
                arm.feedback(self.measured, np.zeros(6), self.now)
                if not arm.active:
                    return False
                started = time.perf_counter()
                try:
                    candidate = arm.candidate(self.now)
                except (ValueError, RuntimeError, FloatingPointError, np.linalg.LinAlgError) as exc:
                    arm.stop(str(exc), fault=True)
                    return False
                self.cycle_times.append(time.perf_counter() - started)
                arm.commit(candidate)
                if candidate.qdot is not None:
                    self.qdot_peak = max(self.qdot_peak, float(np.max(np.abs(candidate.qdot))))
                if record is not None:
                    record.append((self.now, arm.command_pose.copy(), self.measured.copy(), arm.command_q.copy()))
            self.history.append(arm.command_q.copy())
        return arm.state != FAULT


# ----- S1 ---------------------------------------------------------------------------
def free_push(description, law, gains, push=(10., 0., 5., 0., .5, 0.), hold=3., release=2.):
    """Constant control-point wrench (own axes at enable) for `hold` s, then zero."""
    drive = Drive(description, law, gains, HOME)
    rotation = drive.start_pose[:3, :3]
    world = np.r_[rotation @ np.asarray(push[:3]), rotation @ np.asarray(push[3:])]
    record = []
    drive.run(hold, lambda t, pose: world, record)
    drive.run(release, lambda t, pose: np.zeros(6), record)
    return np.array([r[0] for r in record]), np.array([r[1][:3, 3] for r in record]), drive


def compare_free(description, stiffness, regularization):
    gains = dict(stiffness=[stiffness] * 3 + [0.] * 3,
                 damping=[2. * math.sqrt(stiffness * 20.) if stiffness else 100.] * 3 + [30.] * 3)
    t, cartesian, _ = free_push(description, 'cartesian', make_gains(**gains))
    _, joint, drive = free_push(description, 'joint', make_gains(regularization, **gains))
    motion = np.max(np.linalg.norm(cartesian - cartesian[0], axis=1))
    difference = np.max(np.linalg.norm(joint - cartesian, axis=1))
    return dict(stiffness=stiffness, regularization=regularization, motion_mm=1e3 * motion,
                difference_mm=1e3 * difference, relative=difference / motion,
                final_cartesian_mm=1e3 * float(np.linalg.norm(cartesian[-1] - cartesian[0])),
                final_joint_mm=1e3 * float(np.linalg.norm(joint[-1] - joint[0])),
                sigma_min=drive.arm.sigma_min), (t, cartesian, joint)


# ----- S2 ---------------------------------------------------------------------------
def contact(description, law, gains, stiffness, delay=.14, hand=10., wall=.005, duration=8.):
    """Hand force along the control point's x axis at enable into a one-sided wall.

    Returns (penetration trace, alive)."""
    drive = Drive(description, law, gains, HOME, delay)
    normal, origin = drive.start_pose[:3, 0].copy(), drive.start_pose[:3, 3].copy()
    trace = []

    def wrench(t, pose):
        x = float((pose[:3, 3] - origin) @ normal)
        trace.append((t, x))
        return np.r_[(hand - stiffness * max(x - wall, 0.)) * normal, np.zeros(3)]
    alive = drive.run(duration, wrench)
    return np.array(trace), alive


def contact_stable(description, law, gains, stiffness, delay, threshold=2e-4, window=3.):
    trace, alive = contact(description, law, gains, stiffness, delay)
    if not alive:
        return False
    tail = trace[trace[:, 0] >= trace[-1, 0] - window, 1]
    steps = np.diff(tail)
    signs = np.sign(steps[np.abs(steps) > 1e-9])
    return float(np.ptp(tail)) < threshold or int(np.count_nonzero(np.diff(signs))) == 0


def critical_contact(description, law, gains, delay, low=150., high=3e4, iterations=9):
    if not contact_stable(description, law, gains, low, delay):
        return low
    if contact_stable(description, law, gains, high, delay):
        return high
    for _ in range(iterations):
        middle = math.sqrt(low * high)
        if contact_stable(description, law, gains, middle, delay):
            low = middle
        else:
            high = middle
    return math.sqrt(low * high)


# ----- S3 ---------------------------------------------------------------------------
def sigma_at(model, q, gains):
    pose = model.fk(q)
    return singular_value(control_jacobian(model.jacobian(q), pose), gains)


def singular_sweep(description, gains, joint=4, degrees=np.arange(-60., 0.5, 1.)):
    """sigma_min while one joint of HOME moves (default J5 towards 0)."""
    arm = ArmAdmittance('left')
    arm.configure(description)
    rows = []
    for value in degrees:
        q = HOME.copy()
        q[joint] = math.radians(value)
        rows.append((float(value), sigma_at(arm.model, q, gains)))
    return rows


def search_singular(description, gains, samples=4000, seed=0):
    """Random search inside the joint limits (5° margin) for the smallest sigma_min."""
    arm = ArmAdmittance('left')
    arm.configure(description)
    model = arm.model
    rng = np.random.default_rng(seed)
    lower, upper = model.lower + math.radians(5.), model.upper - math.radians(5.)
    lower[:3], upper[:3] = np.maximum(lower[:3], -1.5), np.minimum(upper[:3], 1.5)
    best = (math.inf, None)
    for _ in range(samples):
        q = rng.uniform(lower, upper)
        value = sigma_at(model, q, gains)
        if value < best[0]:
            best = (value, q)
    return best


def weakest_push(description, law, gains, q0, magnitude=(10., 1.), duration=2.):
    """Push along the Cartesian image of the weakest joint direction; report speeds and faults."""
    arm = ArmAdmittance('left')
    arm.configure(description)
    pose = arm.model.fk(q0)
    J = control_jacobian(arm.model.jacobian(q0), pose)
    weighted = J.T @ (gains.damping[:, None] * J)
    direction = J @ np.linalg.eigh(weighted)[1][:, 0]
    norm_linear, norm_angular = np.linalg.norm(direction[:3]), np.linalg.norm(direction[3:])
    control = np.r_[magnitude[0] * direction[:3] / max(norm_linear, 1e-12) if norm_linear > 1e-6 else np.zeros(3),
                    magnitude[1] * direction[3:] / max(norm_angular, 1e-12) if norm_angular > 1e-6 else np.zeros(3)]
    drive = Drive(description, law, gains, q0)
    rotation = drive.start_pose[:3, :3]
    world = np.r_[rotation @ control[:3], rotation @ control[3:]]
    record = []
    alive = drive.run(duration, lambda t, p: world, record)
    q = np.array([r[3] for r in record]) if record else np.zeros((1, 6))
    return dict(law=law, alive=alive, error=drive.arm.error, qdot_peak=drive.qdot_peak,
                joint_travel_deg=float(np.degrees(np.max(np.abs(q - q0)))) if record else 0.,
                tcp_travel_mm=1e3 * float(np.linalg.norm(record[-1][1][:3, 3] - drive.start_pose[:3, 3])) if record else 0.)


# ----- main ---------------------------------------------------------------------------
def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    parser.add_argument('--regularizations', type=float, nargs='+', default=[.01, .02, .05, .1])
    parser.add_argument('--dampings', type=float, nargs='+', default=[100., 300.])
    parser.add_argument('--delay', type=float, default=.14)
    parser.add_argument('--output-dir', default='', help="default: this package's runs/")
    args = parser.parse_args(argv)
    from dual_crx_admittance.runs import new_run_dir
    description = load_description()
    directory = new_run_dir('joint_admittance_sim', parent=args.output_dir or None)
    report = dict(args=vars(args))
    default = validate_gains()

    # S1
    s1, traces = [], {}
    for stiffness in (0., 1000.):
        for eps in [1e-4] + list(args.regularizations):
            row, trace = compare_free(description, stiffness, eps)
            s1.append(row)
            traces[(stiffness, eps)] = trace
            print('S1', json.dumps(row), flush=True)
    report['S1'] = s1

    # S2
    s2 = []
    for damping in args.dampings:
        values = dict(damping=[damping] * 3 + [30.] * 3)
        for law, eps in [('cartesian', None)] + [('joint', e) for e in args.regularizations]:
            value = critical_contact(description, law, make_gains(eps, **values), args.delay)
            s2.append(dict(damping=damping, law=law, regularization=eps, critical=value))
            print('S2', s2[-1], flush=True)
    report['S2'] = s2

    # S3
    sweep = singular_sweep(description, default)
    best_sigma, best_q = search_singular(description, default)
    q5 = HOME.copy()
    q5[4] = math.radians(-2.)
    cases = {'J5=-2deg': q5, 'search': best_q}
    s3 = dict(sweep_J5=sweep, search=dict(sigma=best_sigma, q_deg=np.degrees(best_q).round(2).tolist()), pushes=[])
    for name, q0 in cases.items():
        for law, eps in [('cartesian', None)] + [('joint', e) for e in args.regularizations]:
            gains = make_gains(eps)
            row = dict(case=name, sigma=sigma_at(_model(description), q0, gains),
                       regularization=eps, **weakest_push(description, law, gains, q0))
            s3['pushes'].append(row)
            print('S3', row, flush=True)
    report['S3'] = s3

    # S4
    timing = {}
    for law in ('cartesian', 'joint'):
        _, _, drive = free_push(description, law, make_gains())
        times = np.array(drive.cycle_times) * 1e3
        timing[law] = dict(median_ms=float(np.median(times)), p99_ms=float(np.percentile(times, 99)),
                           max_ms=float(np.max(times)))
    report['S4'] = timing
    print('S4', timing, flush=True)

    (directory / 'report.json').write_text(json.dumps(report, indent=2, default=float))
    write_summary(directory, report)
    plot(directory, traces, sweep, args.regularizations)
    print(f'Wrote {directory}')
    return directory


_MODELS = {}


def _model(description):
    if description not in _MODELS:
        arm = ArmAdmittance('left')
        arm.configure(description)
        _MODELS[description] = arm.model
    return _MODELS[description]


def load_description():
    import xacro
    from pathlib import Path
    from ament_index_python.packages import get_package_share_directory
    path = Path(get_package_share_directory('dual_crx_control')) / 'urdf' / 'dual_crx.urdf.xacro'
    return xacro.process_file(str(path)).toxml()


def write_summary(directory, report):
    lines = ['# Joint-space admittance vs cartesian law (offline, 6-DOF, real URDF)', '',
             'Kinematic arm; force every 8 ms, control every 10 ms; package filter, deadband and limits. '
             'Gains are the defaults unless noted (M 20 / 3, D 100 / 30). See report.json for all numbers.', '',
             '## S1 free push at HOME (10 N x, 5 N z, 0.5 N·m ry for 3 s, then release 2 s)', '',
             '| K (translation) | ε | motion [mm] | max difference [mm] | relative | final cart / joint [mm] |',
             '| --- | --- | --- | --- | --- | --- |']
    for r in report['S1']:
        lines.append(f"| {r['stiffness']:g} | {r['regularization']:g} | {r['motion_mm']:.1f} | "
                     f"{r['difference_mm']:.2f} | {100 * r['relative']:.1f} % | "
                     f"{r['final_cartesian_mm']:.1f} / {r['final_joint_mm']:.1f} |")
    lines += ['', f"## S2 critical contact stiffness at HOME (T = {report['args']['delay']:g} s, 10 N into a wall "
              'along the control point x)', '', '| D | law | ε | K_e,crit [N/m] |', '| --- | --- | --- | --- |']
    for r in report['S2']:
        eps = '' if r['regularization'] is None else f"{r['regularization']:g}"
        lines.append(f"| {r['damping']:g} | {r['law']} | {eps} | {r['critical']:.0f} |")
    s3 = report['S3']
    lines += ['', '## S3 near a singularity', '',
              f"Random search minimum: sigma_min {s3['search']['sigma']:.4f} at q = {s3['search']['q_deg']} deg.", '',
              'Push 10 N / 1 N·m along the weakest direction for 2 s.', '',
              '| case | sigma | law | ε | alive | peak q̇ [rad/s] | joint travel [deg] | TCP travel [mm] | error |',
              '| --- | --- | --- | --- | --- | --- | --- | --- | --- |']
    for r in s3['pushes']:
        eps = '' if r['regularization'] is None else f"{r['regularization']:g}"
        lines.append(f"| {r['case']} | {r['sigma']:.3f} | {r['law']} | {eps} | {r['alive']} | {r['qdot_peak']:.3f} | "
                     f"{r['joint_travel_deg']:.2f} | {r['tcp_travel_mm']:.1f} | {r['error']} |")
    lines += ['', '## S4 time per control cycle', '', '| law | median [ms] | p99 [ms] | max [ms] |',
              '| --- | --- | --- | --- |']
    for law, t in report['S4'].items():
        lines.append(f"| {law} | {t['median_ms']:.3f} | {t['p99_ms']:.3f} | {t['max_ms']:.3f} |")
    (directory / 'summary.md').write_text('\n'.join(lines) + '\n')


def plot(directory, traces, sweep, regularizations):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    figure, axes = plt.subplots(1, 3, figsize=(15, 4.2))
    for axis, stiffness in zip(axes[:2], (0., 1000.)):
        t, cartesian, _ = traces[(stiffness, 1e-4)]
        axis.plot(t, 1e3 * np.linalg.norm(cartesian - cartesian[0], axis=1), 'k-', lw=2, label='cartesian')
        for eps in [1e-4] + list(regularizations):
            _, _, joint = traces[(stiffness, eps)]
            axis.plot(t, 1e3 * np.linalg.norm(joint - joint[0], axis=1), '--', label=f'joint ε={eps:g}')
        axis.set_title(f'S1: TCP travel, K = {stiffness:g} N/m')
        axis.set_xlabel('t [s]')
        axis.set_ylabel('|p − p0| [mm]')
        axis.grid(alpha=.3)
        axis.legend(fontsize=7)
    degrees, sigma = zip(*sweep)
    axes[2].semilogy(degrees, sigma, 'o-', ms=3)
    for eps in regularizations:
        axes[2].axhline(math.sqrt(eps), ls=':', color='gray')
        axes[2].text(degrees[0], math.sqrt(eps), f' √ε, ε={eps:g}', fontsize=7, va='bottom')
    axes[2].set_title('S3: sigma_min at HOME while J5 → 0')
    axes[2].set_xlabel('J5 [deg]')
    axes[2].grid(alpha=.3, which='both')
    figure.tight_layout()
    figure.savefig(directory / 'joint_law.png', dpi=120)
    plt.close(figure)
