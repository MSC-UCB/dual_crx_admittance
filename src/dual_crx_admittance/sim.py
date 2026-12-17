"""Offline contact simulation of the admittance loop on one translational axis.

Model (1 ms steps): a constant hand force pushes the control point along +x into a
one-sided spring wall (stiffness K_e) at `wall`. The arm reproduces the command after a
pure delay T. The controller's force estimate updates every 8 ms; the simulated
admittance runs every 10 ms (the real node runs once per force update, every 8 ms) with
the package's own filter, deadband and law (law.integrate, all limits included). x is
the only enabled axis.

Linear prediction (no filter, sampling, deadband or limits): the loop
L(s) = K_e·e^(-sT) / (s·(M·s + D)) loses stability at the K_e where its phase reaches
-180° at the crossover: atan(M·ω/D) + ω·T = π/2, K_e = ω·sqrt(M²ω² + D²).
"""
import argparse
from dataclasses import dataclass, replace
import json
import math

import numpy as np

from dual_crx_admittance.law import (
    DEFAULT_DEADBAND, DEFAULT_FILTER_HZ, DEFAULT_LIMITS, LowPass, deadband, integrate, validate_gains)

X_ONLY = np.array([True, False, False, False, False, False])


@dataclass(frozen=True)
class SimConfig:
    mass: float = 20.
    damping: float = 100.
    stiffness: float = 0.
    delay: float = .14
    contact_stiffness: float = 500.
    hand_force: float = 10.
    wall: float = .005
    duration: float = 10.
    control_period: float = .01
    force_period: float = .008
    filter_hz: float = DEFAULT_FILTER_HZ
    deadband: float = DEFAULT_DEADBAND[0]
    dt: float = .001


def gains_for(config):
    mass, damping, stiffness = (np.array([v, 1., 1., 1., 1., 1.]) for v in (config.mass, config.damping, 0.))
    stiffness[0] = config.stiffness
    damping[1:] = 10.
    return validate_gains(mass, damping, stiffness, [1e3] * 6)


def simulate(config):
    """Return dict of arrays: time, x (actual), x_cmd, force (true external force)."""
    gains = gains_for(config)
    steps = int(round(config.duration / config.dt))
    delay_steps = int(round(config.delay / config.dt))
    width = np.array([config.deadband] + [1e9] * 5)
    lowpass = LowPass(config.filter_hz, 1.)
    offset, velocity = np.eye(4), np.zeros(6)
    commands = np.zeros(steps)
    actual = np.zeros(steps)
    force = np.zeros(steps)
    x_cmd, next_force, next_control = 0., 0., 0.
    for i in range(steps):
        t = i * config.dt
        x = commands[i - delay_steps] if i >= delay_steps else 0.
        external = config.hand_force - config.contact_stiffness * max(x - config.wall, 0.)
        if t >= next_force - 1e-12:
            lowpass(np.array([external, 0., 0., 0., 0., 0.]), t)
            next_force += config.force_period
        if t >= next_control - 1e-12:
            effective = deadband(lowpass.value, width)
            offset, velocity = integrate(offset, velocity, effective, gains, config.control_period, axes=X_ONLY)
            x_cmd = offset[0, 3]
            next_control += config.control_period
        commands[i], actual[i], force[i] = x_cmd, x, external
    return dict(time=np.arange(steps) * config.dt, x=actual, x_cmd=commands, force=force)


def tail_motion(times, positions, window=3.):
    """(peak-to-peak [m], direction reversals) of a position trace in its last `window` s."""
    tail = positions[times >= times[-1] - window]
    steps = np.diff(tail)
    signs = np.sign(steps[np.abs(steps) > 1e-9])
    return float(np.ptp(tail)), int(np.count_nonzero(np.diff(signs)))


def settled(times, positions, threshold=2e-4, window=3.):
    """No sustained oscillation: small, or still converging without reversing (soft walls).

    An unstable loop does not diverge here: the law's velocity/acceleration limits turn
    it into a slow limit cycle of several centimetres.
    """
    amplitude, reversals = tail_motion(times, positions, window)
    return amplitude < threshold or reversals == 0


def bisect_stiffness(is_stable, low, high, iterations):
    """Smallest stiffness in [low, high] that is not stable (bisection on a log scale)."""
    if not is_stable(low):
        return low
    if is_stable(high):
        return high
    for _ in range(iterations):
        middle = math.sqrt(low * high)
        if is_stable(middle):
            low = middle
        else:
            high = middle
    return math.sqrt(low * high)


def oscillation(result, window=3.):
    """(peak-to-peak [m], direction reversals) of the actual position in the last `window` s."""
    return tail_motion(result['time'], result['x'], window)


def stable(config, threshold=2e-4):
    result = simulate(config)
    return settled(result['time'], result['x'], threshold)


def critical_stiffness(config, low=None, high=2e5, iterations=14):
    """Smallest contact stiffness that oscillates.

    The search starts at K_e = D (wall time constant D/K_e = 1 s), so the response has
    settled within the simulated time.
    """
    low = max(100., config.damping) if low is None else low
    return bisect_stiffness(lambda k: stable(replace(config, contact_stiffness=k)), low, high, iterations)


def linear_critical_stiffness(mass, damping, delay):
    """K_e at zero phase margin of K_e·e^(-sT)/(s(Ms + D))."""
    low, high = 0., math.pi / (2. * delay)
    for _ in range(100):
        omega = .5 * (low + high)
        if math.atan(mass * omega / damping) + omega * delay < math.pi / 2:
            low = omega
        else:
            high = omega
    return omega * math.hypot(mass * omega, damping)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    parser.add_argument('--delays', type=float, nargs='+', default=[.14, .18], help='plant delay T [s]')
    parser.add_argument('--masses', type=float, nargs='+', default=[5., 20.], help='M [kg]')
    parser.add_argument('--dampings', type=float, nargs='+', default=[50., 100., 200., 400., 800., 1600.],
                        help='D [N s/m]')
    parser.add_argument('--hand-force', type=float, default=10., help='constant push [N]')
    parser.add_argument('--output-dir', default='', help="default: this package's runs/")
    args = parser.parse_args(argv)
    from dual_crx_admittance.runs import new_run_dir
    directory = new_run_dir('admittance_sim', parent=args.output_dir or None)
    rows = []
    for delay in args.delays:
        for mass in args.masses:
            for damping in args.dampings:
                config = SimConfig(mass=mass, damping=damping, delay=delay, hand_force=args.hand_force)
                try:
                    gains_for(config)
                except ValueError as exc:
                    print(f'skip T={delay:g} M={mass:g} D={damping:g}: {exc}')
                    continue
                rows.append(dict(delay=delay, mass=mass, damping=damping,
                                 simulated=critical_stiffness(config),
                                 linear=linear_critical_stiffness(mass, damping, delay),
                                 rule=math.pi / 2 * damping / delay))
                print(f"T={delay:.2f} M={mass:g} D={damping:g}: K_e,crit sim {rows[-1]['simulated']:.0f} "
                      f"linear {rows[-1]['linear']:.0f} N/m", flush=True)
    with (directory / 'boundary.csv').open('w') as file:
        file.write('delay_s,mass_kg,damping_Ns_m,critical_sim_N_m,critical_linear_N_m,rule_pi2_D_over_T\n')
        for r in rows:
            file.write(f"{r['delay']},{r['mass']},{r['damping']},{r['simulated']:.1f},{r['linear']:.1f},{r['rule']:.1f}\n")
    lines = ['# Admittance contact stability (offline)', '',
             f'Hand force {args.hand_force:g} N into a one-sided wall; plant = pure delay T; force '
             f'estimate every 8 ms; second-order {SimConfig().filter_hz:g} Hz filter, 1.5 N deadband, 10 ms control, '
             f'law limits ({DEFAULT_LIMITS.velocity[0]:g} m/s, {DEFAULT_LIMITS.acceleration[0]:g} m/s²). '
             'Critical K_e: smallest wall stiffness that still oscillates '
             '(> 0.2 mm peak-to-peak and reversing) in the last 3 s of 10 s.', '',
             '| T [s] | M [kg] | D [N s/m] | K_e crit, sim [N/m] | linear [N/m] | πD/(2T) [N/m] | sim / linear |',
             '| --- | --- | --- | --- | --- | --- | --- |']
    lines += [f"| {r['delay']:.2f} | {r['mass']:g} | {r['damping']:g} | {r['simulated']:.0f} | "
              f"{r['linear']:.0f} | {r['rule']:.0f} | {r['simulated'] / r['linear']:.2f} |" for r in rows]
    (directory / 'summary.md').write_text('\n'.join(lines) + '\n')
    (directory / 'run.json').write_text(json.dumps(vars(args), indent=2))
    plot(rows, directory)
    print(f'Wrote {directory}')
    return directory


def plot(rows, directory):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    figure, axis = plt.subplots(figsize=(7, 4.5))
    for key in sorted({(r['delay'], r['mass']) for r in rows}):
        group = [r for r in rows if (r['delay'], r['mass']) == key]
        d = [r['damping'] for r in group]
        line, = axis.loglog(d, [r['simulated'] for r in group], 'o-', label=f'sim T={key[0]:.2f} s, M={key[1]:g} kg')
        axis.loglog(d, [r['linear'] for r in group], '--', color=line.get_color(), alpha=.6)
    axis.set_xlabel('D [N s/m]')
    axis.set_ylabel('critical wall stiffness K_e [N/m]')
    axis.set_title('Stable below each line (dashed: linear prediction)')
    axis.grid(True, which='both', alpha=.3)
    axis.legend(fontsize=8)
    figure.tight_layout()
    figure.savefig(directory / 'boundary.png', dpi=120)
    plt.close(figure)
