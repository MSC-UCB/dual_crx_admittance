"""Admittance laws. No ROS. See docs/reference/control_law.md.

- cartesian: M·Δv̇ + D·Δv + sat(K·log(T_Δ), F_sat) = F_ext, integrated on SE(3).
- joint: (JᵀMJ + M_0)·Δq̈ + (JᵀDJ + D_0)·Δq̇ + Jᵀ·sat(K·e, F_sat) + ε·sat(k_r·Δq, τ_r) = Jᵀ·F_ext,
  integrated in joint space with the same Cartesian M, D, K.

All six-vectors are [x, y, z, rx, ry, rz] in the control point's own axes, SI units
(N, N·m, m, rad).
"""
from dataclasses import dataclass
import math

import numpy as np

from dual_crx_admittance.frames import se3_exp, se3_log

DEFAULT_MASS = (20., 20., 20., 3., 3., 3.)                  # kg, kg·m²
DEFAULT_DAMPING = (100., 100., 100., 30., 30., 30.)          # N·s/m, N·m·s/rad
DEFAULT_STIFFNESS = (0.,) * 6                                # N/m, N·m/rad
DEFAULT_SPRING_FORCE_LIMIT = (12., 12., 12., 1., 1., 1.)     # N, N·m
DEFAULT_DEADBAND = (1.5, 1.5, 1.5, .06, .06, .06)            # N, N·m
DEFAULT_FILTER_HZ = 6.                                       # second-order Butterworth
DEFAULT_REGULARIZATION = .02     # joint law: M_0, D_0, K_0 = ε × the mean rotation M, D, K
REGULARIZATION_RANGE = (.005, .5)

# Default motion limits of the offset (parameters <side>.velocity_limit, ... ; settable while running).
# Translation 0.25 m/s: the usual reduced speed for hand guiding (ISO 10218).
VELOCITY_LIMIT = np.array([.25, .25, .25, .5, .5, .5])       # m/s, rad/s per axis
SPEED_NORM_LIMIT = (.25, .5)                                 # |v|, |w|: the largest axis limit of each block
ACCELERATION_LIMIT = np.array([.5, .5, .5, 1., 1., 1.])      # m/s², rad/s²
# Joint law only: near a singularity a small Cartesian speed can need a large joint speed.
JOINT_VELOCITY_LIMIT, JOINT_ACCELERATION_LIMIT = .5, 2.      # rad/s, rad/s² per joint offset
JOINT_VELOCITY_CEILING = 1.          # rad/s: the arm faults above this joint speed (arm.MAX_JOINT_VELOCITY)

DT_MAX_SEC = .05
EULER_RATIO_LIMIT = .25          # h · max(D/M, sqrt(K/M)) per substep
MAX_SUBSTEPS = 20
MAX_RATE = MAX_SUBSTEPS * EULER_RATIO_LIMIT / DT_MAX_SEC     # 100 1/s


def six(values, label):
    values = np.asarray(values, dtype=float)
    if values.shape != (6,) or not np.isfinite(values).all():
        raise ValueError(f'{label} must contain six finite values')
    return values


@dataclass(frozen=True)
class Gains:
    mass: np.ndarray
    damping: np.ndarray
    stiffness: np.ndarray
    spring_force_limit: np.ndarray
    regularization: float = DEFAULT_REGULARIZATION      # ε, joint law only

    def rate(self):
        """Fastest mode per axis [1/s]: the explicit integration budget."""
        return np.maximum(self.damping / self.mass, np.sqrt(self.stiffness / self.mass))

    def blend(self, target, weight):
        mix = lambda a, b: (1. - weight) * a + weight * b
        return Gains(mix(self.mass, target.mass), mix(self.damping, target.damping),
                     mix(self.stiffness, target.stiffness),
                     mix(self.spring_force_limit, target.spring_force_limit),
                     float(mix(self.regularization, target.regularization)))

    def equals(self, other):
        return (all(np.array_equal(a, b) for a, b in zip(self.as_tuple(), other.as_tuple()))
                and self.regularization == other.regularization)

    def as_tuple(self):
        return self.mass, self.damping, self.stiffness, self.spring_force_limit

    def joint_terms(self):
        """(M_0, D_0, k_r, τ_r): regularization mass and damping, joint spring and its limit.

        Scaled from the mean rotation gains (same units as joint space), so M_0 : D_0
        matches the rotation M : D. The joint spring is ε·sat(k_r·Δq, τ_r).
        """
        rotation = slice(3, 6)
        mean = lambda v: float(np.mean(v[rotation]))
        return (self.regularization * mean(self.mass), self.regularization * mean(self.damping),
                mean(self.stiffness), mean(self.spring_force_limit))


def validate_gains(mass=DEFAULT_MASS, damping=DEFAULT_DAMPING, stiffness=DEFAULT_STIFFNESS,
                   spring_force_limit=DEFAULT_SPRING_FORCE_LIMIT, regularization=DEFAULT_REGULARIZATION):
    mass, damping = six(mass, 'mass'), six(damping, 'damping')
    stiffness, limit = six(stiffness, 'stiffness'), six(spring_force_limit, 'spring_force_limit')
    if np.any(mass <= 0) or np.any(damping <= 0):
        raise ValueError('mass and damping must be positive')
    if np.any(stiffness < 0):
        raise ValueError('stiffness must be zero or positive')
    if np.any(limit <= 0):
        raise ValueError('spring_force_limit must be positive')
    try:
        regularization = float(regularization)
    except (TypeError, ValueError):
        raise ValueError('joint_regularization must be a number') from None
    low, high = REGULARIZATION_RANGE
    if not low <= regularization <= high:       # also rejects nan
        raise ValueError(f'joint_regularization must be in [{low:g}, {high:g}]')
    gains = Gains(mass.copy(), damping.copy(), stiffness.copy(), limit.copy(), regularization)
    if np.max(gains.rate()) > MAX_RATE:
        raise ValueError(f'D/M or sqrt(K/M) above {MAX_RATE:g} 1/s exceeds the integration '
                         'budget; increase M or reduce D/K')
    return gains


@dataclass(frozen=True)
class Limits:
    """Motion limits of the offset velocity Δv (control-point axes) and, joint law, of Δq̇."""
    velocity: np.ndarray                 # m/s, rad/s per axis; |v|, |w| are capped at the block's largest
    acceleration: np.ndarray             # m/s², rad/s² per axis
    joint_velocity: float = JOINT_VELOCITY_LIMIT
    joint_acceleration: float = JOINT_ACCELERATION_LIMIT

    def speed_norm(self):
        return float(np.max(self.velocity[:3])), float(np.max(self.velocity[3:]))


def validate_limits(velocity_limit=VELOCITY_LIMIT, acceleration_limit=ACCELERATION_LIMIT,
                    joint_velocity_limit=JOINT_VELOCITY_LIMIT, joint_acceleration_limit=JOINT_ACCELERATION_LIMIT):
    velocity, acceleration = six(velocity_limit, 'velocity_limit'), six(acceleration_limit, 'acceleration_limit')
    if np.any(velocity <= 0) or np.any(acceleration <= 0):
        raise ValueError('velocity_limit and acceleration_limit must be positive')
    try:
        joint_velocity, joint_acceleration = float(joint_velocity_limit), float(joint_acceleration_limit)
    except (TypeError, ValueError):
        raise ValueError('joint_velocity_limit and joint_acceleration_limit must be numbers') from None
    if not 0 < joint_velocity <= JOINT_VELOCITY_CEILING:      # also rejects nan
        raise ValueError(f'joint_velocity_limit must be in (0, {JOINT_VELOCITY_CEILING:g}] rad/s '
                         '(the arm faults above that joint speed)')
    if not 0 < joint_acceleration < math.inf:
        raise ValueError('joint_acceleration_limit must be positive and finite')
    return Limits(velocity.copy(), acceleration.copy(), joint_velocity, joint_acceleration)


DEFAULT_LIMITS = validate_limits()


def deadband(values, width):
    values = np.asarray(values, dtype=float)
    return np.sign(values) * np.maximum(np.abs(values) - width, 0.)


class LowPass:
    """Second-order Butterworth low-pass on a six-vector, exact for the actual sample interval.

    Each step holds the sample over the interval (zero-order hold), so irregular
    arrival times do not change the cutoff. A gap longer than `max_gap` (or the first
    sample) restarts at the sample.
    """

    def __init__(self, cutoff_hz, max_gap):
        if not math.isfinite(cutoff_hz) or cutoff_hz <= 0:
            raise ValueError('filter cutoff must be positive')
        self.cutoff, self.max_gap = float(cutoff_hz), float(max_gap)
        self.value, self.rate, self.at = None, None, -math.inf

    def reset(self, value, at):
        self.value, self.at = np.array(value, dtype=float), at
        self.rate = np.zeros_like(self.value)

    def __call__(self, sample, at):
        dt = at - self.at
        if self.value is None or not 0 < dt <= self.max_gap:
            self.reset(sample, at)
            return self.value.copy()
        # ÿ + √2·ω·ẏ + ω²·y = ω²·u with u constant over dt: poles −σ ± jσ, σ = ω/√2.
        omega = 2. * math.pi * self.cutoff
        sigma = omega / math.sqrt(2.)
        decay, c, s = math.exp(-sigma * dt), math.cos(sigma * dt), math.sin(sigma * dt)
        error = self.value - np.asarray(sample, dtype=float)
        value = sample + decay * ((c + s) * error + s / sigma * self.rate)
        self.rate = decay * (-omega * omega / sigma * s * error + (c - s) * self.rate)
        self.value, self.at = np.asarray(value, dtype=float), at
        return self.value.copy()


class OscillationDetector:
    """Detects a sustained fast oscillation of a six-vector (the raw wrench).

    Each component is band-passed (first-order high-pass `highpass_hz`, first-order
    low-pass `lowpass_hz`), which removes hand pushes and the sample-to-sample jitter
    of the force estimate. A swing is a move from beyond −threshold to beyond
    +threshold or back. `count` swings of one component within `window` seconds is
    an oscillation.
    """

    def __init__(self, threshold, highpass_hz=3., lowpass_hz=15., window=2., count=24, max_gap=.1):
        self.threshold = six(threshold, 'oscillation threshold')
        if (np.any(self.threshold <= 0) or not 0 < highpass_hz < lowpass_hz or window <= 0 or count < 2):
            raise ValueError('invalid oscillation detector settings')
        self.highpass, self.lowpass = float(highpass_hz), float(lowpass_hz)
        self.window, self.count, self.max_gap = float(window), int(count), max_gap
        self.reset()

    def reset(self):
        self.slow, self.band, self.at = None, np.zeros(6), -math.inf
        self.side = np.zeros(6, dtype=int)
        self.swings = [[] for _ in range(6)]

    def __call__(self, sample, at):
        """Feed one sample; returns (component index, frequency [Hz]) or None."""
        sample = np.asarray(sample, dtype=float)
        dt = at - self.at
        if self.slow is None or not 0 < dt <= self.max_gap:
            self.reset()
            self.slow, self.at = sample.copy(), at
            return None
        self.slow = self.slow - math.expm1(-2. * math.pi * self.highpass * dt) * (sample - self.slow)
        self.band = self.band - math.expm1(-2. * math.pi * self.lowpass * dt) * (sample - self.slow - self.band)
        self.at = at
        found = None
        for i in np.flatnonzero(np.abs(self.band) > self.threshold):
            side = 1 if self.band[i] > 0 else -1
            if side == -self.side[i]:
                self.swings[i].append(at)
            self.side[i] = side
        for i, times in enumerate(self.swings):
            while times and at - times[0] > self.window:
                times.pop(0)
            if len(times) >= self.count and found is None:
                found = (i, (len(times) - 1) / (2. * (times[-1] - times[0])))
        return found


def spring_force(offset, gains):
    """sat(K · log(T_Δ), F_sat), per component."""
    if not np.any(gains.stiffness):
        return np.zeros(6)
    limit = gains.spring_force_limit
    return np.clip(gains.stiffness * se3_log(offset), -limit, limit)


def integrate(offset, velocity, wrench, gains, dt, ramp=1., axes=None, limits=DEFAULT_LIMITS):
    """Advance (T_Δ, Δv) by dt with bounded semi-implicit Euler substeps.

    Disabled axes get no force, no spring force and no velocity. `ramp` (0..1) scales
    the external and spring force after enable.
    """
    if not math.isfinite(dt) or not 0 < dt <= DT_MAX_SEC:
        raise ValueError('invalid integration dt')
    count = max(1, math.ceil(dt * float(np.max(gains.rate())) / EULER_RATIO_LIMIT))
    if count > MAX_SUBSTEPS:
        raise ValueError('integration substep budget exceeded')
    mask = np.ones(6, dtype=bool) if axes is None else np.asarray(axes, dtype=bool)
    if mask.shape != (6,):
        raise ValueError('expected six axis selections')
    h, offset, velocity = dt / count, np.array(offset, dtype=float), np.array(velocity, dtype=float)
    wrench = np.where(mask, wrench, 0.)
    velocity[~mask] = 0.
    with np.errstate(over='raise', invalid='raise', divide='raise'):
        for _ in range(count):
            spring = np.where(mask, spring_force(offset, gains), 0.)
            acceleration = np.clip((ramp * (wrench - spring) - gains.damping * velocity) / gains.mass,
                                   -limits.acceleration, limits.acceleration)
            goal = np.clip(velocity + acceleration * h, -limits.velocity, limits.velocity)
            for start, cap in zip((0, 3), limits.speed_norm()):
                block = slice(start, start + 3)
                goal[block] *= min(1., cap / max(np.linalg.norm(goal[block]), 1e-15))
                delta = goal[block] - velocity[block]
                # After the norm projection, re-limit acceleration along the feasible segment.
                scale = min(1., float(np.min(limits.acceleration[block] * h /
                                             np.maximum(np.abs(delta), 1e-15))))
                velocity[block] += scale * delta
            velocity[~mask] = 0.
            offset = offset @ se3_exp(velocity * h)
    if not np.isfinite(offset).all() or not np.isfinite(velocity).all():
        raise ValueError('nonfinite integration result')
    return offset, velocity


def _scale_to(limit, value):
    """Largest s in [0, 1] with |s·value| <= limit (elementwise)."""
    return min(1., float(np.min(limit / np.maximum(np.abs(value), 1e-15))))


def _velocity_scale(cartesian, joint, limits):
    scale = min(_scale_to(limits.velocity, cartesian), _scale_to(limits.joint_velocity, joint))
    for start, cap in zip((0, 3), limits.speed_norm()):
        scale = min(scale, _scale_to(cap, np.linalg.norm(cartesian[start:start + 3])))
    return scale


def integrate_joint(delta_q, delta_qdot, wrench, gains, jacobian, error, dt, ramp=1., limits=DEFAULT_LIMITS):
    """Advance the joint offset (Δq, Δq̇) by dt; returns the new (Δq, Δq̇).

    jacobian: control-point Jacobian in the control point's own axes (twist = J·q̇),
    taken at the command at the start of the cycle and held for the cycle.
    error: e = log(FK(q_ref)⁻¹·FK(q_cmd)) at the start of the cycle; advanced linearly
    (e += J·h·Δq̇) inside the cycle. wrench: F_ext at the control point.

    Each substep is linearly implicit (stable for any positive M_q, D_q):
        (M_q + h·D_q + h²·g·K_t)·Δq̇⁺ = M_q·Δq̇ + h·g·(Jᵀ(F − sat(K·e)) − ε·sat(k_r·Δq))
    K_t holds only the unsaturated spring components. Then the offset velocity, and
    after it the change of velocity, are scaled as a whole (direction kept) to the
    Cartesian and joint limits. All six axes are active.
    """
    if not math.isfinite(dt) or not 0 < dt <= DT_MAX_SEC:
        raise ValueError('invalid integration dt')
    count = max(1, math.ceil(dt * float(np.max(gains.rate())) / EULER_RATIO_LIMIT))
    if count > MAX_SUBSTEPS:
        raise ValueError('integration substep budget exceeded')
    J = np.asarray(jacobian, dtype=float)
    if J.shape != (6, 6) or not np.isfinite(J).all():
        raise ValueError('expected a finite 6x6 Jacobian')
    h, eye = dt / count, np.eye(6)
    position, velocity = np.array(delta_q, dtype=float), np.array(delta_qdot, dtype=float)
    error, wrench = np.array(error, dtype=float), np.asarray(wrench, dtype=float)
    regular_mass, regular_damping, joint_stiffness, joint_limit = gains.joint_terms()
    epsilon = gains.regularization
    mass = J.T @ (gains.mass[:, None] * J) + regular_mass * eye
    damping = J.T @ (gains.damping[:, None] * J) + regular_damping * eye
    with np.errstate(over='raise', invalid='raise', divide='raise'):
        for _ in range(count):
            spring = gains.stiffness * error
            tangent = np.where(np.abs(spring) < gains.spring_force_limit, gains.stiffness, 0.)
            spring = np.clip(spring, -gains.spring_force_limit, gains.spring_force_limit)
            joint_spring = joint_stiffness * position
            joint_tangent = np.where(np.abs(joint_spring) < joint_limit, joint_stiffness, 0.)
            joint_spring = np.clip(joint_spring, -joint_limit, joint_limit)
            matrix = (mass + h * damping +
                      h * h * ramp * (J.T @ (tangent[:, None] * J) + epsilon * np.diag(joint_tangent)))
            rhs = mass @ velocity + h * ramp * (J.T @ (wrench - spring) - epsilon * joint_spring)
            goal = np.linalg.solve(matrix, rhs)
            goal *= _velocity_scale(J @ goal, goal, limits)
            change = goal - velocity
            velocity = velocity + change * min(_scale_to(limits.acceleration * h, J @ change),
                                               _scale_to(limits.joint_acceleration * h, change))
            position = position + h * velocity
            error = error + h * (J @ velocity)
    if not np.isfinite(position).all() or not np.isfinite(velocity).all():
        raise ValueError('nonfinite integration result')
    return position, velocity


def singular_value(jacobian, gains):
    """σ_min = sqrt(λ_min(JᵀDJ) / d_r): the weakest direction's transmission (1 when normal).

    Below sqrt(ε) that direction is governed by the joint regularization.
    """
    J = np.asarray(jacobian, dtype=float)
    weighted = J.T @ (gains.damping[:, None] * J)
    smallest = float(np.linalg.eigvalsh(.5 * (weighted + weighted.T))[0])
    return math.sqrt(max(smallest, 0.) / float(np.mean(gains.damping[3:])))


def smoothstep(u):
    u = min(max(u, 0.), 1.)
    return u * u * (3. - 2. * u)
