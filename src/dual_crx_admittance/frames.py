"""SE(3) helpers, the flange-to-control-point wrench transform and velocity composition.

Six-vectors are [x, y, z, rx, ry, rz]: translation first, rotation second. A twist
[v; w] is the linear velocity of a frame's origin and its angular velocity.
"""
import math

import numpy as np
from scipy.spatial.transform import Rotation


def skew(w):
    x, y, z = w
    return np.array([[0., -z, y], [z, 0., -x], [-y, x, 0.]])


def se3_exp(xi):
    """SE(3) exponential of [rho; phi] (body translation part, rotation vector)."""
    xi = np.asarray(xi, dtype=float)
    rho, phi = xi[:3], xi[3:]
    theta = float(np.linalg.norm(phi))
    s = skew(phi)
    if theta < 1e-4:
        a = .5 - theta**2 / 24. + theta**4 / 720.
        b = 1. / 6. - theta**2 / 120. + theta**4 / 5040.
    else:
        a = (1. - math.cos(theta)) / theta**2
        b = (theta - math.sin(theta)) / theta**3
    result = np.eye(4)
    result[:3, :3] = Rotation.from_rotvec(phi).as_matrix()
    result[:3, 3] = (np.eye(3) + a * s + b * (s @ s)) @ rho
    return result


def se3_log(pose):
    """Inverse of se3_exp for rotations up to pi."""
    pose = np.asarray(pose, dtype=float)
    phi = Rotation.from_matrix(pose[:3, :3]).as_rotvec()
    theta = float(np.linalg.norm(phi))
    s = skew(phi)
    if theta < 1e-4:
        c = 1. / 12. + theta**2 / 720. + theta**4 / 30240.
    else:
        c = (1. - theta * math.sin(theta) / (2. * (1. - math.cos(theta)))) / theta**2
    rho = (np.eye(3) - .5 * s + c * (s @ s)) @ pose[:3, 3]
    return np.concatenate((rho, phi))


def inverse(pose):
    result = np.eye(4)
    rotation = pose[:3, :3].T
    result[:3, :3] = rotation
    result[:3, 3] = -rotation @ pose[:3, 3]
    return result


def pose_difference(a, b):
    """(translation distance [m], rotation angle [rad]) between two poses."""
    relative = inverse(a) @ b
    return (float(np.linalg.norm(b[:3, 3] - a[:3, 3])),
            float(np.linalg.norm(Rotation.from_matrix(relative[:3, :3]).as_rotvec())))


def pose_vector(pose):
    """[x, y, z, rotation vector] of a pose, for logs and recordings."""
    return np.concatenate((pose[:3, 3], Rotation.from_matrix(pose[:3, :3]).as_rotvec()))


def is_pose(pose, tolerance=1e-6):
    pose = np.asarray(pose, dtype=float)
    return (pose.shape == (4, 4) and np.isfinite(pose).all()
            and np.allclose(pose[3], [0., 0., 0., 1.])
            and np.allclose(pose[:3, :3].T @ pose[:3, :3], np.eye(3), atol=tolerance)
            and abs(np.linalg.det(pose[:3, :3]) - 1.) < tolerance)


def wrench_at(wrench, rotation, offset):
    """Move a wrench from frame F to frame C.

    rotation, offset: orientation and origin of C, both expressed in F.
    f_C = Rᵀ f;  τ_C = Rᵀ (τ − r × f).
    """
    wrench = np.asarray(wrench, dtype=float)
    force, torque = wrench[:3], wrench[3:]
    return np.concatenate((rotation.T @ force, rotation.T @ (torque - np.cross(offset, force))))


def command_body_twist(offset, reference_body_twist, offset_velocity):
    """Body twist of x_cmd = x_ref · T_Δ.

    reference_body_twist: twist of x_ref in its own axes; offset_velocity: body twist
    of T_Δ (the admittance state Δv). Returns Ad(T_Δ⁻¹) · V_ref + Δv:
    ω = R_Δᵀ ω_r + Δω;  v = R_Δᵀ (v_r + ω_r × p_Δ) + Δv_lin.
    """
    rotation, position = offset[:3, :3], offset[:3, 3]
    v_r, w_r = reference_body_twist[:3], reference_body_twist[3:]
    return np.concatenate((rotation.T @ (v_r + np.cross(w_r, position)) + offset_velocity[:3],
                           rotation.T @ w_r + offset_velocity[3:]))


def world_twist(pose, body_twist):
    """Body twist -> [linear; angular] in world axes (the geometric Jacobian's convention)."""
    rotation = pose[:3, :3]
    return np.concatenate((rotation @ body_twist[:3], rotation @ body_twist[3:]))


def body_twist(pose, world):
    rotation = pose[:3, :3]
    return np.concatenate((rotation.T @ world[:3], rotation.T @ world[3:]))
