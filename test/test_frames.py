import math

import numpy as np
import pytest
from scipy.linalg import expm
from scipy.spatial.transform import Rotation

from dual_crx_admittance.frames import (
    body_twist, command_body_twist, inverse, se3_exp, se3_log, skew, wrench_at, world_twist)


def hat(xi):
    result = np.zeros((4, 4))
    result[:3, :3], result[:3, 3] = skew(xi[3:]), xi[:3]
    return result


@pytest.mark.parametrize('scale', [0., 1e-9, 1e-5, .2, 2., 3.])
def test_exponential_matches_matrix_exponential(scale):
    xi = scale * np.array([.3, -.2, .5, .4, -.7, .2])
    np.testing.assert_allclose(se3_exp(xi), expm(hat(xi)), atol=1e-12)


@pytest.mark.parametrize('scale', [1e-9, 1e-5, .2, 1., 3.])
def test_log_inverts_exponential(scale):
    xi = scale * np.array([.3, -.2, .5, .4, -.7, .2]) / np.linalg.norm([.4, -.7, .2])
    np.testing.assert_allclose(se3_log(se3_exp(xi)), xi, atol=1e-9)


def test_inverse():
    pose = se3_exp([.1, .2, -.3, .5, .1, -.4])
    np.testing.assert_allclose(inverse(pose) @ pose, np.eye(4), atol=1e-12)


def test_wrench_moves_to_offset_control_point():
    # Control point 0.2 m along flange x, rotated 90° about flange z.
    rotation = Rotation.from_euler('z', 90, degrees=True).as_matrix()
    offset = np.array([.2, 0., 0.])
    force = np.array([0., 10., 0.])       # flange y
    torque = np.array([0., 0., 1.])
    moved = wrench_at(np.r_[force, torque], rotation, offset)
    # Flange y is the control point's x; the moment drops by r × f = 2 N·m about z.
    np.testing.assert_allclose(moved[:3], [10., 0., 0.], atol=1e-12)
    np.testing.assert_allclose(moved[3:], [0., 0., -1.], atol=1e-12)


def test_wrench_identity_transform_is_unchanged():
    values = np.array([1., -2., 3., .1, -.2, .3])
    np.testing.assert_allclose(wrench_at(values, np.eye(3), np.zeros(3)), values)


def test_command_twist_matches_finite_difference():
    """Body twist of x_ref(t) · T_Δ(t) equals Ad(T_Δ⁻¹)·V_ref + Δv."""
    reference_body = np.array([.05, -.02, .03, .2, -.1, .3])
    offset_velocity = np.array([.01, .02, -.01, -.05, .1, .02])
    x_ref = se3_exp([.4, .1, .5, .3, .2, -.1])
    offset = se3_exp([.02, -.01, .03, .1, -.2, .05])
    h = 1e-6
    before = x_ref @ offset
    after = (x_ref @ se3_exp(reference_body * h)) @ (offset @ se3_exp(offset_velocity * h))
    numeric = se3_log(inverse(before) @ after) / h
    np.testing.assert_allclose(command_body_twist(offset, reference_body, offset_velocity), numeric, atol=1e-5)


def test_world_and_body_twists_round_trip():
    pose = se3_exp([.4, .1, .5, .3, .2, -.1])
    twist = np.array([.1, .2, .3, .4, .5, .6])
    np.testing.assert_allclose(body_twist(pose, world_twist(pose, twist)), twist, atol=1e-12)
    np.testing.assert_allclose(world_twist(pose, twist)[:3], pose[:3, :3] @ twist[:3])
    assert math.isclose(np.linalg.norm(world_twist(pose, twist)[3:]), np.linalg.norm(twist[3:]))
