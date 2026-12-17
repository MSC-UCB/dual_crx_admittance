"""Shared fixtures: the real dual-arm URDF, a home pose and a pose comparison."""
import math

import pytest

from dual_crx_admittance import sim_joint


@pytest.fixture(scope='session')
def description():
    return sim_joint.load_description()


# A well-conditioned pose inside the joint limits (radians), the same for both arms.
HOME = {'left': sim_joint.HOME.copy(), 'right': sim_joint.HOME.copy()}


def assert_pose_close(a, b, position=1e-5, angle=1e-5):
    from dual_crx_admittance.frames import pose_difference
    distance, rotation = pose_difference(a, b)
    assert distance < position and rotation < angle, (distance, math.degrees(rotation))
