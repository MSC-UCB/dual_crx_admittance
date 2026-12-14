"""Shared fixtures: the real dual-arm URDF and message helpers."""
import math
from pathlib import Path

import numpy as np
import pytest


def description_xml(**mappings):
    import xacro
    from ament_index_python.packages import get_package_share_directory
    path = Path(get_package_share_directory('dual_crx_control')) / 'urdf' / 'dual_crx.urdf.xacro'
    return xacro.process_file(str(path), mappings=mappings).toxml()


@pytest.fixture(scope='session')
def description():
    return description_xml()


# A well-conditioned pose inside the joint limits (radians).
HOME = {'left': np.radians([0., 10., -20., 0., -60., 0.]),
        'right': np.radians([0., 10., -20., 0., -60., 0.])}


def wrench_values(force=(0., 0., 0.), torque=(0., 0., 0.)):
    return tuple(map(float, force)) + tuple(map(float, torque))


def assert_pose_close(a, b, position=1e-5, angle=1e-5):
    from dual_crx_admittance.frames import pose_difference
    distance, rotation = pose_difference(a, b)
    assert distance < position and rotation < angle, (distance, math.degrees(rotation))
