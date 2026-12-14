import math
from dataclasses import replace

import pytest

from dual_crx_admittance.sim import (
    SimConfig, critical_stiffness, linear_critical_stiffness, main, oscillation, simulate, stable)


def test_linear_prediction_tends_to_the_massless_rule():
    assert linear_critical_stiffness(1e-4, 100., .14) == pytest.approx(math.pi / 2 * 100. / .14, rel=1e-3)
    # Mass only adds phase lag: the boundary drops.
    assert linear_critical_stiffness(20., 100., .14) < linear_critical_stiffness(1., 100., .14)


@pytest.mark.parametrize('damping', [100., 400.])
def test_contact_stability_boundary_scales_with_damping_over_delay(damping):
    config = SimConfig(damping=damping, delay=.14)
    linear = linear_critical_stiffness(config.mass, damping, config.delay)
    assert stable(replace(config, contact_stiffness=.5 * linear))
    amplitude, reversals = oscillation(simulate(replace(config, contact_stiffness=3. * linear)))
    assert amplitude > .005 and reversals > 0


def test_longer_delay_lowers_the_boundary():
    fast, slow = (critical_stiffness(SimConfig(delay=t)) for t in (.14, .18))
    assert slow < fast


def test_cli_writes_a_run_folder(tmp_path):
    directory = main(['--delays', '.14', '--masses', '20', '--dampings', '100', '--output-dir', str(tmp_path)])
    assert {p.name for p in directory.iterdir()} >= {'boundary.csv', 'summary.md', 'boundary.png', 'run.json'}
    assert directory.parent == tmp_path.resolve()


def test_joint_law_contact_boundary_not_below_the_cartesian_law(description):
    from dual_crx_admittance.sim_joint import critical_contact, make_gains
    gains = make_gains(damping=[100.] * 3 + [30.] * 3)
    cartesian = critical_contact(description, 'cartesian', gains, .14, iterations=5)
    joint = critical_contact(description, 'joint', gains, .14, iterations=5)
    assert joint >= .95 * cartesian           # the regularization only adds mass and damping
