"""Per-cycle CSV recording of the admittance node (run.json + admittance.csv)."""
import csv
import json

import numpy as np

from dual_crx_admittance.frames import pose_vector, se3_log

AXES = ('x', 'y', 'z', 'rx', 'ry', 'rz')
JOINTS = tuple(f'J{i}' for i in range(1, 7))
GROUPS = (
    ('wrench_flange', AXES),      # raw controller estimate at the flange, flange axes
    ('tare', AXES),               # bias removed (tare at enable), at the control point
    ('wrench', AXES),             # filtered, tare removed, at the control point, control-point axes
    ('effective', AXES),          # after the deadband: the admittance input
    ('offset_velocity', AXES),    # Δv, control-point axes
    ('offset', AXES),             # log(T_Δ)
    ('command_pose', AXES),       # x_cmd: world position + rotation vector
    ('reference_pose', AXES),
    ('measured_pose', AXES),
    ('q_cmd', JOINTS),
    ('qdot_cmd', JOINTS),         # empty when positions only were sent
    ('q_measured', JOINTS),
    ('q_ref', JOINTS),            # joint law only (empty for the cartesian law)
    ('delta_q', JOINTS),          # joint law: Δq, Δq̇
    ('delta_qdot', JOINTS),
)


class Recorder:
    def __init__(self, directory, metadata):
        self.directory = directory
        (directory / 'run.json').write_text(json.dumps(metadata, indent=2, default=str))
        self.file = (directory / 'admittance.csv').open('w', newline='')
        self.writer = csv.writer(self.file)
        self.writer.writerow(['time', 'side', 'law', 'state', 'mode', 'wall', 'sigma_min'] +
                             [f'{group}_{axis}' for group, axes in GROUPS for axis in axes])

    def row(self, now, arm, candidate):
        def values(v):
            return [''] * 6 if v is None else [f'{float(x):.7g}' for x in np.asarray(v).ravel()]
        reference_pose = candidate.reference_pose
        sigma = '' if candidate.sigma_min is None else f'{candidate.sigma_min:.5g}'
        self.writer.writerow(
            [f'{now:.6f}', arm.side, arm.law, arm.state, arm.mode or '', candidate.wall, sigma] +
            values(arm.raw) + values(arm.tare_control()) + values(arm.control_wrench) + values(arm.effective) +
            values(candidate.velocity) + values(se3_log(candidate.offset)) +
            values(pose_vector(candidate.pose)) +
            values(None if reference_pose is None else pose_vector(reference_pose)) +
            values(None if arm.actual_pose is None else pose_vector(arm.actual_pose)) +
            values(candidate.q) + values(candidate.qdot) + values(arm.q) +
            values(candidate.q_reference) + values(candidate.delta_q) + values(candidate.delta_qdot))

    def flush(self):
        self.file.flush()

    def close(self):
        if not self.file.closed:
            self.file.close()
