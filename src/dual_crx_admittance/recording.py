"""Per-cycle CSV recording of the admittance node (run.json + admittance.csv)."""
import csv
import json

import numpy as np

from dual_crx_admittance.frames import pose_vector, se3_log

AXES = ('x', 'y', 'z', 'rx', 'ry', 'rz')
JOINTS = tuple(f'J{i}' for i in range(1, 7))
GROUPS = (
    ('wrench_flange', AXES),      # raw controller estimate at the flange, flange axes
    ('wrench', AXES),             # filtered, at the control point, control-point axes
    ('effective', AXES),          # after the deadband: the admittance input
    ('offset_velocity', AXES),    # Δv, control-point axes
    ('offset', AXES),             # log(T_Δ)
    ('command_pose', AXES),       # x_cmd: world position + rotation vector
    ('reference_pose', AXES),
    ('measured_pose', AXES),
    ('q_cmd', JOINTS),
    ('qdot_cmd', JOINTS),         # empty when positions only were sent
    ('q_measured', JOINTS),
)


class Recorder:
    def __init__(self, directory, metadata):
        self.directory = directory
        (directory / 'run.json').write_text(json.dumps(metadata, indent=2, default=str))
        self.file = (directory / 'admittance.csv').open('w', newline='')
        self.writer = csv.writer(self.file)
        self.writer.writerow(['time', 'side', 'state', 'mode', 'wall'] +
                             [f'{group}_{axis}' for group, axes in GROUPS for axis in axes])

    def row(self, now, arm, candidate, reference_pose):
        def values(v):
            return [''] * 6 if v is None else [f'{float(x):.7g}' for x in np.asarray(v).ravel()]
        self.writer.writerow(
            [f'{now:.6f}', arm.side, arm.state, arm.mode or '', candidate.wall] +
            values(arm.raw) + values(arm.control_wrench) + values(arm.effective) +
            values(candidate.velocity) + values(se3_log(candidate.offset)) +
            values(pose_vector(candidate.pose)) +
            values(None if reference_pose is None else pose_vector(reference_pose)) +
            values(None if arm.actual_pose is None else pose_vector(arm.actual_pose)) +
            values(candidate.q) + values(candidate.qdot) + values(arm.q))

    def flush(self):
        self.file.flush()

    def close(self):
        if not self.file.closed:
            self.file.close()
