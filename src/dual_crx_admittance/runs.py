"""Run directories of this package: <package>/runs/<YYYYmmdd_HHMMSS>_<label>/.

Same rules as dual_crx_control.runs, but this package's own runs/ folder (git-ignored).
DUAL_CRX_ADMITTANCE_RUNS_DIR overrides the root; without a source checkout the
fallback is ./runs in the working directory.
"""
import os
from pathlib import Path

from dual_crx_control.runs import new_run_dir as _new_run_dir

RUNS_DIR_ENV = 'DUAL_CRX_ADMITTANCE_RUNS_DIR'


def runs_root():
    override = os.environ.get(RUNS_DIR_ENV)
    if override:
        return Path(override).expanduser().resolve()
    package = Path(__file__).resolve().parents[2]   # the install symlinks back to src/
    if (package / 'package.xml').is_file():
        return package / 'runs'
    return Path.cwd() / 'runs'


def new_run_dir(label, parent=None, now=None):
    return _new_run_dir(label, parent=parent or runs_root(), now=now)
