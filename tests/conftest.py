"""Test config.

scripts/**/*.py are not part of the installed mhd_surrogate package, but
their computational core functions (as opposed to the CLI/plotting glue) are
worth unit testing directly, so make each scripts/ subdirectory importable as
a plain module directory (e.g. `from check_split import per_timestep_stats`).
"""

import os
import sys
from pathlib import Path

# Ray reads this once, when it is first imported. `init_ray` sets it before
# that, but a test may import Ray itself: under `uv run`, Ray's workers would
# then start in a copy of the repo with an environment of its own, which lacks
# the `ray` extra, and the next test that needs a worker would hang.
os.environ.setdefault("RAY_ENABLE_UV_RUN_RUNTIME_ENV", "0")

SCRIPTS_DIR = Path(__file__).resolve().parent.parent / "scripts"

for subdir in sorted(SCRIPTS_DIR.iterdir()):
    if subdir.is_dir() and not subdir.name.startswith("__"):
        sys.path.insert(0, str(subdir))
