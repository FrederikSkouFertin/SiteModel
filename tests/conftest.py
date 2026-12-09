import os
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]

# The code base still resolves data paths relative to the working directory and
# is not an installed package yet. Remove both once paths are centralised and
# the project is pip-installable.
sys.path.insert(0, str(REPO_ROOT))
os.chdir(REPO_ROOT)


def pytest_addoption(parser):
    parser.addoption(
        "--update-baselines",
        action="store_true",
        default=False,
        help="Overwrite the regression baselines with the current results instead of comparing.",
    )
