"""Shared settings and import paths for Project 2.

One folder per rubric card (1_problem_and_split ... 5_saved_model). Every script does
`import p2_setup` first: it adds the stage folders (and Project 1's config.py / load.py)
to Python's import path and holds the settings that all stages share.
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parent / "project1_etl_eda"))
import p1_setup  # noqa: E402,F401  (Project 1: config.py, load.py)

for _d in sorted(ROOT.glob("[0-9]_*")):
    if str(_d) not in sys.path:
        sys.path.insert(0, str(_d))

SEED = 42                      # one seed everywhere -> same result on every run
N_FOLDS = 5
OUT_DIR = ROOT / "ml_output"
OUT_DIR.mkdir(exist_ok=True)
