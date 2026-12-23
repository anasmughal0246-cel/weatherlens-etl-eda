"""Makes the stage folders importable (Project 1).

Project 1 has one folder per rubric card (1_extract_api, 2_transform_pandas, ...).
Python only searches the folder of the script you run, so every script does
`import p1_setup` first. It adds the project folder and every numbered stage folder
to Python's import path, which is why `import config` and `from load import ...` still work.
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
for _d in [ROOT, *sorted(ROOT.glob("[0-9]_*"))]:
    if str(_d) not in sys.path:
        sys.path.insert(0, str(_d))
