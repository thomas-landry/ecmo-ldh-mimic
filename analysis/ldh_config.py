import os
import sys
from pathlib import Path

DB = os.environ.get("MIMIC_IV_DUCKDB", "")
if not DB:
    sys.exit("Set MIMIC_IV_DUCKDB to the path of the MIMIC-IV v3.1 DuckDB file (see README.md).")
ROOT = Path(__file__).resolve().parents[1]
WORK = ROOT / "outputs"
FIGURES = WORK / "figures"
LDH, BILI = 50954, 50885
