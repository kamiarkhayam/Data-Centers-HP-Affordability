# -*- coding: utf-8 -*-
"""
Repository path configuration. All paths are relative to the repository root.
Override REPO_ROOT via environment variable REPO_ROOT if needed.
"""
from pathlib import Path
import os

# Repository root: directory containing this config.py
REPO_ROOT = Path(os.environ.get("REPO_ROOT", str(Path(__file__).resolve().parent)))

# Data directories (all under repo root)
DATA_DIR = REPO_ROOT / "data"
DATA_BASE = DATA_DIR / "base"           # Base 20-week and 52-week SQLite files
DATA_TABLES = DATA_DIR / "tables"       # 26-season demand tables
DATA_TABLES_52 = DATA_DIR / "tables_52_week"  # 52-season demand tables (four scenarios only)
DATA_AUXILIARY = DATA_DIR / "auxiliary"  # Optional small inputs (e.g. DCA temperature)
OUTPUT_DIR = REPO_ROOT / "outputs"      # Generated outputs (plots, CSVs, scenario DBs)

# Solved scenario databases (output of TEMOA runs); override via --db-root in BCA/NPV scripts
SOLVED_CASES_DIR = REPO_ROOT / "outputs" / "solved_cases"
