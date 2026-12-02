from pathlib import Path

# ============================================================
# PROJECT DIRECTORY PATHS
# ============================================================

# Identify the root project directory.
PROJECT_ROOT = Path(__file__).resolve().parents[1]

# ------------------------------------------------------------
# DATA DIRECTORIES
# ------------------------------------------------------------

DATA_DIR = PROJECT_ROOT / "data"

RAW_DATA_DIR = DATA_DIR / "raw"
PROCESSED_DATA_DIR = DATA_DIR / "processed"

# Research-question-specific processed data directories.
RQ1_DATA_DIR = PROCESSED_DATA_DIR / "rq1"
RQ2_DATA_DIR = PROCESSED_DATA_DIR / "rq2"
RQ3_DATA_DIR = PROCESSED_DATA_DIR / "rq3"

# Original Adult dataset
RAW_DATA_PATH = RAW_DATA_DIR / "adult.data.txt"

# ------------------------------------------------------------
# RESULTS DIRECTORIES
# ------------------------------------------------------------

RESULTS_DIR = PROJECT_ROOT / "results"

TABLES_DIR = RESULTS_DIR / "tables"
FIGURES_DIR = RESULTS_DIR / "figures"

# ------------------------------------------------------------
# CREATE OUTPUT DIRECTORIES IF THEY DO NOT EXIST
# ------------------------------------------------------------

for directory in [
    PROCESSED_DATA_DIR,
    RQ1_DATA_DIR,
    RQ2_DATA_DIR,
    RQ3_DATA_DIR,
    TABLES_DIR,
    FIGURES_DIR,
]:
    directory.mkdir(parents=True, exist_ok=True)
