"""
Configuration module for UFC Network Analysis project.

Defines all project-level paths and constants.
"""

from pathlib import Path

# Project root is two levels up from this file (src/ufcnet/config.py -> project root)
PROJECT_ROOT = Path(__file__).resolve().parents[2]

# Data directories
DATA_RAW = PROJECT_ROOT / "data/raw"
DATA_PROCESSED = PROJECT_ROOT / "data/processed"

# Output directories
FIGURES = PROJECT_ROOT / "figures"
REPORTS = PROJECT_ROOT / "reports"
SLIDES = PROJECT_ROOT / "slides"
RESULTS = PROJECT_ROOT / "results"

# Ensure directories exist
def ensure_directories():
    """Create all necessary directories if they don't exist."""
    for directory in [DATA_RAW, DATA_PROCESSED, FIGURES, REPORTS, SLIDES, RESULTS]:
        directory.mkdir(parents=True, exist_ok=True)