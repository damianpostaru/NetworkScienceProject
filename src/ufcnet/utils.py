"""
Utility functions for UFC Network Analysis project.

Provides logging, random seed management, and other helper functions.
"""

import random
import numpy as np
from datetime import datetime


def log(msg: str):
    """
    Simple timestamped logging to stdout.

    Args:
        msg: Message to log
    """
    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    print(f"[{timestamp}] {msg}")


def set_seed(seed: int = 42):
    """
    Set random seed for reproducibility across all libraries.

    Args:
        seed: Random seed value (default: 42)
    """
    random.seed(seed)
    np.random.seed(seed)
    log(f"Random seed set to {seed}")
