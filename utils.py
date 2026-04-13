"""
utils.py
--------
Shared helper functions used by every module in the NIDS pipeline.
"""

import os
import matplotlib.pyplot as plt
from config import OUTPUT_DIR


def save_fig(name: str) -> None:
    """
    Save the current matplotlib figure to OUTPUT_DIR and close it.

    Parameters
    ----------
    name : str
        Filename (e.g. '01_class_distribution.png').
    """
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    path = os.path.join(OUTPUT_DIR, name)
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"   [SAVED] {path}")


def section(title: str) -> None:
    """Print a top-level section banner."""
    bar = "=" * 70
    print(f"\n{bar}\n  {title}\n{bar}")


def subsection(title: str) -> None:
    """Print a sub-section header."""
    print(f"\n--- {title} ---")
