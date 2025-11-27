"""
Data loading and parsing functions for UFC Network Analysis project.

Handles downloading raw data from Kaggle and loading/parsing UFC fight datasets.
"""

import pandas as pd
from pathlib import Path

from src.ufcnet.config import DATA_RAW


def load_raw_ufc(path=None):
    """
    Load the raw UFC master dataset.

    Args:
        path: Path to the ufc-master.csv file. If None, uses default from config.

    Returns:
        pandas.DataFrame: Raw UFC fight data

    Raises:
        FileNotFoundError: If the specified file does not exist
    """
    if path is None:
        path = DATA_RAW / "ufc-master.csv"
    else:
        path = Path(path)

    if not path.exists():
        raise FileNotFoundError(f"UFC dataset not found at: {path}")

    df = pd.read_csv(path)
    return df


def parse_dates(df):
    """
    Parse date columns in the UFC dataset.

    Args:
        df: pandas.DataFrame with a 'Date' column

    Returns:
        pandas.DataFrame: DataFrame with parsed datetime column
    """
    df = df.copy()

    # Parse Date column, handling errors gracefully
    df['Date'] = pd.to_datetime(df['Date'], errors='coerce')

    # Report any parsing failures
    null_dates = df['Date'].isna().sum()
    if null_dates > 0:
        print(f"Warning: {null_dates} date(s) could not be parsed")

    return df


def print_dataset_info(df):
    """
    Print comprehensive information about the dataset.

    Args:
        df: pandas.DataFrame to analyze
    """
    print("\n" + "=" * 60)
    print("DATASET INFORMATION")
    print("=" * 60)

    print(f"\nShape: {df.shape[0]:,} rows × {df.shape[1]} columns")

    print("\nColumn Names and Types:")
    print("-" * 60)
    for col, dtype in df.dtypes.items():
        print(f"  {col:40s} {str(dtype):15s}")

    print("\nMissing Values:")
    print("-" * 60)
    missing = df.isna().sum()
    missing = missing[missing > 0].sort_values(ascending=False)

    if len(missing) == 0:
        print("  No missing values found!")
    else:
        for col, count in missing.items():
            pct = 100 * count / len(df)
            print(f"  {col:40s} {count:6,} ({pct:5.1f}%)")

    print("\nFirst few rows:")
    print("-" * 60)
    print(df.head(3))
    print("=" * 60 + "\n")
