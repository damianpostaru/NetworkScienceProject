"""
Script to preprocess raw UFC data.

Loads raw data, cleans it, creates fighter IDs, and outputs processed datasets.
"""

import argparse
from pathlib import Path
import sys

# Add parent directory to path for imports
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from src.ufcnet.config import DATA_RAW, DATA_PROCESSED, ensure_directories
from src.ufcnet.utils import log, set_seed
from src.ufcnet import data_loading
from src.ufcnet import cleaning


def parse_args():
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(
        description="Preprocess raw UFC data"
    )
    parser.add_argument(
        "--input",
        type=str,
        default=str(DATA_RAW / "ufc-master.csv"),
        help="Path to raw UFC data CSV (default: data_raw/ufc-master.csv)"
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default=str(DATA_PROCESSED),
        help="Directory for processed output files (default: data_processed/)"
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed for reproducibility (default: 42)"
    )
    return parser.parse_args()


def main():
    """Main preprocessing pipeline."""
    args = parse_args()
    set_seed(args.seed)
    ensure_directories()

    log("Starting data preprocessing pipeline...")
    log(f"Input file: {args.input}")
    log(f"Output directory: {args.output_dir}")

    # Step 1: Load raw data
    log("Step 1/6: Loading raw UFC data...")
    df = data_loading.load_raw_ufc(args.input)
    log(f"Loaded {len(df):,} rows")

    # Step 2: Parse dates
    log("\nStep 2/6: Parsing dates...")
    df = data_loading.parse_dates(df)

    # Step 3: Print dataset info
    data_loading.print_dataset_info(df)

    # Step 4: Select relevant columns
    log("\nStep 3/6: Selecting relevant columns...")
    df = cleaning.select_relevant_columns(df)

    # Step 5: Rename columns
    log("\nStep 4/6: Renaming columns to snake_case...")
    df = cleaning.rename_columns(df)

    # Step 6: Add fighter IDs
    log("\nStep 5/6: Creating fighter IDs...")
    df = cleaning.add_fighter_ids(df)

    # Step 7: Build fighter lookup table
    log("\nStep 6/6: Building fighter lookup table...")
    fighters_lookup = cleaning.build_fighters_lookup(df)

    # Save processed files
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    clean_file = output_dir / "ufc_clean.csv"
    lookup_file = output_dir / "fighters_lookup.csv"

    log(f"\nSaving processed data...")
    df.to_csv(clean_file, index=False)
    log(f"  ✓ Saved cleaned dataset: {clean_file}")

    fighters_lookup.to_csv(lookup_file, index=False)
    log(f"  ✓ Saved fighter lookup: {lookup_file}")

    log("\n" + "=" * 60)
    log("PREPROCESSING COMPLETE!")
    log("=" * 60)
    log(f"Output files:")
    log(f"  - {clean_file}")
    log(f"  - {lookup_file}")
    log(f"\nFinal dataset: {len(df):,} rows × {len(df.columns)} columns")
    log("=" * 60 + "\n")


if __name__ == "__main__":
    main()
