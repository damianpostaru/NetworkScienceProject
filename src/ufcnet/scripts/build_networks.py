"""
Script to build network graphs from processed fight data.

Constructs rivalry (undirected) and dominance (directed) graphs.
"""

import argparse
from pathlib import Path
import sys

# Add parent directory to path for imports
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from src.ufcnet.config import DATA_PROCESSED, ensure_directories
from src.ufcnet.utils import log, set_seed


def parse_args():
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(
        description="Build network graphs from fight data"
    )
    parser.add_argument(
        "--input",
        type=str,
        default=str(DATA_PROCESSED / "fights.csv"),
        help="Path to processed fights CSV (default: data_processed/fights.csv)"
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default=str(DATA_PROCESSED),
        help="Directory for output graph files (default: data_processed/)"
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed for reproducibility (default: 42)"
    )
    return parser.parse_args()


def main():
    """Main network construction pipeline."""
    args = parse_args()
    set_seed(args.seed)
    ensure_directories()

    log("Starting network construction pipeline...")
    log(f"Input file: {args.input}")
    log(f"Output directory: {args.output_dir}")

    # TODO: Phase 2 - Implement network construction
    # 1. Load fights.csv
    # 2. Build rivalry graph using build_graphs.build_rivalry_graph()
    # 3. Build dominance graph using build_graphs.build_dominance_graph()
    # 4. Export graphs to .gexf and .gpickle formats
    # 5. Print basic graph statistics

    log("Network construction complete! (implementation pending)")


if __name__ == "__main__":
    main()
