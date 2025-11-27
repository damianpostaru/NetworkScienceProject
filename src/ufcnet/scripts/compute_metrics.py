"""
Script to compute network metrics and detect communities.

Calculates global statistics, node-level centralities, and community structure.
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
        description="Compute network metrics and detect communities"
    )
    parser.add_argument(
        "--rivalry-graph",
        type=str,
        default=str(DATA_PROCESSED / "rivalry.gpickle"),
        help="Path to rivalry graph file (default: data_processed/rivalry.gpickle)"
    )
    parser.add_argument(
        "--dominance-graph",
        type=str,
        default=str(DATA_PROCESSED / "dominance.gpickle"),
        help="Path to dominance graph file (default: data_processed/dominance.gpickle)"
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default=str(DATA_PROCESSED),
        help="Directory for output metric files (default: data_processed/)"
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed for reproducibility (default: 42)"
    )
    return parser.parse_args()


def main():
    """Main metrics computation pipeline."""
    args = parse_args()
    set_seed(args.seed)
    ensure_directories()

    log("Starting metrics computation pipeline...")
    log(f"Rivalry graph: {args.rivalry_graph}")
    log(f"Dominance graph: {args.dominance_graph}")
    log(f"Output directory: {args.output_dir}")

    # TODO: Phase 3 - Implement metrics computation
    # 1. Load graphs from .gpickle files
    # 2. Compute global statistics using metrics_static.global_stats()
    # 3. Compute node centralities using metrics_static.compute_centralities_rivalry()
    # 4. Detect communities using metrics_static.detect_communities()
    # 5. Save results to CSVs: global_stats.json, centralities.csv, communities.csv

    log("Metrics computation complete! (implementation pending)")


if __name__ == "__main__":
    main()
