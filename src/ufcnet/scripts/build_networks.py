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
from src.ufcnet import build_graphs
import pandas as pd


def parse_args():
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(
        description="Build network graphs from fight data"
    )
    parser.add_argument(
        "--input",
        type=str,
        default=str(DATA_PROCESSED / "ufc_clean.csv"),
        help="Path to cleaned UFC data CSV (default: data/processed/ufc_clean.csv)"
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

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # Step 1: Load cleaned UFC data
    log("\nStep 1/5: Loading cleaned UFC data...")
    df = pd.read_csv(args.input)
    log(f"Loaded {len(df):,} fights")

    # Step 2: Build fights table
    log("\nStep 2/5: Building fight-level table...")
    fights = build_graphs.build_fights_table(df)

    # Save fights table
    fights_file = output_dir / "fights.csv"
    fights.to_csv(fights_file, index=False)
    log(f"  ✓ Saved fights table: {fights_file}")

    # Step 3: Build rivalry graph (undirected)
    log("\nStep 3/5: Building rivalry graph (undirected)...")
    G_rivalry = build_graphs.build_rivalry_graph(fights)
    build_graphs.print_graph_stats(G_rivalry, "Rivalry Graph")

    # Export rivalry graph
    log("\nExporting rivalry graph...")
    build_graphs.export_graph_gexf(G_rivalry, output_dir / "rivalry.gexf")
    build_graphs.export_graph_gpickle(G_rivalry, output_dir / "rivalry.gpickle")

    # Step 4: Build dominance graph (directed)
    log("\nStep 4/5: Building dominance graph (directed)...")
    G_dominance = build_graphs.build_dominance_graph(fights)
    build_graphs.print_graph_stats(G_dominance, "Dominance Graph")

    # Export dominance graph
    log("\nExporting dominance graph...")
    build_graphs.export_graph_gexf(G_dominance, output_dir / "dominance.gexf")
    build_graphs.export_graph_gpickle(G_dominance, output_dir / "dominance.gpickle")

    # Step 5: Summary
    log("\n" + "="*60)
    log("NETWORK CONSTRUCTION COMPLETE!")
    log("="*60)
    log(f"Output files:")
    log(f"  - {fights_file}")
    log(f"  - {output_dir / 'rivalry.gexf'}")
    log(f"  - {output_dir / 'rivalry.gpickle'}")
    log(f"  - {output_dir / 'dominance.gexf'}")
    log(f"  - {output_dir / 'dominance.gpickle'}")
    log(f"\nGraphs:")
    log(f"  Rivalry: {G_rivalry.number_of_nodes():,} nodes, {G_rivalry.number_of_edges():,} edges")
    log(f"  Dominance: {G_dominance.number_of_nodes():,} nodes, {G_dominance.number_of_edges():,} edges")
    log("="*60 + "\n")


if __name__ == "__main__":
    main()
