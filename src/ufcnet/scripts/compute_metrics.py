"""
Script to compute network metrics and detect communities.

Calculates global statistics, node-level centralities, and community structure.
"""

import argparse
from pathlib import Path
import sys

# Add parent directory to path for imports
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from src.ufcnet.config import DATA_PROCESSED, RESULTS, ensure_directories
from src.ufcnet.utils import log, set_seed
from src.ufcnet import metrics_static
import pickle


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
        default=str(RESULTS),
        help="Directory for output metric files (default: results/)"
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

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # Step 1: Load graphs
    log("\nStep 1/6: Loading graphs...")
    with open(args.rivalry_graph, 'rb') as f:
        G_rivalry = pickle.load(f)
    log(f"  Loaded rivalry graph: {G_rivalry.number_of_nodes()} nodes, {G_rivalry.number_of_edges()} edges")

    with open(args.dominance_graph, 'rb') as f:
        G_dominance = pickle.load(f)
    log(f"  Loaded dominance graph: {G_dominance.number_of_nodes()} nodes, {G_dominance.number_of_edges()} edges")

    # Step 2: Compute global statistics for rivalry graph
    log("\nStep 2/6: Computing global statistics for rivalry graph...")
    stats_rivalry = metrics_static.global_stats(G_rivalry, "Rivalry Graph")
    rivalry_stats_file = output_dir / "global_stats_rivalry.json"
    metrics_static.save_global_stats(stats_rivalry, rivalry_stats_file)

    # Step 3: Compute global statistics for dominance graph
    log("\nStep 3/6: Computing global statistics for dominance graph...")
    stats_dominance = metrics_static.global_stats(G_dominance, "Dominance Graph")
    dominance_stats_file = output_dir / "global_stats_dominance.json"
    metrics_static.save_global_stats(stats_dominance, dominance_stats_file)

    # Step 4: Compute centralities
    log("\nStep 4/6: Computing centrality measures...")
    centralities_rivalry = metrics_static.compute_centralities_rivalry(G_rivalry)
    centralities_dominance = metrics_static.compute_centralities_dominance(G_dominance)

    # Merge centralities
    centralities = metrics_static.merge_centralities(centralities_rivalry, centralities_dominance)

    # Save centralities
    centralities_file = output_dir / "centralities.csv"
    centralities.to_csv(centralities_file, index=False)
    log(f"  ✓ Saved centralities: {centralities_file}")

    # Step 5: Detect communities (on rivalry graph - undirected)
    log("\nStep 5/6: Detecting communities...")
    node_to_comm, modularity = metrics_static.detect_communities(G_rivalry, algorithm='louvain', seed=args.seed)

    # Convert to DataFrame
    communities = metrics_static.communities_to_df(node_to_comm)

    # Save communities
    communities_file = output_dir / "communities.csv"
    communities.to_csv(communities_file, index=False)
    log(f"  ✓ Saved communities: {communities_file}")

    # Step 6: Analyze communities
    log("\nStep 6/6: Analyzing community structure...")
    comm_stats = metrics_static.analyze_communities(G_rivalry, node_to_comm)

    # Save community stats
    comm_stats_file = output_dir / "community_stats.csv"
    comm_stats.to_csv(comm_stats_file, index=False)
    log(f"  ✓ Saved community statistics: {comm_stats_file}")

    # Summary
    log("\n" + "="*60)
    log("METRICS COMPUTATION COMPLETE!")
    log("="*60)
    log(f"Output files:")
    log(f"  - {rivalry_stats_file}")
    log(f"  - {dominance_stats_file}")
    log(f"  - {centralities_file}")
    log(f"  - {communities_file}")
    log(f"  - {comm_stats_file}")
    log(f"\nKey results:")
    log(f"  Rivalry graph - Clustering: {stats_rivalry.get('avg_clustering', 'N/A'):.4f}" if stats_rivalry.get('avg_clustering') else "")
    log(f"  Dominance graph - Reciprocity: {stats_dominance.get('reciprocity', 'N/A'):.4f}" if stats_dominance.get('reciprocity') else "")
    log(f"  Communities detected: {len(comm_stats)}")
    log(f"  Modularity: {modularity:.4f}")
    log("="*60 + "\n")


if __name__ == "__main__":
    main()
