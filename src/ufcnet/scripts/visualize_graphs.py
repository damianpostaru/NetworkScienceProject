"""
Quick script to visualize UFC network graphs.

Usage:
    python visualize_graphs.py
"""

import sys
from pathlib import Path

# Add src to path
sys.path.insert(0, str(Path(__file__).resolve().parent))

from src.ufcnet.visualization import (
    load_graph_pickle,
    plot_rivalry_graph,
    plot_dominance_graph,
    plot_degree_distribution
)
from src.ufcnet.config import DATA_PROCESSED, FIGURES, ensure_directories

def main():
    ensure_directories()

    print("Loading graphs...")
    G_rivalry = load_graph_pickle(DATA_PROCESSED / "rivalry.gpickle")
    G_dominance = load_graph_pickle(DATA_PROCESSED / "dominance.gpickle")

    print(f"\nRivalry graph: {G_rivalry.number_of_nodes()} nodes, {G_rivalry.number_of_edges()} edges")
    print(f"Dominance graph: {G_dominance.number_of_nodes()} nodes, {G_dominance.number_of_edges()} edges")

    # Plot rivalry graph (top 200 fighters by degree)
    print("\n1. Plotting rivalry graph (top 200 fighters)...")
    plot_rivalry_graph(
        G_rivalry,
        output_path=FIGURES / "rivalry_graph_top200.png",
        sample=200
    )

    # Plot dominance graph (top 200 fighters)
    print("\n2. Plotting dominance graph (top 200 fighters)...")
    plot_dominance_graph(
        G_dominance,
        output_path=FIGURES / "dominance_graph_top200.png",
        sample=200
    )

    # Plot degree distributions
    print("\n3. Plotting degree distributions...")
    plot_degree_distribution(
        G_rivalry,
        output_path=FIGURES / "rivalry_degree_distribution.png",
        title="Rivalry Graph - Degree Distribution"
    )

    plot_degree_distribution(
        G_dominance,
        output_path=FIGURES / "dominance_degree_distribution.png",
        title="Dominance Graph - Degree Distribution"
    )

    # MODIFIED: Plot FULL graphs (all fighters)
    print("\n4. Plotting FULL rivalry graph (all fighters)...")
    print("   This may take a minute or two...")
    plot_rivalry_graph(
        G_rivalry,
        output_path=FIGURES / "rivalry_graph_full.png",
        figsize=(20, 20),
        sample=None  # MODIFIED: Changed from 200 to None to include all fighters
    )

    print("\n5. Plotting FULL dominance graph (all fighters)...")
    print("   This may take a minute or two...")
    plot_dominance_graph(
        G_dominance,
        output_path=FIGURES / "dominance_graph_full.png",
        figsize=(20, 20),
        sample=None  # MODIFIED: Changed from 200 to None to include all fighters
    )

    print("\n" + "="*60)
    print("Visualizations complete!")
    print("="*60)
    print(f"Output directory: {FIGURES}")
    print("\nGenerated plots:")
    print("  - rivalry_graph_top200.png")
    print("  - dominance_graph_top200.png")
    print("  - rivalry_degree_distribution.png")
    print("  - dominance_degree_distribution.png")
    print("  - rivalry_graph_full.png (MODIFIED: NEW - all fighters)")
    print("  - dominance_graph_full.png (MODIFIED: NEW - all fighters)")
    print("="*60)

if __name__ == "__main__":
    main()
