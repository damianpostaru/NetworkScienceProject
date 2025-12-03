"""
Script to generate advanced visualizations for UFC Network Analysis.

Creates 5 key publication-quality plots:
1. Community-colored network graph
2. Win rate vs PageRank scatter plot
3. Model coefficients bar chart
4. Elite vs non-elite comparison
5. Predicted vs actual win rate scatter

Usage:
    cd /path/to/NetworkScienceProject
    PYTHONPATH=/path/to/NetworkScienceProject python src/ufcnet/scripts/generate_advanced_plots.py
"""

import sys
from pathlib import Path
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score

# Add parent directory to path for imports
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from src.ufcnet.config import DATA_PROCESSED, RESULTS, REPORTS, FIGURES, ensure_directories
from src.ufcnet.utils import log
from src.ufcnet import advanced_visualizations as adv_viz


def main():
    """Generate all advanced visualizations."""
    ensure_directories()

    log("=" * 70)
    log("GENERATING ADVANCED VISUALIZATIONS")
    log("=" * 70)

    # Create output directory
    output_dir = FIGURES / "analysis"
    output_dir.mkdir(parents=True, exist_ok=True)
    log(f"\nOutput directory: {output_dir}")

    # ========================================================================
    # LOAD DATA
    # ========================================================================
    log("\n" + "=" * 70)
    log("LOADING DATA")
    log("=" * 70)

    # Load rivalry graph
    log("\n1. Loading rivalry graph...")
    rivalry_graph_path = DATA_PROCESSED / "rivalry.gpickle"
    G_rivalry = adv_viz.load_graph_pickle(rivalry_graph_path)
    log(f"   ✓ Loaded: {G_rivalry.number_of_nodes()} nodes, {G_rivalry.number_of_edges()} edges")

    # Load communities
    log("\n2. Loading communities...")
    communities_df = pd.read_csv(RESULTS / "communities.csv")
    log(f"   ✓ Loaded: {len(communities_df)} fighters, {communities_df['community_id'].nunique()} communities")

    # Load performance data
    log("\n3. Loading fighter performance...")
    performance_df = pd.read_csv(RESULTS / "fighters_performance.csv")
    log(f"   ✓ Loaded: {len(performance_df)} fighters")

    # Load merged data
    log("\n4. Loading merged dataset...")
    merged_df = pd.read_csv(RESULTS / "fighters_merged.csv")
    log(f"   ✓ Loaded: {len(merged_df)} fighters × {len(merged_df.columns)} features")

    # Load model coefficients
    log("\n5. Loading model coefficients...")
    coefficients_df = pd.read_csv(REPORTS / "model_coefficients_winrate.csv")
    log(f"   ✓ Loaded: {len(coefficients_df)} features")

    # ========================================================================
    # GENERATE VISUALIZATIONS
    # ========================================================================
    log("\n" + "=" * 70)
    log("GENERATING VISUALIZATIONS")
    log("=" * 70)

    # ------------------------------------------------------------------------
    # PLOT 1: Community-Colored Network
    # ------------------------------------------------------------------------
    adv_viz.plot_community_network(
        G_rivalry,
        communities_df,
        output_path=output_dir / "1_community_network.png",
        figsize=(24, 20),
        sample=None  # All fighters
    )

    # ------------------------------------------------------------------------
    # PLOT 2: Win Rate vs PageRank
    # ------------------------------------------------------------------------
    adv_viz.plot_winrate_vs_pagerank(
        merged_df,
        output_path=output_dir / "2_winrate_vs_pagerank.png",
        figsize=(12, 10)
    )

    # ------------------------------------------------------------------------
    # PLOT 3: Model Coefficients
    # ------------------------------------------------------------------------
    adv_viz.plot_model_coefficients(
        coefficients_df,
        output_path=output_dir / "3_model_coefficients.png",
        figsize=(12, 8)
    )

    # ------------------------------------------------------------------------
    # PLOT 4: Elite vs Non-Elite Comparison
    # ------------------------------------------------------------------------
    adv_viz.plot_elite_comparison(
        merged_df,
        elite_threshold=0.8,  # Top 20%
        output_path=output_dir / "4_elite_comparison.png",
        figsize=(16, 10)
    )

    # ------------------------------------------------------------------------
    # PLOT 5: Predicted vs Actual (need to re-run model)
    # ------------------------------------------------------------------------
    log("\n[5/5] Preparing predicted vs actual plot...")
    log("  Re-running model to get predictions...")

    # Prepare features and target
    features = [
        'rivalry_degree',
        'rivalry_betweenness',
        'rivalry_eigenvector',
        'rivalry_kcore',
        'dominance_pagerank',
        'career_length_years',
        'n_fights_total',
    ]

    # Filter to available features
    available_features = [f for f in features if f in merged_df.columns]

    X = merged_df[available_features].fillna(0)
    y = merged_df['win_rate']

    # Remove rows with missing target
    valid = ~y.isna()
    X = X[valid]
    y = y[valid]

    # Train/test split (same as original model)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    # Train model
    model = LinearRegression()
    model.fit(X_train, y_train)

    # Get predictions
    y_pred_test = model.predict(X_test)
    r2 = r2_score(y_test, y_pred_test)

    log(f"  Model R²: {r2:.4f}")

    # Generate plot
    adv_viz.plot_predicted_vs_actual(
        y_test,
        y_pred_test,
        r2,
        output_path=output_dir / "5_predicted_vs_actual.png",
        figsize=(10, 10)
    )

    # ========================================================================
    # SUMMARY
    # ========================================================================
    log("\n" + "=" * 70)
    log("VISUALIZATION GENERATION COMPLETE!")
    log("=" * 70)
    log(f"\nOutput directory: {output_dir}")
    log("\nGenerated plots:")
    log("  1. 1_community_network.png       - Network colored by communities")
    log("  2. 2_winrate_vs_pagerank.png     - Explains the -359 coefficient!")
    log("  3. 3_model_coefficients.png      - Feature importance visualization")
    log("  4. 4_elite_comparison.png        - Elite vs non-elite comparison")
    log("  5. 5_predicted_vs_actual.png     - Model performance (R² = 0.38)")
    log("\n" + "=" * 70 + "\n")


if __name__ == "__main__":
    main()
