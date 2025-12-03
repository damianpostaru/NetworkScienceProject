"""
Script to analyze fighter performance and build predictive models.

Merges performance metrics with network features and trains regression models.
"""

import argparse
from pathlib import Path
import sys

# Add parent directory to path for imports
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from src.ufcnet.config import DATA_PROCESSED, RESULTS, REPORTS, ensure_directories
from src.ufcnet.utils import log, set_seed
from src.ufcnet import performance_models
import pandas as pd
import json


def parse_args():
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(
        description="Analyze fighter performance and build models"
    )
    parser.add_argument(
        "--fights",
        type=str,
        default=str(DATA_PROCESSED / "fights.csv"),
        help="Path to processed fights CSV (default: data_processed/fights.csv)"
    )
    parser.add_argument(
        "--centralities",
        type=str,
        default=str(RESULTS / "centralities.csv"),
        help="Path to centralities CSV (default: results/centralities.csv)"
    )
    parser.add_argument(
        "--communities",
        type=str,
        default=str(RESULTS / "communities.csv"),
        help="Path to communities CSV (default: results/communities.csv)"
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default=str(RESULTS),
        help="Directory for output files (default: results/)"
    )
    parser.add_argument(
        "--reports-dir",
        type=str,
        default=str(REPORTS),
        help="Directory for model reports (default: reports/)"
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed for reproducibility (default: 42)"
    )
    return parser.parse_args()


def main():
    """Main performance analysis pipeline."""
    args = parse_args()
    set_seed(args.seed)
    ensure_directories()

    log("Starting performance analysis pipeline...")
    log(f"Fights file: {args.fights}")
    log(f"Centralities file: {args.centralities}")
    log(f"Communities file: {args.communities}")
    log(f"Output directory: {args.output_dir}")
    log(f"Reports directory: {args.reports_dir}")

    output_dir = Path(args.output_dir)
    reports_dir = Path(args.reports_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    reports_dir.mkdir(parents=True, exist_ok=True)

    # Step 1: Load data
    log("\nStep 1/6: Loading input data...")
    fights = pd.read_csv(args.fights)
    centralities = pd.read_csv(args.centralities)
    communities = pd.read_csv(args.communities)

    log(f"  Loaded {len(fights):,} fights")
    log(f"  Loaded centralities for {len(centralities):,} fighters")
    log(f"  Loaded communities for {len(communities):,} fighters")

    # Step 2: Build fighter performance table
    log("\nStep 2/6: Building fighter performance table...")
    performance = performance_models.build_fighter_performance(fights)

    # Save performance table
    perf_file = output_dir / "fighters_performance.csv"
    performance.to_csv(perf_file, index=False)
    log(f"  ✓ Saved: {perf_file}")

    # Step 3: Merge all data
    log("\nStep 3/6: Merging all fighter data...")
    fighters_merged = performance_models.merge_fighter_data(performance, centralities, communities)

    # Save merged dataset
    merged_file = output_dir / "fighters_merged.csv"
    fighters_merged.to_csv(merged_file, index=False)
    log(f"  ✓ Saved: {merged_file}")

    # Step 4: Linear regression - win rate prediction
    log("\nStep 4/6: Training linear regression model (win_rate)...")
    lr_results, lr_model, lr_coefs = performance_models.model_win_rate(
        fighters_merged,
        random_state=args.seed
    )

    # Save coefficients
    lr_coef_file = reports_dir / "model_coefficients_winrate.csv"
    lr_coefs.to_csv(lr_coef_file, index=False)
    log(f"  ✓ Saved coefficients: {lr_coef_file}")

    # Step 5: Logistic regression - elite classification
    log("\nStep 5/6: Training logistic regression model (elite classification)...")
    log_results, log_model, log_coefs = performance_models.model_elite_classification(
        fighters_merged,
        threshold_percentile=80,
        random_state=args.seed
    )

    # Save coefficients
    log_coef_file = reports_dir / "model_coefficients_elite.csv"
    log_coefs.to_csv(log_coef_file, index=False)
    log(f"  ✓ Saved coefficients: {log_coef_file}")

    # Step 6: Community performance analysis
    log("\nStep 6/6: Analyzing performance by community...")
    comm_perf = performance_models.analyze_community_performance(fighters_merged)

    if comm_perf is not None:
        comm_perf_file = reports_dir / "community_performance.csv"
        comm_perf.to_csv(comm_perf_file, index=False)
        log(f"  ✓ Saved: {comm_perf_file}")

    # Save all model results to JSON
    model_results = {
        'linear_regression_winrate': lr_results,
        'logistic_regression_elite': log_results,
    }

    results_file = reports_dir / "model_results.json"
    with open(results_file, 'w') as f:
        json.dump(model_results, f, indent=2)
    log(f"  ✓ Saved model results: {results_file}")

    # Summary
    log("\n" + "="*60)
    log("PERFORMANCE ANALYSIS COMPLETE!")
    log("="*60)
    log(f"Output files:")
    log(f"  - {perf_file}")
    log(f"  - {merged_file}")
    log(f"  - {results_file}")
    log(f"  - {lr_coef_file}")
    log(f"  - {log_coef_file}")
    if comm_perf is not None:
        log(f"  - {comm_perf_file}")
    log(f"\nKey results:")
    log(f"  Win rate model - Test R²: {lr_results['r2_test']:.4f}")
    log(f"  Elite classification - Test Accuracy: {log_results['accuracy_test']:.4f}")
    log("="*60 + "\n")


if __name__ == "__main__":
    main()
