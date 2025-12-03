"""
Fighter performance analysis and modeling for UFC Network Analysis project.

Computes fighter-level performance metrics and builds regression models.
"""

import pandas as pd
import numpy as np
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import r2_score, mean_squared_error, accuracy_score, classification_report
import json
from pathlib import Path


# ============================================================================
# FIGHTER PERFORMANCE TABLE
# ============================================================================

def build_fighter_performance(fights):
    """
    Build fighter-level performance table from fight-level data.

    Args:
        fights: pandas.DataFrame from build_fights_table()

    Returns:
        pandas.DataFrame: Fighter performance metrics

    Columns:
        - fighter_id: Canonical fighter ID
        - n_fights_total: Total number of fights
        - wins: Number of wins
        - losses: Number of losses
        - draws: Number of draws
        - no_contests: Number of no contests
        - win_rate: Win percentage (wins / (wins + losses))
        - career_start_date: Date of first fight
        - career_end_date: Date of most recent fight (as of dataset cutoff)
        - career_length_years: Years between first and last fight
        - n_title_bouts: Number of title fights
        - finish_rate: Percentage of wins by KO/submission (vs decision)
    """
    print("\nBuilding fighter performance table...")

    # Parse dates if needed
    if 'date' in fights.columns and not pd.api.types.is_datetime64_any_dtype(fights['date']):
        fights['date'] = pd.to_datetime(fights['date'], errors='coerce')

    # Prepare data: reshape from wide (red/blue) to long format
    red_fights = fights[['red_id', 'blue_id', 'winner', 'date', 'title_bout', 'finish']].copy()
    red_fights['fighter_id'] = red_fights['red_id']
    red_fights['opponent_id'] = red_fights['blue_id']
    red_fights['outcome'] = red_fights['winner'].str.lower().apply(
        lambda w: 'win' if w == 'red' else ('loss' if w == 'blue' else w)
    )

    blue_fights = fights[['red_id', 'blue_id', 'winner', 'date', 'title_bout', 'finish']].copy()
    blue_fights['fighter_id'] = blue_fights['blue_id']
    blue_fights['opponent_id'] = blue_fights['red_id']
    blue_fights['outcome'] = blue_fights['winner'].str.lower().apply(
        lambda w: 'win' if w == 'blue' else ('loss' if w == 'red' else w)
    )

    # Combine all fights
    all_fights = pd.concat([
        red_fights[['fighter_id', 'opponent_id', 'outcome', 'date', 'title_bout', 'finish']],
        blue_fights[['fighter_id', 'opponent_id', 'outcome', 'date', 'title_bout', 'finish']]
    ], ignore_index=True)

    # Group by fighter
    perf_stats = []

    for fighter_id, group in all_fights.groupby('fighter_id'):
        # Basic counts
        n_fights = len(group)
        wins = (group['outcome'] == 'win').sum()
        losses = (group['outcome'] == 'loss').sum()
        draws = (group['outcome'] == 'draw').sum()
        no_contests = (group['outcome'].isin(['nc', 'no contest', 'no_contest'])).sum()

        # Win rate (excluding draws and NCs)
        decisive_fights = wins + losses
        win_rate = wins / decisive_fights if decisive_fights > 0 else 0

        # Career dates
        career_start = group['date'].min()
        career_end = group['date'].max()

        # Career length (in years, as of dataset cutoff for active fighters)
        if pd.notna(career_start) and pd.notna(career_end):
            career_length = (career_end - career_start).days / 365.25
        else:
            career_length = 0

        # Title bouts
        n_title_bouts = group['title_bout'].sum() if 'title_bout' in group.columns else 0

        # Finish rate (KO/Sub vs Decision)
        win_fights = group[group['outcome'] == 'win']
        if len(win_fights) > 0 and 'finish' in win_fights.columns:
            finishes = win_fights['finish'].notna() & ~win_fights['finish'].isin(['Decision', 'decision', ''])
            finish_rate = finishes.sum() / len(win_fights)
        else:
            finish_rate = 0

        perf_stats.append({
            'fighter_id': fighter_id,
            'n_fights_total': n_fights,
            'wins': wins,
            'losses': losses,
            'draws': draws,
            'no_contests': no_contests,
            'win_rate': win_rate,
            'career_start_date': career_start,
            'career_end_date': career_end,
            'career_length_years': career_length,
            'n_title_bouts': int(n_title_bouts),
            'finish_rate': finish_rate,
        })

    df = pd.DataFrame(perf_stats)
    df = df.sort_values('fighter_id').reset_index(drop=True)

    print(f"  ✓ Built performance table for {len(df)} fighters")
    print(f"  Average win rate: {df['win_rate'].mean():.3f}")
    print(f"  Average career length: {df['career_length_years'].mean():.2f} years")

    return df


# ============================================================================
# DATA MERGING
# ============================================================================

def merge_fighter_data(performance, centralities, communities):
    """
    Merge fighter performance, centralities, and community data.

    Args:
        performance: DataFrame from build_fighter_performance()
        centralities: DataFrame from metrics_static (centralities.csv)
        communities: DataFrame from metrics_static (communities.csv)

    Returns:
        pandas.DataFrame: Merged fighter dataset for modeling
    """
    print("\nMerging fighter datasets...")

    # Merge performance with centralities
    df = performance.merge(centralities, on='fighter_id', how='left')
    print(f"  After merging centralities: {len(df)} fighters")

    # Merge with communities
    df = df.merge(communities, on='fighter_id', how='left')
    print(f"  After merging communities: {len(df)} fighters")

    # Fill missing values (fighters not in network)
    numeric_cols = df.select_dtypes(include=[np.number]).columns
    df[numeric_cols] = df[numeric_cols].fillna(0)

    print(f"  ✓ Final merged dataset: {len(df)} fighters × {len(df.columns)} columns")

    return df


# ============================================================================
# REGRESSION MODELS
# ============================================================================

def model_win_rate(df, features=None, test_size=0.2, random_state=42):
    """
    Build linear regression model to predict win rate from network features.

    Args:
        df: Merged fighter dataset
        features: List of feature column names (default: centrality + career features)
        test_size: Fraction of data for testing
        random_state: Random seed

    Returns:
        dict: Model results including coefficients, R², RMSE, predictions
    """
    print("\nBuilding linear regression model: win_rate ~ network_position...")

    # Default features
    if features is None:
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
    available_features = [f for f in features if f in df.columns]
    print(f"  Using {len(available_features)} features: {available_features}")

    # Prepare data
    X = df[available_features].fillna(0)
    y = df['win_rate']

    # Remove rows with missing target
    valid = ~y.isna()
    X = X[valid]
    y = y[valid]

    print(f"  Training on {len(X)} fighters")

    # Train/test split
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state
    )

    # Train model
    model = LinearRegression()
    model.fit(X_train, y_train)

    # Predictions
    y_pred_train = model.predict(X_train)
    y_pred_test = model.predict(X_test)

    # Metrics
    r2_train = r2_score(y_train, y_pred_train)
    r2_test = r2_score(y_test, y_pred_test)
    rmse_train = np.sqrt(mean_squared_error(y_train, y_pred_train))
    rmse_test = np.sqrt(mean_squared_error(y_test, y_pred_test))

    print(f"  Train R²: {r2_train:.4f}, RMSE: {rmse_train:.4f}")
    print(f"  Test R²:  {r2_test:.4f}, RMSE: {rmse_test:.4f}")

    # Coefficients
    coefficients = pd.DataFrame({
        'feature': available_features,
        'coefficient': model.coef_,
        'abs_coefficient': np.abs(model.coef_)
    }).sort_values('abs_coefficient', ascending=False)

    print("\n  Top 5 most important features:")
    for idx, row in coefficients.head(5).iterrows():
        print(f"    {row['feature']:30s}: {row['coefficient']:+.6f}")

    results = {
        'model_type': 'linear_regression',
        'target': 'win_rate',
        'n_features': len(available_features),
        'n_samples': len(X),
        'r2_train': float(r2_train),
        'r2_test': float(r2_test),
        'rmse_train': float(rmse_train),
        'rmse_test': float(rmse_test),
        'intercept': float(model.intercept_),
        'coefficients': coefficients.to_dict('records'),
    }

    return results, model, coefficients


def model_elite_classification(df, threshold_percentile=80, features=None, test_size=0.2, random_state=42):
    """
    Build logistic regression to predict elite fighter status.

    Args:
        df: Merged fighter dataset
        threshold_percentile: Percentile to define "elite" (default: top 20%)
        features: List of feature column names
        test_size: Fraction of data for testing
        random_state: Random seed

    Returns:
        dict: Model results including coefficients, accuracy, classification report
    """
    print(f"\nBuilding logistic regression model: elite (top {100-threshold_percentile}%) ~ network_position...")

    # Define elite fighters (top percentile by win rate or PageRank)
    elite_threshold = df['win_rate'].quantile(threshold_percentile / 100)
    df['is_elite'] = (df['win_rate'] >= elite_threshold).astype(int)

    print(f"  Elite threshold (win_rate): {elite_threshold:.3f}")
    print(f"  Elite fighters: {df['is_elite'].sum()} ({100*df['is_elite'].mean():.1f}%)")

    # Default features
    if features is None:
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
    available_features = [f for f in features if f in df.columns]

    # Prepare data
    X = df[available_features].fillna(0)
    y = df['is_elite']

    # Remove rows with missing target
    valid = ~y.isna()
    X = X[valid]
    y = y[valid]

    # Train/test split
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state, stratify=y
    )

    # Train model
    model = LogisticRegression(max_iter=1000, random_state=random_state)
    model.fit(X_train, y_train)

    # Predictions
    y_pred_train = model.predict(X_train)
    y_pred_test = model.predict(X_test)

    # Metrics
    acc_train = accuracy_score(y_train, y_pred_train)
    acc_test = accuracy_score(y_test, y_pred_test)

    print(f"  Train accuracy: {acc_train:.4f}")
    print(f"  Test accuracy:  {acc_test:.4f}")

    # Coefficients
    coefficients = pd.DataFrame({
        'feature': available_features,
        'coefficient': model.coef_[0],
        'abs_coefficient': np.abs(model.coef_[0])
    }).sort_values('abs_coefficient', ascending=False)

    print("\n  Top 5 most important features:")
    for idx, row in coefficients.head(5).iterrows():
        print(f"    {row['feature']:30s}: {row['coefficient']:+.6f}")

    results = {
        'model_type': 'logistic_regression',
        'target': 'is_elite',
        'elite_threshold_percentile': threshold_percentile,
        'elite_threshold_value': float(elite_threshold),
        'n_features': len(available_features),
        'n_samples': len(X),
        'n_elite': int(y.sum()),
        'accuracy_train': float(acc_train),
        'accuracy_test': float(acc_test),
        'intercept': float(model.intercept_[0]),
        'coefficients': coefficients.to_dict('records'),
    }

    return results, model, coefficients


def analyze_community_performance(df):
    """
    Analyze performance differences across communities.

    Args:
        df: Merged fighter dataset with community_id

    Returns:
        pandas.DataFrame: Performance statistics by community
    """
    print("\nAnalyzing performance by community...")

    if 'community_id' not in df.columns:
        print("  Warning: No community_id column found")
        return None

    comm_perf = df.groupby('community_id').agg({
        'fighter_id': 'count',
        'win_rate': ['mean', 'std', 'median'],
        'n_fights_total': 'mean',
        'career_length_years': 'mean',
        'dominance_pagerank': 'mean',
    }).reset_index()

    comm_perf.columns = [
        'community_id', 'n_fighters',
        'win_rate_mean', 'win_rate_std', 'win_rate_median',
        'avg_fights', 'avg_career_length', 'avg_pagerank'
    ]

    comm_perf = comm_perf.sort_values('n_fighters', ascending=False)

    print(f"  ✓ Analyzed {len(comm_perf)} communities")
    print(f"\n  Top 5 communities by size:")
    for idx, row in comm_perf.head(5).iterrows():
        print(f"    Community {int(row['community_id'])}: {int(row['n_fighters'])} fighters, "
              f"win_rate={row['win_rate_mean']:.3f}")

    return comm_perf
