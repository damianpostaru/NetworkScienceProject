"""
Advanced visualization functions for UFC Network Analysis project.

Creates publication-quality plots for network analysis, model results, and performance metrics.
"""

import pickle
import networkx as nx
import matplotlib.pyplot as plt
import pandas as pd
import numpy as np
import seaborn as sns
from pathlib import Path

# Set style
sns.set_style("whitegrid")
plt.rcParams['figure.dpi'] = 300


def load_graph_pickle(path):
    """
    Load a graph from pickle file.

    Args:
        path: Path to .gpickle file

    Returns:
        networkx.Graph or DiGraph
    """
    with open(path, 'rb') as f:
        return pickle.load(f)


# ============================================================================
# TOP 5 RECOMMENDED VISUALIZATIONS
# ============================================================================

def plot_community_network(G, communities_df, output_path=None, figsize=(24, 20), sample=None):
    """
    VISUALIZATION #1: Community-Colored Network Graph

    Plot network with nodes colored by community to show network clustering structure.

    Args:
        G: networkx.Graph (rivalry graph)
        communities_df: DataFrame with 'fighter_id' and 'community_id' columns
        output_path: Optional path to save the figure
        figsize: Figure size (width, height)
        sample: Sample top N nodes by degree (default None = all fighters)
    """
    print("\n[1/5] Creating community-colored network graph...")
    plt.figure(figsize=figsize)

    # Create community mapping
    comm_dict = dict(zip(communities_df['fighter_id'], communities_df['community_id']))

    # Sample for readability
    if sample and G.number_of_nodes() > sample:
        degrees = dict(G.degree())
        top_nodes = sorted(degrees, key=degrees.get, reverse=True)[:sample]
        G_plot = G.subgraph(top_nodes).copy()
        title_suffix = f" (Top {sample} fighters by degree)"
    else:
        G_plot = G
        title_suffix = " (All Fighters)"

    # Get node colors based on community
    node_colors = [comm_dict.get(node, -1) for node in G_plot.nodes()]
    unique_communities = len(set(node_colors))

    # Layout - this may take a minute
    print(f"  Computing spring layout for {G_plot.number_of_nodes()} nodes...")
    pos = nx.spring_layout(G_plot, k=0.5, iterations=50, seed=42)

    # Node sizes based on degree
    degrees = dict(G_plot.degree())
    node_sizes = [degrees[node] * 15 + 30 for node in G_plot.nodes()]

    # Draw with community colors
    nx.draw_networkx_nodes(G_plot, pos,
                          node_size=node_sizes,
                          node_color=node_colors,
                          cmap=plt.cm.tab20,
                          alpha=0.8,
                          vmin=0,
                          vmax=max(node_colors) if node_colors else 1)

    nx.draw_networkx_edges(G_plot, pos,
                          alpha=0.1,
                          width=0.5)

    title = f"UFC Network Communities{title_suffix}\n{G_plot.number_of_nodes()} fighters, {unique_communities} communities detected"
    plt.title(title, fontsize=18, fontweight='bold', pad=20)
    plt.axis('off')
    plt.tight_layout()

    if output_path:
        plt.savefig(output_path, dpi=300, bbox_inches='tight')
        print(f"  ✓ Saved: {output_path}")
    else:
        plt.show()

    plt.close()


def plot_winrate_vs_pagerank(merged_df, output_path=None, figsize=(12, 10)):
    """
    VISUALIZATION #2: Win Rate vs PageRank Scatter Plot

    Shows the counterintuitive negative relationship between PageRank and win rate.
    This explains the -359 coefficient in your model!

    Args:
        merged_df: DataFrame with 'win_rate' and 'dominance_pagerank' columns
        output_path: Optional path to save the figure
        figsize: Figure size (width, height)
    """
    print("\n[2/5] Creating win rate vs PageRank scatter plot...")
    plt.figure(figsize=figsize)

    x = merged_df['dominance_pagerank']
    y = merged_df['win_rate']

    # Scatter plot
    plt.scatter(x, y, alpha=0.4, s=50, color='steelblue', edgecolors='black', linewidth=0.5)

    # Add trend line
    z = np.polyfit(x, y, 1)
    p = np.poly1d(z)
    x_trend = np.linspace(x.min(), x.max(), 100)
    plt.plot(x_trend, p(x_trend), "r--", linewidth=3, alpha=0.8, label=f'Trend line (slope={z[0]:.1f})')

    # Correlation
    corr = x.corr(y)

    plt.xlabel('Dominance PageRank', fontsize=14, fontweight='bold')
    plt.ylabel('Win Rate', fontsize=14, fontweight='bold')
    plt.title(f'Win Rate vs Dominance PageRank\nCorrelation: r = {corr:.4f}',
              fontsize=16, fontweight='bold', pad=20)
    plt.legend(fontsize=12, loc='upper right', framealpha=0.95)
    plt.grid(alpha=0.3)

    # Add annotation - placed in bottom right away from legend
    plt.text(0.97, 0.03,
             'High PageRank = Low Win Rate\n(Arrows point TO losers)',
             transform=plt.gca().transAxes,
             fontsize=11, verticalalignment='bottom', horizontalalignment='right',
             bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.9, edgecolor='black', linewidth=1.5))

    plt.tight_layout()

    if output_path:
        plt.savefig(output_path, dpi=300, bbox_inches='tight')
        print(f"  ✓ Saved: {output_path}")
    else:
        plt.show()

    plt.close()


def plot_model_coefficients(coefficients_df, output_path=None, figsize=(12, 8)):
    """
    VISUALIZATION #3: Model Feature Importance Bar Chart

    Horizontal bar chart showing which features predict win rate and their direction.
    Makes the regression model results immediately understandable.

    Args:
        coefficients_df: DataFrame with 'feature' and 'coefficient' columns
        output_path: Optional path to save the figure
        figsize: Figure size (width, height)
    """
    print("\n[3/5] Creating model coefficients bar chart...")
    plt.figure(figsize=figsize)

    # Sort by absolute coefficient (importance)
    df = coefficients_df.sort_values('abs_coefficient', ascending=True).copy()

    # Color based on sign (negative=red, positive=green)
    colors_list = ['#e74c3c' if c < 0 else '#2ecc71' for c in df['coefficient']]

    # Horizontal bar plot
    bars = plt.barh(range(len(df)), df['coefficient'], color=colors_list, alpha=0.8, edgecolor='black', linewidth=1.5)

    # Feature labels
    labels = [f.replace('_', ' ').title() for f in df['feature']]
    plt.yticks(range(len(df)), labels, fontsize=11)

    plt.xlabel('Coefficient Value', fontsize=13, fontweight='bold')
    plt.title('Linear Regression: Feature Importance for Win Rate Prediction',
              fontsize=15, fontweight='bold', pad=15)
    plt.axvline(0, color='black', linestyle='-', linewidth=1.5)
    plt.grid(axis='x', alpha=0.3)

    # Add value labels on bars
    for idx, (i, row) in enumerate(df.iterrows()):
        value = row['coefficient']
        # Position label based on sign
        if value < 0:
            plt.text(value - 5, idx, f"{value:.1f}", va='center', ha='right', fontsize=10, fontweight='bold')
        else:
            plt.text(value + 0.01, idx, f"+{value:.2f}", va='center', ha='left', fontsize=10, fontweight='bold')

    # Add legend
    from matplotlib.patches import Patch
    legend_elements = [
        Patch(facecolor='#e74c3c', alpha=0.8, label='Negative (decreases win rate)'),
        Patch(facecolor='#2ecc71', alpha=0.8, label='Positive (increases win rate)')
    ]
    plt.legend(handles=legend_elements, loc='lower right', fontsize=11)

    plt.tight_layout()

    if output_path:
        plt.savefig(output_path, dpi=300, bbox_inches='tight')
        print(f"  ✓ Saved: {output_path}")
    else:
        plt.show()

    plt.close()


def plot_elite_comparison(merged_df, elite_threshold=0.8, output_path=None, figsize=(16, 10)):
    """
    VISUALIZATION #4: Elite vs Non-Elite Box Plot Comparison

    Compares top 20% fighters to others across key network and career features.
    Shows what distinguishes elite fighters.

    Args:
        merged_df: DataFrame with 'win_rate' and feature columns
        elite_threshold: Percentile threshold for elite (default 0.8 = top 20%)
        output_path: Optional path to save the figure
        figsize: Figure size (width, height)
    """
    print("\n[4/5] Creating elite vs non-elite comparison...")

    # Define elite fighters
    threshold_value = merged_df['win_rate'].quantile(elite_threshold)
    merged_df = merged_df.copy()
    merged_df['is_elite'] = merged_df['win_rate'] >= threshold_value

    n_elite = merged_df['is_elite'].sum()
    n_non_elite = (~merged_df['is_elite']).sum()

    # Features to compare
    features = [
        ('dominance_pagerank', 'Dominance PageRank'),
        ('rivalry_eigenvector', 'Rivalry Eigenvector'),
        ('rivalry_degree', 'Rivalry Degree'),
        ('n_fights_total', 'Total Fights'),
        ('career_length_years', 'Career Length (Years)'),
    ]

    # Filter available features
    available_features = [(f, l) for f, l in features if f in merged_df.columns]

    fig, axes = plt.subplots(2, 3, figsize=figsize)
    axes = axes.flatten()

    for idx, (feature, label) in enumerate(available_features):
        data_to_plot = [
            merged_df[merged_df['is_elite'] == False][feature].dropna(),
            merged_df[merged_df['is_elite'] == True][feature].dropna()
        ]

        bp = axes[idx].boxplot(data_to_plot, labels=['Non-Elite', 'Elite'],
                               patch_artist=True, widths=0.6)

        # Color boxes
        bp['boxes'][0].set_facecolor('#e74c3c')
        bp['boxes'][0].set_alpha(0.7)
        bp['boxes'][1].set_facecolor('#2ecc71')
        bp['boxes'][1].set_alpha(0.7)

        # Enhance box plot aesthetics
        for element in ['whiskers', 'fliers', 'means', 'medians', 'caps']:
            plt.setp(bp[element], color='black', linewidth=1.5)

        axes[idx].set_ylabel(label, fontsize=11, fontweight='bold')
        axes[idx].set_title(label, fontsize=12, fontweight='bold')
        axes[idx].grid(axis='y', alpha=0.3)

        # Add median values as text
        median_non_elite = data_to_plot[0].median()
        median_elite = data_to_plot[1].median()
        axes[idx].text(0.05, 0.95, f'Median:\nNon-Elite: {median_non_elite:.3f}\nElite: {median_elite:.3f}',
                      transform=axes[idx].transAxes, fontsize=9,
                      verticalalignment='top',
                      bbox=dict(boxstyle='round', facecolor='white', alpha=0.8))

    # Hide unused subplots
    for idx in range(len(available_features), len(axes)):
        axes[idx].axis('off')

    plt.suptitle(f'Elite (Top {int((1-elite_threshold)*100)}%, n={n_elite}) vs Non-Elite (n={n_non_elite}) Fighter Comparison',
                fontsize=16, fontweight='bold', y=1.00)
    plt.tight_layout()

    if output_path:
        plt.savefig(output_path, dpi=300, bbox_inches='tight')
        print(f"  ✓ Saved: {output_path}")
    else:
        plt.show()

    plt.close()


def plot_predicted_vs_actual(y_true, y_pred, r2_score_val, output_path=None, figsize=(10, 10)):
    """
    VISUALIZATION #5: Predicted vs Actual Win Rate Scatter

    Shows how well the model predicts win rates. Points close to the diagonal
    line indicate good predictions. Demonstrates R² = 0.38 visually.

    Args:
        y_true: Actual win rates (array-like)
        y_pred: Predicted win rates (array-like)
        r2_score_val: R² score of the model
        output_path: Optional path to save the figure
        figsize: Figure size (width, height)
    """
    print("\n[5/5] Creating predicted vs actual scatter plot...")
    plt.figure(figsize=figsize)

    # Convert to numpy arrays if needed
    y_true = np.array(y_true)
    y_pred = np.array(y_pred)

    # Calculate RMSE
    rmse = np.sqrt(np.mean((y_true - y_pred)**2))

    # Perfect prediction line (draw first so it's behind)
    min_val = 0
    max_val = 1
    plt.plot([min_val, max_val], [min_val, max_val], 'r--', linewidth=3,
             label='Perfect Prediction', alpha=0.8, zorder=1)

    # Add ±RMSE bands
    x_band = np.linspace(min_val, max_val, 100)
    plt.fill_between(x_band, x_band - rmse, x_band + rmse,
                     color='red', alpha=0.1, label=f'±RMSE', zorder=2)

    # Scatter plot on top
    plt.scatter(y_true, y_pred, alpha=0.5, s=40, color='steelblue',
                edgecolors='black', linewidth=0.5, zorder=3)

    plt.xlabel('Actual Win Rate', fontsize=14, fontweight='bold')
    plt.ylabel('Predicted Win Rate', fontsize=14, fontweight='bold')
    plt.title(f'Model Performance: Predicted vs Actual Win Rate',
              fontsize=16, fontweight='bold', pad=20)

    # Place legend in lower right to avoid overlap
    plt.legend(fontsize=11, loc='lower right', framealpha=0.95)
    plt.grid(alpha=0.3, zorder=0)

    # Set equal aspect and limits
    plt.xlim(min_val, max_val)
    plt.ylim(min_val, max_val)
    plt.gca().set_aspect('equal')

    # Add statistics box in top left (better placement)
    stats_text = f'R² = {r2_score_val:.4f}\nRMSE = {rmse:.4f}\nSamples = {len(y_true)}'
    plt.text(0.05, 0.95, stats_text,
             transform=plt.gca().transAxes,
             fontsize=12, verticalalignment='top',
             bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.9, edgecolor='black', linewidth=1.5))

    plt.tight_layout()

    if output_path:
        plt.savefig(output_path, dpi=300, bbox_inches='tight')
        print(f"  ✓ Saved: {output_path}")
    else:
        plt.show()

    plt.close()
