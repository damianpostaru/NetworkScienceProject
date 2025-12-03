"""
Visualization functions for UFC Network Analysis project.

Provides basic graph plotting capabilities using NetworkX and Matplotlib.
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


def plot_rivalry_graph(G, output_path=None, figsize=(16, 12), sample=None):
    """
    Plot the rivalry graph.

    Args:
        G: networkx.Graph (rivalry graph)
        output_path: Optional path to save the figure
        figsize: Figure size (width, height)
        sample: If specified, only plot the largest N nodes by degree
    """
    plt.figure(figsize=figsize)

    # Sample if needed (for large graphs)
    if sample and G.number_of_nodes() > sample:
        # Get top N nodes by degree
        degrees = dict(G.degree())
        top_nodes = sorted(degrees, key=degrees.get, reverse=True)[:sample]
        G = G.subgraph(top_nodes).copy()
        main_title = f"Rivalry Graph (Top {sample} fighters by degree)"
    else:
        main_title = "UFC Rivalry Graph"

    # Layout
    print(f"Computing layout for {G.number_of_nodes()} nodes...")
    pos = nx.spring_layout(G, k=1/G.number_of_nodes()**0.5, iterations=50, seed=42)

    # Node sizes based on degree
    degrees = dict(G.degree())
    node_sizes = [degrees[node] * 20 for node in G.nodes()]

    # Draw
    nx.draw_networkx_nodes(G, pos,
                          node_size=node_sizes,
                          node_color='lightblue',
                          alpha=0.7)

    nx.draw_networkx_edges(G, pos,
                          alpha=0.2,
                          width=0.5)

    # Labels for high-degree nodes only
    if G.number_of_nodes() < 100:
        nx.draw_networkx_labels(G, pos, font_size=8)
    else:
        # Only label top 20 nodes
        top_20 = sorted(degrees, key=degrees.get, reverse=True)[:20]
        labels = {node: node for node in top_20}
        nx.draw_networkx_labels(G, pos, labels, font_size=8)

    # Combined title with spacing
    full_title = f"{main_title}\n{G.number_of_nodes()} fighters, {G.number_of_edges()} rivalries"
    plt.title(full_title, fontsize=14, pad=20)
    plt.axis('off')
    plt.tight_layout()

    if output_path:
        plt.savefig(output_path, dpi=300, bbox_inches='tight')
        print(f"Saved plot to {output_path}")
    else:
        plt.show()

    plt.close()


def plot_dominance_graph(G, output_path=None, figsize=(16, 12), sample=None):
    """
    Plot the dominance graph.

    Args:
        G: networkx.DiGraph (dominance graph)
        output_path: Optional path to save the figure
        figsize: Figure size (width, height)
        sample: If specified, only plot the largest N nodes by degree
    """
    plt.figure(figsize=figsize)

    # Sample if needed
    if sample and G.number_of_nodes() > sample:
        # Get top N nodes by total degree
        degrees = dict(G.degree())
        top_nodes = sorted(degrees, key=degrees.get, reverse=True)[:sample]
        G = G.subgraph(top_nodes).copy()
        main_title = f"Dominance Graph (Top {sample} fighters by degree)"
    else:
        main_title = "UFC Dominance Graph"

    # Layout
    print(f"Computing layout for {G.number_of_nodes()} nodes...")
    pos = nx.spring_layout(G, k=1/G.number_of_nodes()**0.5, iterations=50, seed=42)

    # Node sizes based on out-degree (wins)
    out_degrees = dict(G.out_degree())
    node_sizes = [out_degrees[node] * 30 + 50 for node in G.nodes()]

    # Draw
    nx.draw_networkx_nodes(G, pos,
                          node_size=node_sizes,
                          node_color='lightcoral',
                          alpha=0.7)

    nx.draw_networkx_edges(G, pos,
                          alpha=0.2,
                          width=0.5,
                          arrows=True,
                          arrowsize=10,
                          arrowstyle='->')

    # Labels for high-degree nodes only
    degrees = dict(G.degree())
    if G.number_of_nodes() < 100:
        nx.draw_networkx_labels(G, pos, font_size=8)
    else:
        # Only label top 20 nodes
        top_20 = sorted(out_degrees, key=out_degrees.get, reverse=True)[:20]
        labels = {node: node for node in top_20}
        nx.draw_networkx_labels(G, pos, labels, font_size=8)

    # Combined title with spacing
    full_title = f"{main_title}\n{G.number_of_nodes()} fighters, {G.number_of_edges()} dominance edges"
    plt.title(full_title, fontsize=14, pad=20)
    plt.axis('off')
    plt.tight_layout()

    if output_path:
        plt.savefig(output_path, dpi=300, bbox_inches='tight')
        print(f"Saved plot to {output_path}")
    else:
        plt.show()

    plt.close()


def plot_degree_distribution(G, output_path=None, title="Degree Distribution"):
    """
    Plot degree distribution histogram.

    Args:
        G: networkx.Graph or DiGraph
        output_path: Optional path to save the figure
        title: Plot title
    """
    plt.figure(figsize=(10, 6))

    degrees = [d for n, d in G.degree()]

    plt.hist(degrees, bins=30, edgecolor='black', alpha=0.7)
    plt.xlabel('Degree', fontsize=12)
    plt.ylabel('Number of Fighters', fontsize=12)
    plt.title(title, fontsize=14)
    plt.grid(True, alpha=0.3)

    # Add statistics
    import numpy as np
    plt.axvline(np.mean(degrees), color='red', linestyle='--', label=f'Mean: {np.mean(degrees):.2f}')
    plt.axvline(np.median(degrees), color='green', linestyle='--', label=f'Median: {np.median(degrees):.2f}')
    plt.legend()

    plt.tight_layout()

    if output_path:
        plt.savefig(output_path, dpi=300, bbox_inches='tight')
        print(f"Saved plot to {output_path}")
    else:
        plt.show()

    plt.close()
