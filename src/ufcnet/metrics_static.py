"""
Network metrics and analysis functions for UFC Network Analysis project.

Computes global statistics, node-level centralities, and community structure.
"""

import json
import pandas as pd
import networkx as nx
from pathlib import Path


# ============================================================================
# GLOBAL NETWORK STATISTICS
# ============================================================================

def global_stats(G, graph_name="Graph"):
    """
    Compute global network statistics.

    Args:
        G: networkx.Graph or DiGraph
        graph_name: Name of the graph for display

    Returns:
        dict: Dictionary of global statistics
    """
    print(f"\nComputing global statistics for {graph_name}...")

    n = G.number_of_nodes()
    m = G.number_of_edges()

    stats = {
        "graph_name": graph_name,
        "n_nodes": n,
        "n_edges": m,
    }

    if n == 0:
        return stats

    # Degree statistics
    degrees = dict(G.degree())
    degree_values = list(degrees.values())
    stats["avg_degree"] = sum(degree_values) / n
    stats["min_degree"] = min(degree_values)
    stats["max_degree"] = max(degree_values)

    # Density
    if isinstance(G, nx.DiGraph):
        max_edges = n * (n - 1)
    else:
        max_edges = n * (n - 1) / 2
    stats["density"] = m / max_edges if max_edges > 0 else 0

    # Connected components
    if isinstance(G, nx.DiGraph):
        components = list(nx.weakly_connected_components(G))
        stats["n_components_weak"] = len(components)
        components_strong = list(nx.strongly_connected_components(G))
        stats["n_components_strong"] = len(components_strong)
    else:
        components = list(nx.connected_components(G))
        stats["n_components"] = len(components)

    # Giant component
    giant = max(components, key=len)
    stats["giant_component_size"] = len(giant)
    stats["giant_component_fraction"] = len(giant) / n

    # Clustering (only for undirected graphs)
    if not isinstance(G, nx.DiGraph):
        print("  Computing clustering coefficient...")
        stats["avg_clustering"] = nx.average_clustering(G)
        stats["transitivity"] = nx.transitivity(G)

    # Path-based metrics (on giant component to avoid disconnected issues)
    G_giant = G.subgraph(giant)
    if len(giant) > 1:
        print("  Computing average shortest path length...")
        try:
            if isinstance(G, nx.DiGraph):
                # For directed graphs, use weakly connected component
                stats["avg_shortest_path"] = nx.average_shortest_path_length(G_giant)
            else:
                stats["avg_shortest_path"] = nx.average_shortest_path_length(G_giant)
        except:
            stats["avg_shortest_path"] = None

        print("  Computing diameter...")
        try:
            stats["diameter"] = nx.diameter(G_giant)
        except:
            stats["diameter"] = None

    # Directed graph specific metrics
    if isinstance(G, nx.DiGraph):
        in_degrees = dict(G.in_degree())
        out_degrees = dict(G.out_degree())
        stats["avg_in_degree"] = sum(in_degrees.values()) / n
        stats["avg_out_degree"] = sum(out_degrees.values()) / n
        stats["max_in_degree"] = max(in_degrees.values())
        stats["max_out_degree"] = max(out_degrees.values())

        # Reciprocity
        stats["reciprocity"] = nx.reciprocity(G)

    print(f"  ✓ Computed {len(stats)} statistics")
    return stats


def save_global_stats(stats, output_path):
    """
    Save global statistics to JSON file.

    Args:
        stats: Dictionary of statistics
        output_path: Path to output JSON file
    """
    output_path = Path(output_path)
    with open(output_path, 'w') as f:
        json.dump(stats, f, indent=2)
    print(f"  ✓ Saved global stats: {output_path}")


# ============================================================================
# NODE-LEVEL CENTRALITIES
# ============================================================================

def compute_centralities_rivalry(G):
    """
    Compute node-level centrality measures for rivalry graph (undirected).

    Args:
        G: networkx.Graph (rivalry graph)

    Returns:
        pandas.DataFrame: Centrality measures for each fighter
    """
    print("\nComputing centrality measures for rivalry graph...")

    fighters = list(G.nodes())
    n = len(fighters)

    # Basic degree centralities
    print("  Computing degree centralities...")
    deg = dict(G.degree())
    deg_weighted = dict(G.degree(weight="n_fights"))

    # Betweenness centrality
    print("  Computing betweenness centrality...")
    btw = nx.betweenness_centrality(G)

    # Closeness centrality (on giant component)
    print("  Computing closeness centrality...")
    components = list(nx.connected_components(G))
    giant = max(components, key=len)
    G_giant = G.subgraph(giant)
    cls_giant = nx.closeness_centrality(G_giant)
    cls = {node: cls_giant.get(node, 0) for node in fighters}

    # Eigenvector centrality
    print("  Computing eigenvector centrality...")
    try:
        eig = nx.eigenvector_centrality(G, max_iter=1000)
    except:
        print("    Warning: Eigenvector centrality did not converge, using zeros")
        eig = {node: 0 for node in fighters}

    # K-core
    print("  Computing k-core numbers...")
    core = nx.core_number(G)

    # Build DataFrame
    df = pd.DataFrame({
        'fighter_id': fighters,
        'degree': [deg[n] for n in fighters],
        'weighted_degree': [deg_weighted[n] for n in fighters],
        'betweenness': [btw[n] for n in fighters],
        'closeness': [cls[n] for n in fighters],
        'eigenvector': [eig[n] for n in fighters],
        'kcore': [core[n] for n in fighters],
    })

    print(f"  ✓ Computed centralities for {n} fighters")
    return df


def compute_centralities_dominance(G):
    """
    Compute node-level centrality measures for dominance graph (directed).

    Args:
        G: networkx.DiGraph (dominance graph)

    Returns:
        pandas.DataFrame: Centrality measures for each fighter
    """
    print("\nComputing centrality measures for dominance graph...")

    fighters = list(G.nodes())
    n = len(fighters)

    # Degree centralities
    print("  Computing degree centralities...")
    in_deg = dict(G.in_degree())
    out_deg = dict(G.out_degree())
    total_deg = dict(G.degree())

    # Betweenness centrality
    print("  Computing betweenness centrality...")
    btw = nx.betweenness_centrality(G)

    # Closeness centrality (on giant weakly connected component)
    print("  Computing closeness centrality...")
    components = list(nx.weakly_connected_components(G))
    giant = max(components, key=len)
    G_giant = G.subgraph(giant)
    cls_giant = nx.closeness_centrality(G_giant)
    cls = {node: cls_giant.get(node, 0) for node in fighters}

    # PageRank (dominance hierarchy)
    print("  Computing PageRank...")
    pr = nx.pagerank(G, alpha=0.85)

    # Eigenvector centrality
    print("  Computing eigenvector centrality...")
    try:
        eig = nx.eigenvector_centrality(G, max_iter=1000)
    except:
        print("    Warning: Eigenvector centrality did not converge, using zeros")
        eig = {node: 0 for node in fighters}

    # Build DataFrame
    df = pd.DataFrame({
        'fighter_id': fighters,
        'in_degree': [in_deg[n] for n in fighters],
        'out_degree': [out_deg[n] for n in fighters],
        'total_degree': [total_deg[n] for n in fighters],
        'betweenness': [btw[n] for n in fighters],
        'closeness': [cls[n] for n in fighters],
        'pagerank': [pr[n] for n in fighters],
        'eigenvector': [eig[n] for n in fighters],
    })

    print(f"  ✓ Computed centralities for {n} fighters")
    return df


def merge_centralities(rivalry_df, dominance_df):
    """
    Merge centrality measures from both graphs.

    Args:
        rivalry_df: DataFrame from compute_centralities_rivalry()
        dominance_df: DataFrame from compute_centralities_dominance()

    Returns:
        pandas.DataFrame: Merged centrality measures
    """
    print("\nMerging centrality measures...")

    # Rename columns to avoid conflicts
    rivalry_df = rivalry_df.rename(columns={
        'degree': 'rivalry_degree',
        'weighted_degree': 'rivalry_weighted_degree',
        'betweenness': 'rivalry_betweenness',
        'closeness': 'rivalry_closeness',
        'eigenvector': 'rivalry_eigenvector',
        'kcore': 'rivalry_kcore',
    })

    dominance_df = dominance_df.rename(columns={
        'in_degree': 'dominance_in_degree',
        'out_degree': 'dominance_out_degree',
        'total_degree': 'dominance_total_degree',
        'betweenness': 'dominance_betweenness',
        'closeness': 'dominance_closeness',
        'pagerank': 'dominance_pagerank',
        'eigenvector': 'dominance_eigenvector',
    })

    # Merge on fighter_id
    df = rivalry_df.merge(dominance_df, on='fighter_id', how='outer')

    print(f"  ✓ Merged centralities for {len(df)} fighters")
    return df


# ============================================================================
# COMMUNITY DETECTION
# ============================================================================

def detect_communities(G, algorithm='louvain', seed=42):
    """
    Detect communities in the network.

    Args:
        G: networkx.Graph (undirected graph)
        algorithm: Community detection algorithm ('louvain' or 'greedy')
        seed: Random seed for reproducibility

    Returns:
        dict: Mapping from node to community ID
    """
    print(f"\nDetecting communities using {algorithm} algorithm...")

    if algorithm == 'louvain':
        try:
            from networkx.algorithms import community
            communities = community.louvain_communities(G, seed=seed)
        except:
            print("  Warning: Louvain not available, falling back to greedy modularity")
            communities = nx.community.greedy_modularity_communities(G)
    else:
        communities = nx.community.greedy_modularity_communities(G)

    # Convert to node -> community_id mapping
    node_to_comm = {}
    for cid, comm in enumerate(communities):
        for node in comm:
            node_to_comm[node] = cid

    print(f"  ✓ Found {len(communities)} communities")

    # Compute modularity
    modularity = nx.community.modularity(G, communities)
    print(f"  ✓ Modularity: {modularity:.4f}")

    return node_to_comm, modularity


def communities_to_df(node_to_comm):
    """
    Convert community mapping to DataFrame.

    Args:
        node_to_comm: Dictionary mapping fighter_id to community_id

    Returns:
        pandas.DataFrame: Community assignments
    """
    df = pd.DataFrame({
        'fighter_id': list(node_to_comm.keys()),
        'community_id': list(node_to_comm.values())
    })

    df = df.sort_values('fighter_id').reset_index(drop=True)

    print(f"  ✓ Created community DataFrame with {len(df)} fighters")
    return df


def analyze_communities(G, node_to_comm):
    """
    Analyze community structure.

    Args:
        G: networkx.Graph
        node_to_comm: Dictionary mapping node to community ID

    Returns:
        pandas.DataFrame: Community statistics
    """
    print("\nAnalyzing community structure...")

    from collections import defaultdict

    comm_stats = defaultdict(lambda: {'size': 0, 'internal_edges': 0, 'external_edges': 0})

    # Count community sizes
    for node, comm_id in node_to_comm.items():
        comm_stats[comm_id]['size'] += 1

    # Count internal vs external edges
    for u, v in G.edges():
        u_comm = node_to_comm.get(u)
        v_comm = node_to_comm.get(v)

        if u_comm == v_comm:
            comm_stats[u_comm]['internal_edges'] += 1
        else:
            comm_stats[u_comm]['external_edges'] += 1
            comm_stats[v_comm]['external_edges'] += 1

    # Build DataFrame
    stats = []
    for comm_id, data in sorted(comm_stats.items()):
        stats.append({
            'community_id': comm_id,
            'size': data['size'],
            'internal_edges': data['internal_edges'],
            'external_edges': data['external_edges'],
        })

    df = pd.DataFrame(stats)
    df = df.sort_values('size', ascending=False).reset_index(drop=True)

    print(f"  ✓ Analyzed {len(df)} communities")
    return df
