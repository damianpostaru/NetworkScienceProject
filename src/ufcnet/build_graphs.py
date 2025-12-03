"""
Network construction functions for UFC Network Analysis project.

Builds rivalry (undirected) and dominance (directed) graphs from fight data.
"""

import pandas as pd
import networkx as nx
from pathlib import Path


# ============================================================================
# FIGHT-LEVEL TABLE CONSTRUCTION
# ============================================================================

def build_fights_table(df):
    """
    Build a clean fight-level table from preprocessed UFC data.

    Args:
        df: pandas.DataFrame with cleaned UFC data (output from cleaning pipeline)

    Returns:
        pandas.DataFrame: Fight-level table with one row per fight

    Output columns:
        - fight_id: unique identifier for each fight
        - date: fight date
        - weight_class: weight class
        - gender: fighter gender
        - title_bout: whether it was a title fight
        - red_id: red fighter canonical ID
        - blue_id: blue fighter canonical ID
        - red_name: red fighter name
        - blue_name: blue fighter name
        - red_age: red fighter age at time of fight
        - blue_age: blue fighter age at time of fight
        - winner: fight outcome (red/blue/draw/nc)
        - finish: finish method
        - finish_round: round the fight ended
        - total_fight_time_secs: total fight duration
        - location: fight location
        - country: country where fight took place
    """
    fights = df.copy()

    # Create unique fight ID based on row index
    fights['fight_id'] = range(len(fights))

    # Select and order columns for the fights table
    cols = [
        'fight_id',
        'date',
        'weight_class',
        'gender',
        'title_bout',
        'red_id',
        'blue_id',
        'red_name',
        'blue_name',
        'red_age',
        'blue_age',
        'winner',
        'finish',
        'finish_round',
        'total_fight_time_secs',
        'location',
        'country',
    ]

    # Only keep columns that exist in the dataframe
    available_cols = [col for col in cols if col in fights.columns]

    fights_table = fights[available_cols].copy()

    print(f"Built fights table: {len(fights_table):,} fights")

    return fights_table


# ============================================================================
# RIVALRY GRAPH (UNDIRECTED)
# ============================================================================

def build_rivalry_graph(fights):
    """
    Build an undirected rivalry graph from fight data.

    Nodes represent fighters, edges represent rivalries (any fights between them).

    Args:
        fights: pandas.DataFrame from build_fights_table()

    Returns:
        networkx.Graph: Undirected rivalry graph

    Node attributes:
        - fighter_id: canonical fighter ID

    Edge attributes:
        - n_fights: total number of fights between the two fighters
        - red_wins: number of wins when fighter was in red corner
        - blue_wins: number of wins when fighter was in blue corner
        - last_fight_date: date of most recent fight
        - weight_classes: set of weight classes they fought in
    """
    G = nx.Graph()

    print(f"\nBuilding rivalry graph from {len(fights):,} fights...")

    for idx, row in fights.iterrows():
        u = row['red_id']
        v = row['blue_id']

        # Skip if either fighter ID is missing
        if pd.isna(u) or pd.isna(v) or u == '' or v == '':
            continue

        # Add nodes if they don't exist
        if not G.has_node(u):
            G.add_node(u)
        if not G.has_node(v):
            G.add_node(v)

        # Initialize edge if it doesn't exist
        if not G.has_edge(u, v):
            G.add_edge(u, v,
                      n_fights=0,
                      red_wins=0,
                      blue_wins=0,
                      last_fight_date=row['date'],
                      weight_classes=set())

        # Update edge attributes
        edge_data = G[u][v]
        edge_data['n_fights'] += 1
        edge_data['last_fight_date'] = max(edge_data['last_fight_date'], row['date'])

        # Add weight class if available
        if pd.notna(row.get('weight_class')):
            edge_data['weight_classes'].add(row['weight_class'])

        # Track wins (u is always red, v is always blue in this edge)
        winner = row.get('winner', '').lower()
        if winner == 'red':
            edge_data['red_wins'] += 1
        elif winner == 'blue':
            edge_data['blue_wins'] += 1

    print(f"Rivalry graph built:")
    print(f"  Nodes (fighters): {G.number_of_nodes():,}")
    print(f"  Edges (rivalries): {G.number_of_edges():,}")

    return G


# ============================================================================
# DOMINANCE GRAPH (DIRECTED)
# ============================================================================

def build_dominance_graph(fights):
    """
    Build a directed dominance graph from fight data.

    Directed edges point from winner to loser.

    Args:
        fights: pandas.DataFrame from build_fights_table()

    Returns:
        networkx.DiGraph: Directed dominance graph

    Node attributes:
        - fighter_id: canonical fighter ID

    Edge attributes:
        - n_wins: number of times the source fighter beat the target fighter
    """
    G = nx.DiGraph()

    print(f"\nBuilding dominance graph from {len(fights):,} fights...")

    for idx, row in fights.iterrows():
        red = row['red_id']
        blue = row['blue_id']
        winner = row.get('winner', '').lower()

        # Skip if either fighter ID is missing
        if pd.isna(red) or pd.isna(blue) or red == '' or blue == '':
            continue

        # Skip draws and no contests
        if winner not in ['red', 'blue']:
            continue

        # Determine winner and loser
        if winner == 'red':
            u, v = red, blue  # edge: red → blue (red beat blue)
        else:  # winner == 'blue'
            u, v = blue, red  # edge: blue → red (blue beat red)

        # Add nodes if they don't exist
        if not G.has_node(u):
            G.add_node(u)
        if not G.has_node(v):
            G.add_node(v)

        # Initialize or update edge
        if not G.has_edge(u, v):
            G.add_edge(u, v, n_wins=0)

        G[u][v]['n_wins'] += 1

    print(f"Dominance graph built:")
    print(f"  Nodes (fighters): {G.number_of_nodes():,}")
    print(f"  Edges (win relationships): {G.number_of_edges():,}")

    return G


# ============================================================================
# GRAPH EXPORT UTILITIES
# ============================================================================

def export_graph_gexf(G, path):
    """
    Export graph to GEXF format (for Gephi, etc.).

    Args:
        G: networkx.Graph or DiGraph
        path: output file path
    """
    path = Path(path)

    # Convert incompatible types for GEXF export
    G_export = G.copy()
    for u, v, data in G_export.edges(data=True):
        # Convert sets to lists
        if 'weight_classes' in data:
            data['weight_classes'] = ','.join(sorted(data['weight_classes']))
        # Convert datetime to string
        if 'last_fight_date' in data:
            data['last_fight_date'] = str(data['last_fight_date'])

    nx.write_gexf(G_export, path)
    print(f"  ✓ Exported to GEXF: {path}")


def export_graph_gpickle(G, path):
    """
    Export graph to pickle format (preserves all Python objects).

    Args:
        G: networkx.Graph or DiGraph
        path: output file path
    """
    import pickle
    path = Path(path)
    with open(path, 'wb') as f:
        pickle.dump(G, f)
    print(f"  ✓ Exported to pickle: {path}")


def print_graph_stats(G, graph_type="Graph"):
    """
    Print basic statistics about a graph.

    Args:
        G: networkx.Graph or DiGraph
        graph_type: name/type of graph for display
    """
    print(f"\n{graph_type} Statistics:")
    print("-" * 60)
    print(f"  Nodes: {G.number_of_nodes():,}")
    print(f"  Edges: {G.number_of_edges():,}")

    if G.number_of_nodes() > 0:
        degrees = dict(G.degree())
        avg_degree = sum(degrees.values()) / len(degrees)
        print(f"  Average degree: {avg_degree:.2f}")

        if isinstance(G, nx.DiGraph):
            in_degrees = dict(G.in_degree())
            out_degrees = dict(G.out_degree())
            avg_in = sum(in_degrees.values()) / len(in_degrees)
            avg_out = sum(out_degrees.values()) / len(out_degrees)
            print(f"  Average in-degree: {avg_in:.2f}")
            print(f"  Average out-degree: {avg_out:.2f}")

        # Connected components
        if isinstance(G, nx.DiGraph):
            n_components = nx.number_weakly_connected_components(G)
        else:
            n_components = nx.number_connected_components(G)
        print(f"  Connected components: {n_components}")

    print("-" * 60)
