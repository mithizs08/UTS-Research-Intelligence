"""
networks.py — Module 2: Collaboration Network Analysis
Builds institution-level (primary) and author-level (secondary) co-authorship
networks from the works DataFrame, plus centrality and community detection.
"""
from collections import defaultdict
from itertools import combinations

import networkx as nx
import pandas as pd
import community as community_louvain  # python-louvain, imported as `community`


def build_institution_network(df: pd.DataFrame) -> nx.Graph:
    """
    Institution-level co-authorship network (recommended primary network —
    robust to author-disambiguation noise). Edge weight = number of
    co-authored works between two institutions.
    """
    G = nx.Graph()
    for _, row in df.iterrows():
        insts = set()
        for a in row["authorships"]:
            for inst in a.get("institutions", []):
                name = inst.get("display_name")
                if name:
                    insts.add(name)
        insts = sorted(insts)
        for inst in insts:
            G.add_node(inst)
        for i1, i2 in combinations(insts, 2):
            if G.has_edge(i1, i2):
                G[i1][i2]["weight"] += 1
            else:
                G.add_edge(i1, i2, weight=1)
    return G


def build_author_network(df: pd.DataFrame, min_edge_weight: int = 1) -> nx.Graph:
    """
    Author-level co-authorship network. Noisier (author disambiguation),
    so use as a secondary / supplementary view.
    """
    G = nx.Graph()
    for _, row in df.iterrows():
        authors = sorted({
            a["author"]["display_name"]
            for a in row["authorships"]
            if a.get("author", {}).get("display_name")
        })
        for a in authors:
            G.add_node(a)
        for a1, a2 in combinations(authors, 2):
            if G.has_edge(a1, a2):
                G[a1][a2]["weight"] += 1
            else:
                G.add_edge(a1, a2, weight=1)
    if min_edge_weight > 1:
        weak_edges = [(u, v) for u, v, d in G.edges(data=True) if d["weight"] < min_edge_weight]
        G.remove_edges_from(weak_edges)
        G.remove_nodes_from(list(nx.isolates(G)))
    return G


def network_summary(G: nx.Graph) -> dict:
    components = list(nx.connected_components(G))
    giant = max(components, key=len) if components else set()
    return {
        "n_nodes": G.number_of_nodes(),
        "n_edges": G.number_of_edges(),
        "density": round(nx.density(G), 4),
        "n_components": len(components),
        "giant_component_size": len(giant),
        "giant_component_share": round(len(giant) / G.number_of_nodes(), 3) if G.number_of_nodes() else 0,
    }


def top_by_centrality(G: nx.Graph, n: int = 15) -> pd.DataFrame:
    """Rank nodes by degree, betweenness, and eigenvector centrality."""
    degree = dict(G.degree(weight="weight"))
    # Exact betweenness is O(V*E); on graphs this size it's effectively
    # unrunnable, so sample source nodes (k) for an approximate score.
    k = min(500, G.number_of_nodes())
    betweenness = nx.betweenness_centrality(G, k=k, weight="weight", seed=42)
    try:
        eigenvector = nx.eigenvector_centrality(G, weight="weight", max_iter=1000)
    except nx.PowerIterationFailedConvergence:
        eigenvector = {n_: 0 for n_ in G.nodes()}

    df = pd.DataFrame({
        "node": list(G.nodes()),
        "degree": [degree[n_] for n_ in G.nodes()],
        "betweenness": [betweenness[n_] for n_ in G.nodes()],
        "eigenvector": [eigenvector[n_] for n_ in G.nodes()],
    })
    return df.sort_values("degree", ascending=False).head(n)


def detect_communities(G: nx.Graph, seed: int = 42) -> dict:
    """Louvain community detection. Returns {node: community_id}."""
    return community_louvain.best_partition(G, weight="weight", random_state=seed)


def community_report(G: nx.Graph, partition: dict) -> pd.DataFrame:
    """Size of each detected community, sorted largest first."""
    sizes = defaultdict(int)
    for node, comm_id in partition.items():
        sizes[comm_id] += 1
    return (
        pd.DataFrame(sizes.items(), columns=["community_id", "size"])
        .sort_values("size", ascending=False)
        .reset_index(drop=True)
    )
