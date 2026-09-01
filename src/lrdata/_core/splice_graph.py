"""Per-gene splice graph + bubble detection.

Builds a classical splicing-graph representation (Heber et al. 2002,
"Splicing graphs and EST assembly problem", Bioinformatics 18) and
walks paths between (source, sink) pairs to enumerate alternative-
splicing bubbles, classifying each by the local geometry of its two
canonical paths.

For a gene, build a directed graph where:

  - **Nodes** are splice sites (donor and acceptor positions, plus
    transcript start sites (TSS) and polyadenylation sites (PAS)
    represented as terminal sentinels).
  - **Edges** connect consecutive sites traversed by a transcript:
    an exon edge (same transcript, two adjacent sites on an exonic
    block) or an intron edge (the splice from a donor to an acceptor).

A **bubble** is a (source, sink) pair that has ≥2 distinct paths
between them through the graph. Each bubble represents a local
alternative-splicing event.

Needs the optional ``graph`` extra (networkx).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from importlib.util import find_spec
from typing import Literal

if find_spec("networkx") is None:
    raise ImportError(
        "lrdata's splice-graph view needs the optional dependency "
        "networkx — install it with: pip install 'lrdata[graph]'"
    )

import networkx as nx
import pandas as pd

BubbleType = Literal["SE", "A5SS", "A3SS", "MX", "RI", "ALE", "AFE", "COMPLEX"]


@dataclass
class Bubble:
    """One alternative-splicing bubble within a gene."""

    source: tuple[str, int]
    sink: tuple[str, int]
    paths: list[list[tuple[str, int]]]
    type: BubbleType
    path_transcripts: list[list[str]] = field(default_factory=list)


@dataclass
class SpliceGraph:
    """Per-gene splice graph + the bubbles found in it."""

    gene_id: str
    graph: nx.DiGraph
    bubbles: list[Bubble]

    def __repr__(self) -> str:
        return (
            f"<SpliceGraph gene={self.gene_id!r} "
            f"nodes={self.graph.number_of_nodes()} "
            f"edges={self.graph.number_of_edges()} "
            f"bubbles={len(self.bubbles)}>"
        )


def build_splice_graph(
    catalog,
    gene_id: str,
    *,
    include_termini: bool = True,
    max_paths_per_bubble: int = 8,
) -> SpliceGraph:
    """Build a per-gene splice graph and detect bubbles.

    This is the **structural / visualization** view of alternative splicing,
    scoped to one gene: a graph whose paths are the isoforms, plus the
    ``bubbles`` (alternative regions) with the transcripts that take each
    path. Bubble ``type`` is a coarse geometric label — for standardized,
    quantification-ready event calls across the genome use
    :func:`lrdata._core.events.detect_events`.

    Parameters
    ----------
    catalog
        :class:`~lrdata.TranscriptCatalog`.
    gene_id
        Gene to analyze (must be in ``catalog.genes.index``).
    include_termini
        When True (default), TSS and PAS nodes are added.
    max_paths_per_bubble
        Cap path-enumeration per (source, sink) pair.

    Raises
    ------
    KeyError
        ``gene_id`` not in ``catalog.genes``.
    ValueError
        Gene has no exons, or the splice graph contains a cycle.
    """
    if gene_id not in catalog.genes.index:
        raise KeyError(
            f"build_splice_graph: gene_id={gene_id!r} not in catalog.genes."
        )
    tx_ids = list(
        catalog.transcripts.index[catalog.transcripts["gene_id"] == gene_id]
    )
    if not tx_ids:
        raise ValueError(
            f"build_splice_graph: gene_id={gene_id!r} has no transcripts."
        )
    exons = catalog.exons[catalog.exons["tx_id"].isin(tx_ids)].copy()
    if exons.empty:
        raise ValueError(
            f"build_splice_graph: gene_id={gene_id!r} has no exons in "
            f"catalog.exons."
        )
    strand = str(exons.iloc[0]["strand"])
    if strand not in ("+", "-"):
        raise ValueError(
            f"build_splice_graph: gene_id={gene_id!r} has unparseable "
            f"strand {strand!r}."
        )

    g = nx.DiGraph()
    edge_tx: dict[tuple, set[str]] = {}

    for tx_id in tx_ids:
        tx_exons = exons[exons["tx_id"] == tx_id].sort_values("start")
        if tx_exons.empty:
            continue
        starts = tx_exons["start"].astype(int).tolist()
        ends = tx_exons["end"].astype(int).tolist()
        order = list(range(len(starts)))
        if strand == "-":
            order = list(reversed(order))

        path_nodes: list[tuple[str, int]] = []
        node_roles: list[str] = []
        if include_termini:
            tss_pos = (starts[order[0]] if strand == "+" else ends[order[0]])
            path_nodes.append(("TSS", int(tss_pos)))
            node_roles.append("tss")

        for k, i in enumerate(order):
            acceptor_pos = starts[i] if strand == "+" else ends[i]
            donor_pos = ends[i] if strand == "+" else starts[i]
            is_first = (k == 0)
            is_last = (k == len(order) - 1)
            if not (is_first and include_termini):
                path_nodes.append(("site", int(acceptor_pos)))
                node_roles.append("acc")
            if is_last and include_termini:
                path_nodes.append(("PAS", int(donor_pos)))
                node_roles.append("pas")
            else:
                path_nodes.append(("site", int(donor_pos)))
                node_roles.append("don")

        for j in range(len(path_nodes) - 1):
            n0 = path_nodes[j]
            n1 = path_nodes[j + 1]
            # An edge is intronic when it leaves a donor and enters an
            # acceptor (the splice between two exons); every other edge spans
            # an exon body. This kind is what separates intron retention from
            # exon skipping in _classify_bubble.
            kind = (
                "intron"
                if node_roles[j] == "don" and node_roles[j + 1] == "acc"
                else "exon"
            )
            if g.has_edge(n0, n1):
                g.edges[n0, n1].setdefault("kind", kind)
            else:
                g.add_edge(n0, n1, kind=kind)
            edge_tx.setdefault((n0, n1), set()).add(tx_id)

    bubbles = _find_bubbles(
        g, edge_tx=edge_tx, max_paths_per_bubble=max_paths_per_bubble,
        strand=strand,
    )
    return SpliceGraph(gene_id=str(gene_id), graph=g, bubbles=bubbles)


def _find_bubbles(
    g: nx.DiGraph,
    *,
    edge_tx: dict[tuple, set[str]],
    max_paths_per_bubble: int,
    strand: str,
) -> list[Bubble]:
    """Enumerate (s, t) pairs with ≥2 distinct simple paths."""
    out: list[Bubble] = []
    sources = [n for n in g.nodes() if g.out_degree(n) >= 2]
    sinks = [n for n in g.nodes() if g.in_degree(n) >= 2]
    if not sources or not sinks:
        return out
    if not nx.is_directed_acyclic_graph(g):
        raise ValueError(
            "splice graph has a cycle — input transcripts may have "
            "overlapping / nested exons that violate the canonical "
            "5'→3' traversal. Inspect catalog.exons for the gene."
        )
    topo = {n: i for i, n in enumerate(nx.topological_sort(g))}

    for s in sources:
        s_idx = topo[s]
        downstream_sinks = sorted(
            (t for t in sinks if topo[t] > s_idx),
            key=lambda t: topo[t],
        )
        for t in downstream_sinks:
            paths = list(_simple_paths_capped(g, s, t, max_paths_per_bubble))
            if len(paths) < 2:
                continue
            inner_sinks_passed = False
            for p in paths:
                for v in p[1:-1]:
                    if v in sinks and topo[v] < topo[t] and topo[v] > s_idx:
                        inner_sinks_passed = True
                        break
                if inner_sinks_passed:
                    break
            if inner_sinks_passed:
                continue
            bubble_type = _classify_bubble(
                g=g, source=s, sink=t, paths=paths, strand=strand,
            )
            path_txs = _paths_to_transcripts(paths, edge_tx)
            out.append(Bubble(
                source=s, sink=t, paths=paths,
                type=bubble_type, path_transcripts=path_txs,
            ))
    return out


def _simple_paths_capped(g, s, t, max_paths):
    count = 0
    for p in nx.all_simple_paths(g, s, t):
        yield p
        count += 1
        if count >= max_paths:
            return


def _paths_to_transcripts(paths, edge_tx) -> list[list[str]]:
    out: list[list[str]] = []
    for p in paths:
        if len(p) < 2:
            out.append([])
            continue
        edges = [(p[i], p[i + 1]) for i in range(len(p) - 1)]
        tx_sets = [edge_tx.get(e, set()) for e in edges]
        if not tx_sets:
            out.append([])
            continue
        inter = set.intersection(*tx_sets) if all(tx_sets) else set()
        out.append(sorted(inter))
    return out


def _classify_bubble(
    *,
    g: nx.DiGraph,
    source: tuple[str, int],
    sink: tuple[str, int],
    paths: list[list[tuple[str, int]]],
    strand: str,
) -> BubbleType:
    """Pick a bubble-type label from the geometry of the two paths.

    This is a coarse, geometry-based heuristic intended for *structural*
    inspection. For standardized, quantification-ready event calls use
    :func:`lrdata._core.events.detect_events` instead.
    """
    if len(paths) > 2:
        return "COMPLEX"
    p1, p2 = paths[0], paths[1]
    if source[0] == "TSS":
        return "AFE"
    if sink[0] == "PAS":
        return "ALE"

    n_inner_1 = len(p1) - 2
    n_inner_2 = len(p2) - 2

    # When one path is a single edge (no inner splice site), the *kind* of
    # that edge decides the call — inner-node counts alone cannot, since both
    # SE and RI are {0, 2}. A single EXON edge means the other path splices
    # within a retained-intron exon (RI); a single INTRON edge means the other
    # path detours through skipped exon(s) (SE).
    if n_inner_1 == 0 or n_inner_2 == 0:
        straight = p1 if n_inner_1 == 0 else p2
        detour = p2 if n_inner_1 == 0 else p1
        if g.edges[straight[0], straight[1]].get("kind") == "exon":
            return "RI"
        # straight edge is intronic → exon skipping; a single skipped cassette
        # adds exactly one inner exon (two inner nodes) to the detour.
        return "SE" if len(detour) - 2 == 2 else "COMPLEX"

    if n_inner_1 == 2 and n_inner_2 == 2:
        return "MX"
    if p1[1] != p2[1] and p1[-2] == p2[-2]:
        return "A5SS" if strand == "+" else "A3SS"
    if p1[1] == p2[1] and p1[-2] != p2[-2]:
        return "A3SS" if strand == "+" else "A5SS"
    return "COMPLEX"
