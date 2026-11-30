"""Per-gene splicing graph and its alternative-splicing bubbles.

The graph is the splicing graph of Heber et al. 2002 (*Bioinformatics* 18
Suppl 1:S181); bubbles and their AS codes follow Sammeth et al. 2008
(*PLoS Comput Biol* 4:e1000147, ASTALAVISTA) as implemented by
Bioconductor's SplicingGraphs.

**Sites.** A node is ``(pos, kind)`` with ``kind`` ``"exon_start"`` or
``"exon_end"`` *in transcription order* (an acceptor or TSS / a donor or
TES), so an exon start and an exon end at one coordinate are two nodes.
Sites are numbered ``1 … n`` along transcription; the virtual root ``R``
(``0``) precedes every transcript's first site and the virtual leaf ``L``
(``n + 1``) follows its last. A transcript is the path
``R → start₁ → end₁ → start₂ → … → endₖ → L``.

**Bubbles.** Sites ``i < j`` form a bubble when at least two transcripts
pass through both and no site between them is shared by all of those
transcripts. Its *variants* are the distinct site chains those transcripts
take from ``i`` to ``j``; only real transcripts define them, no path of
the graph is enumerated.

**AS code.** The sites the variants use are numbered ``1 … k`` along
transcription and each variant is spelled as numbers followed by ``-``
(exon start) or ``^`` (exon end); the first symbol is ``[`` when the bubble
starts at ``R``, the last ``]`` when it ends at ``L``, and an empty variant
is ``0``. Variants are sorted and joined by commas. The code is written in
transcription order, so it does not depend on the strand.
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass

import numpy as np
import pandas as pd

#: AS codes with a name; every other bubble is ``COMPLEX``.
BUBBLE_TYPES: dict[str, str] = {
    "0,1-2^": "SE",
    "1^,2^": "A5SS",
    "1-,2-": "A3SS",
    "0,1^2-": "RI",
    "1-2^,3-4^": "MX",
    "1[2^,3[4^": "AFE",
    "1-2],3-4]": "ALE",
}

_BUBBLE_COLS = ["source", "sink", "d", "ascode", "type", "paths", "transcripts"]


@dataclass
class SpliceGraph:
    """One gene's splicing graph and bubbles.

    Attributes
    ----------
    gene_id, strand
        The gene and its strand.
    sites
        Index ``site_id``; ``pos`` (``<NA>`` for ``R`` / ``L``) and ``kind``
        (``"R"``, ``"exon_start"``, ``"exon_end"``, ``"L"``).
    edges
        ``source``, ``target`` (site ids), ``kind`` (``"exon"``,
        ``"intron"``, or ``"terminal"`` for an edge from ``R`` or to ``L``)
        and ``tx_ids``, the transcripts using the edge.
    tx_paths
        ``tx_id`` → its list of site ids.
    bubbles
        One row per bubble: ``source``, ``sink`` (site ids), ``d`` (number
        of variants), ``ascode``, ``type``, and per variant, in ``ascode``
        order, ``paths`` (the site ids between source and sink) and
        ``transcripts``.
    """

    gene_id: str
    strand: str
    sites: pd.DataFrame
    edges: pd.DataFrame
    tx_paths: pd.Series
    bubbles: pd.DataFrame

    def __repr__(self) -> str:
        return (
            f"<SpliceGraph gene={self.gene_id!r} sites={len(self.sites)} "
            f"edges={len(self.edges)} bubbles={len(self.bubbles)}>"
        )


def build_splice_graph(catalog, gene_id: str, *, include_termini: bool = True) -> SpliceGraph:
    """Build one gene's splicing graph and find its bubbles.

    This is the **structural** view of a gene: how its isoforms branch and
    merge, and which transcripts take which variant. For event calls to
    quantify (ψ, genome-wide, SUPPA2's ids) use
    :func:`lrdata._core.events.detect_events`.

    The seven named ``type`` values are ``SE``, ``A5SS``, ``A3SS``, ``RI``,
    ``MX``, ``AFE`` and ``ALE``; a bubble with any other AS code — three or
    more variants, or two that differ by more than one of those patterns —
    is ``COMPLEX``. Transcripts that start or end at different sites make
    bubbles at ``R`` / ``L``, most of them ``COMPLEX``; select
    ``bubbles[bubbles["type"] != "COMPLEX"]`` for the simple events.

    Parameters
    ----------
    catalog
        :class:`~lrdata.TranscriptCatalog`.
    gene_id
        Gene ID to build the graph for.
    include_termini
        Keep the virtual root ``R`` and leaf ``L``, and with them the
        bubbles between alternative first or last exons. Without them the
        remaining sites, paths and bubbles are unchanged.

    Raises
    ------
    KeyError
        ``gene_id`` is not in ``catalog.genes``.
    ValueError
        The gene has no transcripts, a transcript has no exons or
        overlapping exons, an exon lies off the gene's chromosome or
        strand, or the strand is not ``+`` / ``-``.
    """
    tx_ids = catalog.transcripts_of_gene(gene_id)
    if not tx_ids:
        raise ValueError(f"build_splice_graph: gene {gene_id!r} has no transcripts.")
    chrom, strand = catalog.genes.loc[gene_id, ["chrom", "strand"]]
    if strand not in ("+", "-"):
        raise ValueError(f"build_splice_graph: gene {gene_id!r} has strand {strand!r}, not '+' or '-'.")
    exons = catalog.exons_of(tx_ids)
    if ((exons["chrom"] != chrom) | (exons["strand"] != strand)).any():
        raise ValueError(f"build_splice_graph: gene {gene_id!r} has exons off its chromosome or strand.")
    bare = sorted(set(tx_ids) - set(exons["tx_id"]))
    if bare:
        raise ValueError(f"build_splice_graph: transcript(s) {bare!r} of gene {gene_id!r} have no exons.")

    # Coordinates along transcription: the negated genomic ones on the minus strand.
    sign = 1 if strand == "+" else -1
    first, last = ("start", "end") if strand == "+" else ("end", "start")
    chains: dict[str, list[tuple[int, int]]] = {}
    for tid, g in exons.groupby("tx_id", sort=False):
        bounds = sorted(zip(sign * g[first].to_numpy(), sign * g[last].to_numpy()))
        chain = [site for a, b in bounds for site in ((int(a), 0), (int(b), 1))]
        if any(x >= y for x, y in zip(chain, chain[1:])):
            raise ValueError(f"build_splice_graph: transcript {tid!r} has overlapping exons.")
        chains[tid] = chain

    ordered = sorted({site for chain in chains.values() for site in chain})
    site_id = {site: k for k, site in enumerate(ordered, start=1)}
    n = len(ordered) + 2
    is_start = np.array([False] + [end == 0 for _, end in ordered] + [False])
    names = np.array(tx_ids, dtype=object)
    passes = np.zeros((len(names), n), dtype=bool)
    paths: list[list[int]] = []
    edge_txs: dict[tuple[int, int], list[str]] = defaultdict(list)
    for row, tid in enumerate(names):
        path = [0, *(site_id[site] for site in chains[tid]), n - 1]
        paths.append(path)
        passes[row, path] = True
        for edge in zip(path, path[1:]):
            edge_txs[edge].append(tid)

    sites = pd.DataFrame(
        {
            "pos": pd.array([pd.NA, *(sign * pos for pos, _ in ordered), pd.NA], dtype="Int64"),
            "kind": ["R", *("exon_end" if end else "exon_start" for _, end in ordered), "L"],
        },
        index=pd.RangeIndex(n, name="site_id"),
    )
    edges = pd.DataFrame(
        [
            (u, v, "terminal" if u == 0 or v == n - 1 else "exon" if is_start[u] else "intron", txs)
            for (u, v), txs in sorted(edge_txs.items())
        ],
        columns=["source", "target", "kind", "tx_ids"],
    )
    tx_paths = pd.Series(paths, index=pd.Index(names, name="tx_id"), dtype=object)
    bubbles = pd.DataFrame(_find_bubbles(passes, names, is_start, edges), columns=_BUBBLE_COLS)

    if not include_termini:
        sites = sites.iloc[1:-1]
        edges = edges[edges["kind"] != "terminal"].reset_index(drop=True)
        tx_paths = tx_paths.map(lambda path: path[1:-1])
        bubbles = bubbles[(bubbles["source"] != 0) & (bubbles["sink"] != n - 1)].reset_index(drop=True)
    return SpliceGraph(str(gene_id), strand, sites, edges, tx_paths, bubbles)


def _find_bubbles(passes: np.ndarray, names: np.ndarray, is_start: np.ndarray, edges: pd.DataFrame) -> list[tuple]:
    """The bubbles of a transcript × site matrix whose first and last columns are ``R`` and ``L``.

    Only sites that two edges leave can open a bubble and only sites that two
    edges enter can close one: transcripts that all leave ``i`` for the same
    site either share it or, when it is ``j``, have a single variant.
    """
    n = passes.shape[1]
    sources = np.flatnonzero(np.bincount(edges["source"], minlength=n) >= 2)
    sinks = np.flatnonzero(np.bincount(edges["target"], minlength=n) >= 2)
    out = []
    for i in sources:
        for j in sinks[sinks > i]:
            through = passes[:, i] & passes[:, j]
            if through.sum() < 2:
                continue
            inner = passes[through, i + 1:j]
            if inner.all(axis=0).any():
                continue
            used = np.flatnonzero(inner.any(axis=0))
            variants: dict[str, tuple[list[int], list[str]]] = {}
            for tid, row in zip(names[through], inner[:, used]):
                rank = np.flatnonzero(row)
                path = (used[rank] + i + 1).tolist()
                symbols = ["-" if is_start[site] else "^" for site in path]
                if path and i == 0:
                    symbols[0] = "["
                if path and j == n - 1:
                    symbols[-1] = "]"
                code = "".join(f"{k + 1}{s}" for k, s in zip(rank, symbols)) or "0"
                variants.setdefault(code, (path, []))[1].append(tid)
            if len(variants) < 2:
                continue
            codes = sorted(variants)
            ascode = ",".join(codes)
            out.append((
                int(i), int(j), len(codes), ascode, BUBBLE_TYPES.get(ascode, "COMPLEX"),
                [variants[c][0] for c in codes], [variants[c][1] for c in codes],
            ))
    return out
