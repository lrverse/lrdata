"""Per-gene splicing graph and its alternative-splicing bubbles.

The graph is the splicing graph of Heber et al. 2002 (*Bioinformatics* 18
Suppl 1:S181); bubbles and their AS codes follow Sammeth et al. 2008
(*PLoS Comput Biol* 4:e1000147, ASTALAVISTA) as implemented by
Bioconductor's SplicingGraphs.
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass

import numpy as np
import pandas as pd

from ._tables import _BUBBLE_SCHEMA, _empty_df, _group_intervals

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


@dataclass
class SpliceGraph:
    """One gene's splicing graph and bubbles."""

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


def build_splice_graph(
    catalog,
    gene_id: str,
    *,
    include_termini: bool = True,
) -> SpliceGraph:
    """Build one gene's splicing graph and find its ASTALAVISTA bubbles."""
    tx_ids = catalog.transcripts_of_gene(gene_id)
    if not tx_ids:
        raise ValueError(f"build_splice_graph: gene {gene_id!r} has no transcripts.")
    chrom = str(catalog.genes.at[gene_id, "chrom"])
    strand = str(catalog.genes.at[gene_id, "strand"])
    if strand not in ("+", "-"):
        raise ValueError(
            f"build_splice_graph: gene {gene_id!r} has strand {strand!r}, not '+' or '-'."
        )
    exons = catalog.exons_of(tx_ids)
    if len(exons):
        if ((exons["chrom"].to_numpy() != chrom) | (exons["strand"].to_numpy() != strand)).any():
            raise ValueError(
                f"build_splice_graph: gene {gene_id!r} has exons off its chromosome or strand."
            )
    grouped = _group_intervals(exons, deduplicate=False)
    bare = sorted(t for t in tx_ids if t not in grouped)
    if bare:
        raise ValueError(
            f"build_splice_graph: transcript(s) {bare!r} of gene {gene_id!r} have no exons."
        )

    # Coordinates along transcription: negated genomic coordinates on the minus strand.
    sign = 1 if strand == "+" else -1
    chains: dict[str, list[tuple[int, int]]] = {}
    for tid in tx_ids:
        raw_ivs = grouped[tid]
        if sign == 1:
            bounds = raw_ivs  # already sorted by (start, end)
        else:
            bounds = sorted((-e, -s) for s, e in raw_ivs)
        for idx, (a, b) in enumerate(bounds):
            if a > b:
                raise ValueError(
                    f"build_splice_graph: transcript {tid!r} has inverted exon coordinates."
                )
            if idx > 0 and a <= bounds[idx - 1][1] + 1:
                raise ValueError(
                    f"build_splice_graph: transcript {tid!r} has overlapping or touching exons."
                )
        chains[tid] = [site for a, b in bounds for site in ((a, 0), (b, 1))]

    ordered = sorted({site for chain in chains.values() for site in chain})
    site_id = {site: k for k, site in enumerate(ordered, start=1)}
    n = len(ordered) + 2
    is_start = [False] + [end == 0 for _, end in ordered] + [False]

    site_mask = [0] * n
    paths: list[list[int]] = []
    edge_txs: dict[tuple[int, int], list[str]] = defaultdict(list)
    for row, tid in enumerate(tx_ids):
        bit = 1 << row
        path = [0, *(site_id[site] for site in chains[tid]), n - 1]
        paths.append(path)
        for s in path:
            site_mask[s] |= bit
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
    tx_paths = pd.Series(paths, index=pd.Index(tx_ids, name="tx_id"), dtype=object)

    bubble_rows = _find_bubbles(
        site_mask, tx_ids, is_start, edges, n, include_termini=include_termini,
    )
    if bubble_rows:
        cols = list(zip(*bubble_rows))
        bubbles = pd.DataFrame(
            {
                name: pd.Series(vals, dtype=dtype)
                for (name, dtype), vals in zip(_BUBBLE_SCHEMA.items(), cols)
            }
        )
    else:
        bubbles = _empty_df(_BUBBLE_SCHEMA)

    if not include_termini:
        sites = sites.iloc[1:-1]
        edges = edges[edges["kind"] != "terminal"].reset_index(drop=True)
        tx_paths = tx_paths.map(lambda path: path[1:-1])
    return SpliceGraph(str(gene_id), strand, sites, edges, tx_paths, bubbles)


def _find_bubbles(
    site_mask: list[int],
    names: list[str],
    is_start: list[bool],
    edges: pd.DataFrame,
    n: int,
    *,
    include_termini: bool,
) -> list[tuple]:
    """Find ASTALAVISTA bubbles using short-circuiting transcript bitmasks."""
    if not len(edges):
        return []
    sources = np.flatnonzero(np.bincount(edges["source"].to_numpy(), minlength=n) >= 2)
    sinks = np.flatnonzero(np.bincount(edges["target"].to_numpy(), minlength=n) >= 2)
    if not include_termini:
        sources = sources[sources != 0]
        sinks = sinks[sinks != n - 1]

    sinks_list = sinks.tolist()
    last_site = n - 1
    out: list[tuple] = []

    for i in sources.tolist():
        mi = site_mask[i]
        for j in sinks_list:
            if j <= i:
                continue
            through = mi & site_mask[j]
            if through.bit_count() < 2:
                continue

            shared = False
            used: list[int] = []
            for k in range(i + 1, j):
                mk = site_mask[k] & through
                if mk:
                    if mk == through:
                        shared = True
                        break
                    used.append(k)
            if shared or not used:
                continue

            # Group transcripts by their site-rank tuple along ``used``.
            used_masks = [site_mask[k] for k in used]
            variants: dict[tuple[int, ...], list[str]] = {}
            tmp = through
            while tmp:
                lsb = tmp & -tmp
                r = lsb.bit_length() - 1
                tmp ^= lsb
                rank = tuple(pos for pos, um in enumerate(used_masks) if um & lsb)
                lst = variants.get(rank)
                if lst is None:
                    variants[rank] = [names[r]]
                else:
                    lst.append(names[r])

            sorted_ranks = sorted(variants)
            codes: list[str] = []
            var_paths: list[list[int]] = []
            var_txs: list[list[str]] = []
            for rank in sorted_ranks:
                path = [used[pos] for pos in rank]
                var_paths.append(path)
                var_txs.append(variants[rank])
                if not rank:
                    codes.append("0")
                else:
                    symbols = ["-" if is_start[s] else "^" for s in path]
                    if i == 0:
                        symbols[0] = "["
                    if j == last_site:
                        symbols[-1] = "]"
                    codes.append(
                        "".join(f"{pos + 1}{sym}" for pos, sym in zip(rank, symbols))
                    )
            ascode = ",".join(codes)
            out.append((
                i, j, len(codes), ascode, BUBBLE_TYPES.get(ascode, "COMPLEX"),
                var_paths, var_txs,
            ))
    return out
