"""Local splicing events, as SUPPA2 ``generateEvents`` defines them (strict boundaries).

==========  =========================================================
Type        Definition
==========  =========================================================
SE          Skipped exon — an exon between two exons U and D, where
            another transcript splices U directly to D.
A5SS        Alternative 5' splice site — two introns sharing their
A3SS        acceptor (A5SS) or donor (A3SS) whose other ends differ,
            the alternative site lying inside the exon of the
            transcript with the longer exon.
RI          Retained intron — an intron between two exons, where
            another transcript has one exon spanning both exactly.
MX          Mutually exclusive exons — two non-overlapping exons each
            between the same U end and D start.
AF          Alternative first exon — non-overlapping first exons
AL          (last exons for AL) splicing to the same second-exon
            start (penultimate-exon end).
==========  =========================================================

Event ids are SUPPA2's (``<gene_id>;<TYPE>:<chrom>:<coords>:<strand>``,
exon-boundary coordinates; SUPPA2 writes A5SS / A3SS as ``A5`` / ``A3``).
``inclusion_junctions`` / ``exclusion_junctions`` (and optional
``inclusion_transcripts`` / ``exclusion_transcripts``) are stored as
immutable ``tuple[str, ...]``.
"""

from __future__ import annotations

import warnings
from bisect import bisect_right
from collections import defaultdict
from collections.abc import Iterable

import numpy as np
import pandas as pd

from ._tables import (
    _EVENT_SCHEMA,
    _EVENT_TX_SCHEMA,
    _empty_df,
    _group_intervals,
    _junction_ids_by_coords,
)

EVENT_TYPES: tuple[str, ...] = ("SE", "A5SS", "A3SS", "RI", "MX", "AF", "AL")
_DIRECTIONAL_TYPES: frozenset[str] = frozenset({"A5SS", "A3SS", "AF", "AL"})
_ID_TYPE = {"A5SS": "A5", "A3SS": "A3"}


def detect_events(
    transcripts: pd.DataFrame,
    exons: pd.DataFrame,
    junctions: pd.DataFrame,
    *,
    types: Iterable[str] = EVENT_TYPES,
    min_transcripts_per_gene: int = 2,
    include_transcripts: bool = False,
) -> pd.DataFrame:
    """Detect local splicing events from catalog tables, as SUPPA2 does.

    Parameters
    ----------
    transcripts
        Catalog transcripts table (indexed by ``tx_id``).
    exons
        Long-form exons table.
    junctions
        Catalog junctions table; every intron between adjacent exons of a
        transcript must be in it.
    types
        Event types to detect. Default: all seven.
    min_transcripts_per_gene
        Skip genes with fewer than this many exon-bearing transcripts (default 2).
    include_transcripts
        When ``True``, also include ``inclusion_transcripts`` and
        ``exclusion_transcripts`` (``tuple[str, ...]``) columns (needed e.g.
        for transcript-level PSI on ``RI`` events). Default ``False``.

    Returns
    -------
    pandas.DataFrame
        Events indexed by SUPPA2 ``event_id``.
    """
    requested = set(types)
    unknown = requested - set(EVENT_TYPES)
    if unknown:
        raise ValueError(
            f"Unknown event types: {sorted(unknown)!r}. "
            f"Valid: {EVENT_TYPES}."
        )

    schema = _EVENT_TX_SCHEMA if include_transcripts else _EVENT_SCHEMA
    if not len(transcripts) or not len(exons) or not requested:
        return _empty_df(schema, index_name="event_id")

    jid_by_key = _junction_ids_by_coords(junctions)
    exons_by_tx = _group_intervals(exons, deduplicate=True)

    # Single-pass transcript grouping (zero pandas groupby DataFrame slices).
    loci: dict[tuple[str, str, str], list[str]] = defaultdict(list)
    for tid, gid, chrom, strand in zip(
        transcripts.index.to_numpy(),
        transcripts["gene_id"].to_numpy(),
        transcripts["chrom"].to_numpy(),
        transcripts["strand"].to_numpy(),
    ):
        loci[(str(gid), str(chrom), str(strand))].append(str(tid))

    event_ids: list[str] = []
    ev_type: list[str] = []
    ev_gene: list[str] = []
    ev_chrom: list[str] = []
    ev_start: list[int] = []
    ev_end: list[int] = []
    ev_strand: list[str] = []
    ev_incl_j: list[tuple[str, ...]] = []
    ev_excl_j: list[tuple[str, ...]] = []
    ev_incl_t: list[tuple[str, ...]] = []
    ev_excl_t: list[tuple[str, ...]] = []

    n_unstranded_skipped = 0
    ordered_types = [t for t in EVENT_TYPES if t in requested]
    want_directional = bool(requested & _DIRECTIONAL_TYPES)

    for (gene_id, chrom, strand), tx_ids in loci.items():
        tx_pairs = [(t, exons_by_tx[t]) for t in tx_ids if t in exons_by_tx]
        if len(tx_pairs) < min_transcripts_per_gene:
            continue
        if strand not in ("+", "-"):
            if want_directional:
                n_unstranded_skipped += 1
            active_types = [t for t in ordered_types if t not in _DIRECTIONAL_TYPES]
            if not active_types:
                continue
        else:
            active_types = ordered_types

        gene = _Gene(
            gene_id, chrom, strand, tx_pairs, jid_by_key,
            need_triples=("SE" in active_types or "MX" in active_types),
            include_transcripts=include_transcripts,
        )
        for etype in active_types:
            for eid, alt0, alt1, incl_j, excl_j, incl_t, excl_t in gene.events(etype):
                event_ids.append(eid)
                ev_type.append(etype)
                ev_gene.append(gene_id)
                ev_chrom.append(chrom)
                ev_start.append(alt0)
                ev_end.append(alt1)
                ev_strand.append(strand)
                ev_incl_j.append(incl_j)
                ev_excl_j.append(excl_j)
                if include_transcripts:
                    ev_incl_t.append(incl_t)
                    ev_excl_t.append(excl_t)

    if n_unstranded_skipped:
        warnings.warn(
            f"detect_events: skipped directional event types (A5SS/A3SS/AF/AL) "
            f"on {n_unstranded_skipped} unstranded locus/loci (strand not '+' or '-').",
            stacklevel=2,
        )

    if not event_ids:
        return _empty_df(schema, index_name="event_id")

    data: dict[str, object] = {
        "event_type": ev_type,
        "gene_id": ev_gene,
        "chrom": ev_chrom,
        "alt_start": np.asarray(ev_start, dtype=np.int64),
        "alt_end": np.asarray(ev_end, dtype=np.int64),
        "strand": ev_strand,
        "inclusion_junctions": ev_incl_j,
        "exclusion_junctions": ev_excl_j,
    }
    if include_transcripts:
        data["inclusion_transcripts"] = ev_incl_t
        data["exclusion_transcripts"] = ev_excl_t
    return pd.DataFrame(data, index=pd.Index(event_ids, name="event_id"))


class _Gene:
    """One ``(gene, chrom, strand)`` locus: sorted exons per transcript."""

    __slots__ = (
        "gene_id", "chrom", "strand", "tx_pairs", "_jid_by_key",
        "introns", "adj_exons", "triples", "_include_tx",
        "_txs_by_intron", "_txs_by_intron_left", "_txs_by_intron_right",
        "_txs_by_adj", "_txs_by_exon", "_txs_by_triple",
        "_txs_by_first", "_txs_by_last",
    )

    def __init__(
        self,
        gene_id: str,
        chrom: str,
        strand: str,
        tx_pairs: list[tuple[str, list[tuple[int, int]]]],
        jid_by_key: dict[tuple[str, int, int, str], str],
        *,
        need_triples: bool,
        include_transcripts: bool,
    ) -> None:
        self.gene_id = gene_id
        self.chrom = chrom
        self.strand = strand
        self.tx_pairs = tx_pairs
        self._jid_by_key = jid_by_key
        self._include_tx = include_transcripts

        introns: set[tuple[int, int]] = set()
        adj_exons: set[tuple[tuple[int, int], tuple[int, int]]] = set()
        triples: set[tuple[int, int, int, int]] = set()

        txs_by_intron: dict[tuple[int, int], list[str]] = defaultdict(list)
        txs_by_intron_left: dict[tuple[int, int], list[tuple[str, int]]] = defaultdict(list)
        txs_by_intron_right: dict[tuple[int, int], list[tuple[str, int]]] = defaultdict(list)
        txs_by_adj: dict[tuple[tuple[int, int], tuple[int, int]], list[str]] = defaultdict(list)
        txs_by_exon: dict[tuple[int, int], list[str]] = defaultdict(list)
        txs_by_triple: dict[tuple[int, int, int, int], list[str]] = defaultdict(list)
        txs_by_first: dict[tuple[tuple[int, int], int], list[str]] = defaultdict(list)
        txs_by_last: dict[tuple[int, tuple[int, int]], list[str]] = defaultdict(list)

        for tid, exs in tx_pairs:
            if include_transcripts:
                for ex in exs:
                    txs_by_exon[ex].append(tid)
                if len(exs) >= 2:
                    txs_by_first[(exs[0], exs[1][0])].append(tid)
                    txs_by_last[(exs[-2][1], exs[-1])].append(tid)
            for a, b in zip(exs, exs[1:]):
                pair = (a[1], b[0])
                introns.add(pair)
                adj_exons.add((a, b))
                if include_transcripts:
                    txs_by_intron[pair].append(tid)
                    txs_by_intron_left[pair].append((tid, a[0]))
                    txs_by_intron_right[pair].append((tid, b[1]))
                    txs_by_adj[(a, b)].append(tid)
            if need_triples and len(exs) >= 3:
                for u, m, d in zip(exs, exs[1:], exs[2:]):
                    tr = (u[1], m[0], m[1], d[0])
                    triples.add(tr)
                    if include_transcripts:
                        txs_by_triple[tr].append(tid)

        self.introns = introns
        self.adj_exons = adj_exons
        self.triples = triples
        self._txs_by_intron = txs_by_intron
        self._txs_by_intron_left = txs_by_intron_left
        self._txs_by_intron_right = txs_by_intron_right
        self._txs_by_adj = txs_by_adj
        self._txs_by_exon = txs_by_exon
        self._txs_by_triple = txs_by_triple
        self._txs_by_first = txs_by_first
        self._txs_by_last = txs_by_last

    def jid(self, exon_end: int, next_start: int) -> str:
        key = (self.chrom, exon_end + 1, next_start - 1, self.strand)
        jid = self._jid_by_key.get(key)
        if jid is None:
            raise ValueError(
                f"intron {self.chrom}:{exon_end + 1}-{next_start - 1}:{self.strand} of a "
                f"{self.gene_id} transcript is missing from the junctions table"
            )
        return jid

    def events(self, event_type: str) -> list[tuple]:
        plus = self.strand == "+"
        detect = {
            "SE": self._se,
            "RI": self._ri,
            "MX": self._mx,
            "A5SS": self._right_site if plus else self._left_site,
            "A3SS": self._left_site if plus else self._right_site,
            "AF": self._left_terminal if plus else self._right_terminal,
            "AL": self._right_terminal if plus else self._left_terminal,
        }[event_type]
        prefix = f"{self.gene_id};{_ID_TYPE.get(event_type, event_type)}:{self.chrom}:"
        suffix = f":{self.strand}"
        found: dict[str, tuple] = {}
        for coords, alt0, alt1, incl_j, excl_j, incl_t, excl_t in detect():
            eid = f"{prefix}{coords}{suffix}"
            if eid not in found:
                found[eid] = (eid, alt0, alt1, incl_j, excl_j, incl_t, excl_t)
        return [found[k] for k in sorted(found)]

    def _se(self):
        inc_tx = self._include_tx
        for u, ms, me, d in self.triples:
            if (u, d) in self.introns:
                incl_t = tuple(sorted(set(self._txs_by_triple[(u, ms, me, d)]))) if inc_tx else ()
                excl_t = tuple(sorted(set(self._txs_by_intron[(u, d)]))) if inc_tx else ()
                yield (
                    f"{u}-{ms}:{me}-{d}", ms, me,
                    (self.jid(u, ms), self.jid(me, d)), (self.jid(u, d),),
                    incl_t, excl_t,
                )

    def _right_site(self):
        starts_by_end: dict[int, list[int]] = defaultdict(list)
        for s, e in self.introns:
            starts_by_end[e].append(s)
        inc_tx = self._include_tx
        for (c1, c2), (c3, _) in self.adj_exons:
            for n1 in starts_by_end[c3]:
                if c1 < n1 < c2:
                    incl_t = (
                        tuple(sorted({
                            tid for tid, c1_tx in self._txs_by_intron_left[(c2, c3)]
                            if c1_tx < n1
                        }))
                        if inc_tx else ()
                    )
                    excl_t = tuple(sorted(set(self._txs_by_intron[(n1, c3)]))) if inc_tx else ()
                    yield (
                        f"{c2}-{c3}:{n1}-{c3}", n1 + 1, c2,
                        (self.jid(c2, c3),), (self.jid(n1, c3),),
                        incl_t, excl_t,
                    )

    def _left_site(self):
        ends_by_start: dict[int, list[int]] = defaultdict(list)
        for s, e in self.introns:
            ends_by_start[s].append(e)
        inc_tx = self._include_tx
        for (_, c1), (c2, c3) in self.adj_exons:
            for n2 in ends_by_start[c1]:
                if c2 < n2 < c3:
                    incl_t = (
                        tuple(sorted({
                            tid for tid, c3_tx in self._txs_by_intron_right[(c1, c2)]
                            if c3_tx > n2
                        }))
                        if inc_tx else ()
                    )
                    excl_t = tuple(sorted(set(self._txs_by_intron[(c1, n2)]))) if inc_tx else ()
                    yield (
                        f"{c1}-{c2}:{c1}-{n2}", c2, n2 - 1,
                        (self.jid(c1, c2),), (self.jid(c1, n2),),
                        incl_t, excl_t,
                    )

    def _ri(self):
        exon_set = {e for _, exs in self.tx_pairs for e in exs}
        inc_tx = self._include_tx
        for (a1, a2), (b1, b2) in self.adj_exons:
            if (a1, b2) in exon_set:
                incl_t = tuple(sorted(set(self._txs_by_exon[(a1, b2)]))) if inc_tx else ()
                excl_t = tuple(sorted(set(self._txs_by_adj[((a1, a2), (b1, b2))]))) if inc_tx else ()
                yield (
                    f"{a1}:{a2}-{b1}:{b2}", a2 + 1, b1 - 1,
                    (), (self.jid(a2, b1),),
                    incl_t, excl_t,
                )

    def _mx(self):
        by_flanks: dict[tuple[int, int], set[tuple[int, int]]] = defaultdict(set)
        for u, ms, me, d in self.triples:
            by_flanks[(u, d)].add((ms, me))
        inc_tx = self._include_tx
        for (u, d), mids in by_flanks.items():
            if len(mids) < 2:
                continue
            ordered = sorted(mids)
            starts = [s for s, _ in ordered]
            for idx, (s1, e1) in enumerate(ordered):
                j0 = bisect_right(starts, e1, idx + 1)
                for s2, e2 in ordered[j0:]:
                    incl_t = tuple(sorted(set(self._txs_by_triple[(u, s1, e1, d)]))) if inc_tx else ()
                    excl_t = tuple(sorted(set(self._txs_by_triple[(u, s2, e2, d)]))) if inc_tx else ()
                    yield (
                        f"{u}-{s1}:{e1}-{d}:{u}-{s2}:{e2}-{d}", s1, e2,
                        (self.jid(u, s1), self.jid(e1, d)),
                        (self.jid(u, s2), self.jid(e2, d)),
                        incl_t, excl_t,
                    )

    def _left_terminal(self):
        by_next: dict[int, set[tuple[int, int]]] = defaultdict(set)
        for _, exs in self.tx_pairs:
            if len(exs) >= 2:
                by_next[exs[1][0]].add(exs[0])
        inc_tx = self._include_tx
        for c3, firsts in by_next.items():
            if len(firsts) < 2:
                continue
            ordered = sorted(firsts)
            starts = [s for s, _ in ordered]
            for idx, (c1, c2) in enumerate(ordered):
                j0 = bisect_right(starts, c2, idx + 1)
                for n1, n2 in ordered[j0:]:
                    incl_t = tuple(sorted(set(self._txs_by_first[((c1, c2), c3)]))) if inc_tx else ()
                    excl_t = tuple(sorted(set(self._txs_by_first[((n1, n2), c3)]))) if inc_tx else ()
                    yield (
                        f"{c1}:{c2}-{c3}:{n1}:{n2}-{c3}", c1, n2,
                        (self.jid(c2, c3),), (self.jid(n2, c3),),
                        incl_t, excl_t,
                    )

    def _right_terminal(self):
        by_prev: dict[int, set[tuple[int, int]]] = defaultdict(set)
        for _, exs in self.tx_pairs:
            if len(exs) >= 2:
                by_prev[exs[-2][1]].add(exs[-1])
        inc_tx = self._include_tx
        for c1, lasts in by_prev.items():
            if len(lasts) < 2:
                continue
            ordered = sorted(lasts)
            starts = [s for s, _ in ordered]
            for idx, (c2, c3) in enumerate(ordered):
                j0 = bisect_right(starts, c3, idx + 1)
                for n2, n3 in ordered[j0:]:
                    incl_t = tuple(sorted(set(self._txs_by_last[(c1, (c2, c3))]))) if inc_tx else ()
                    excl_t = tuple(sorted(set(self._txs_by_last[(c1, (n2, n3))]))) if inc_tx else ()
                    yield (
                        f"{c1}-{c2}:{c3}:{c1}-{n2}:{n3}", c2, n3,
                        (self.jid(c1, c2),), (self.jid(c1, n2),),
                        incl_t, excl_t,
                    )
