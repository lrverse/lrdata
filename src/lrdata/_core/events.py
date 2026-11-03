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
exon-boundary coordinates; SUPPA2 writes A5SS / A3SS as ``A5`` / ``A3``), so
they join with SUPPA2's own output. ``inclusion_junctions`` belong to
SUPPA2's first alternative, the form ψ counts: the exon in (SE), the longer
exon (A5SS / A3SS), the retained intron (RI, which has no junction), and the
lower-coordinate exon (MX, AF, AL).
"""

from __future__ import annotations

from collections import defaultdict
from itertools import combinations
from typing import Iterable

import pandas as pd

EVENT_TYPES: tuple[str, ...] = ("SE", "A5SS", "A3SS", "RI", "MX", "AF", "AL")
_ID_TYPE = {"A5SS": "A5", "A3SS": "A3"}
_COLUMNS = ["event_type", "gene_id", "chrom", "alt_start", "alt_end", "strand",
            "inclusion_junctions", "exclusion_junctions"]


def detect_events(
    transcripts: pd.DataFrame,
    exons: pd.DataFrame,
    junctions: pd.DataFrame,
    *,
    types: Iterable[str] = EVENT_TYPES,
    min_transcripts_per_gene: int = 2,
) -> pd.DataFrame:
    """Detect splicing events from catalog tables, as SUPPA2 does.

    This is the **quantitative / genome-wide** view of alternative splicing:
    a flat table of local events, each defined by its inclusion vs exclusion
    junctions — the inputs for PSI and differential-splicing (ΔPSI) analysis.
    For the complementary *per-gene structural* view, see
    :func:`lrdata._core.splice_graph.build_splice_graph`.

    Parameters
    ----------
    transcripts
        Catalog transcripts table (indexed by ``tx_id``, must have
        ``gene_id``, ``strand``, ``chrom``).
    exons
        Long-form exons table.
    junctions
        Catalog junctions table; every intron between adjacent exons of a
        transcript must be in it.
    types
        Event types to detect. Default: all seven.
    min_transcripts_per_gene
        Skip genes with fewer than this many transcripts (SUPPA2: 2).

    Returns
    -------
    pandas.DataFrame
        Events indexed by SUPPA2 ``event_id``; ``alt_start`` / ``alt_end``
        bound the alternative region (the exon for SE, the extra exonic
        stretch for A5SS / A3SS, the intron for RI, both alternative exons
        for MX / AF / AL).

    Raises
    ------
    ValueError
        ``types`` contains an unknown event type, or an intron of a
        transcript is missing from ``junctions``.
    """
    requested = set(types)
    unknown = requested - set(EVENT_TYPES)
    if unknown:
        raise ValueError(
            f"Unknown event types: {sorted(unknown)!r}. "
            f"Valid: {EVENT_TYPES}."
        )

    jid_by_key = {
        (c, int(s), int(e), st): jid
        for jid, c, s, e, st in zip(
            junctions.index, junctions["chrom"], junctions["start"],
            junctions["end"], junctions["strand"],
        )
    }
    exons_by_tx = {
        tid: sorted(set(zip(grp["start"].astype(int), grp["end"].astype(int))))
        for tid, grp in exons.groupby("tx_id", sort=False)
    }

    rows: list[dict[str, object]] = []
    for (gene_id, chrom, strand), grp in transcripts.groupby(
        ["gene_id", "chrom", "strand"], sort=False
    ):
        if len(grp) < min_transcripts_per_gene:
            continue
        txs = [exons_by_tx[t] for t in grp.index if t in exons_by_tx]
        gene = _Gene(gene_id, chrom, strand, txs, jid_by_key)
        for event_type in EVENT_TYPES:
            if event_type in requested:
                rows.extend(gene.events(event_type))

    if not rows:
        return pd.DataFrame(columns=_COLUMNS).rename_axis("event_id")
    return pd.DataFrame(rows).set_index("event_id")[_COLUMNS]


class _Gene:
    """One (gene, chrom, strand) of SUPPA2: its transcripts' sorted exons."""

    def __init__(self, gene_id, chrom, strand, txs, jid_by_key):
        self.gene_id, self.chrom, self.strand = gene_id, chrom, strand
        self.txs = txs
        self._jid_by_key = jid_by_key
        self.introns = {(a[1], b[0]) for exs in txs for a, b in zip(exs, exs[1:])}
        self.triples = {(u[1], m[0], m[1], d[0])
                        for exs in txs for u, m, d in zip(exs, exs[1:], exs[2:])}

    def jid(self, exon_end: int, next_start: int) -> str:
        key = (self.chrom, exon_end + 1, next_start - 1, self.strand)
        if key not in self._jid_by_key:
            raise ValueError(
                f"intron {self.chrom}:{exon_end + 1}-{next_start - 1}:{self.strand} of a "
                f"{self.gene_id} transcript is missing from the junctions table"
            )
        return self._jid_by_key[key]

    def events(self, event_type: str) -> list[dict[str, object]]:
        plus = self.strand == "+"
        detect = {
            "SE": self._se, "RI": self._ri, "MX": self._mx,
            "A5SS": self._right_site if plus else self._left_site,
            "A3SS": self._left_site if plus else self._right_site,
            "AF": self._left_terminal if plus else self._right_terminal,
            "AL": self._right_terminal if plus else self._left_terminal,
        }[event_type]
        prefix = f"{self.gene_id};{_ID_TYPE.get(event_type, event_type)}:{self.chrom}:"
        found = {}
        for coords, alt, incl, excl in detect():
            found.setdefault(f"{prefix}{coords}:{self.strand}", {
                "event_type": event_type, "gene_id": self.gene_id, "chrom": self.chrom,
                "alt_start": alt[0], "alt_end": alt[1], "strand": self.strand,
                "inclusion_junctions": incl, "exclusion_junctions": excl,
            })
        return [{"event_id": k, **found[k]} for k in sorted(found)]

    def _se(self):
        for u, ms, me, d in self.triples:
            if (u, d) in self.introns:
                yield (f"{u}-{ms}:{me}-{d}", (ms, me),
                       [self.jid(u, ms), self.jid(me, d)], [self.jid(u, d)])

    def _right_site(self):
        """Alternative right ends of an exon: the shorter exon's end lies inside the longer one."""
        starts_by_end = defaultdict(set)
        for s, e in self.introns:
            starts_by_end[e].add(s)
        for exs in self.txs:
            for (c1, c2), (c3, _) in zip(exs, exs[1:]):
                for n1 in starts_by_end[c3]:
                    if c1 < n1 < c2:
                        yield f"{c2}-{c3}:{n1}-{c3}", (n1 + 1, c2), [self.jid(c2, c3)], [self.jid(n1, c3)]

    def _left_site(self):
        """Alternative left ends of an exon: the shorter exon's start lies inside the longer one."""
        ends_by_start = defaultdict(set)
        for s, e in self.introns:
            ends_by_start[s].add(e)
        for exs in self.txs:
            for (_, c1), (c2, c3) in zip(exs, exs[1:]):
                for n2 in ends_by_start[c1]:
                    if c2 < n2 < c3:
                        yield f"{c1}-{c2}:{c1}-{n2}", (c2, n2 - 1), [self.jid(c1, c2)], [self.jid(c1, n2)]

    def _ri(self):
        exon_set = {e for exs in self.txs for e in exs}
        for exs in self.txs:
            for (a1, a2), (b1, b2) in zip(exs, exs[1:]):
                if (a1, b2) in exon_set:
                    yield (f"{a1}:{a2}-{b1}:{b2}", (a2 + 1, b1 - 1), [], [self.jid(a2, b1)])

    def _mx(self):
        by_flanks = defaultdict(set)
        for u, ms, me, d in self.triples:
            by_flanks[(u, d)].add((ms, me))
        for (u, d), mids in by_flanks.items():
            for (s1, e1), (s2, e2) in combinations(sorted(mids), 2):
                if e1 < s2:
                    yield (f"{u}-{s1}:{e1}-{d}:{u}-{s2}:{e2}-{d}", (s1, e2),
                           [self.jid(u, s1), self.jid(e1, d)], [self.jid(u, s2), self.jid(e2, d)])

    def _left_terminal(self):
        """Alternative leftmost exons splicing to the same next-exon start."""
        by_next = defaultdict(set)
        for exs in self.txs:
            if len(exs) >= 2:
                by_next[exs[1][0]].add(exs[0])
        for c3, firsts in by_next.items():
            for (c1, c2), (n1, n2) in combinations(sorted(firsts), 2):
                if c2 < n1:
                    yield f"{c1}:{c2}-{c3}:{n1}:{n2}-{c3}", (c1, n2), [self.jid(c2, c3)], [self.jid(n2, c3)]

    def _right_terminal(self):
        """Alternative rightmost exons spliced from the same previous-exon end."""
        by_prev = defaultdict(set)
        for exs in self.txs:
            if len(exs) >= 2:
                by_prev[exs[-2][1]].add(exs[-1])
        for c1, lasts in by_prev.items():
            for (c2, c3), (n2, n3) in combinations(sorted(lasts), 2):
                if n2 > c3:
                    yield f"{c1}-{c2}:{c3}:{c1}-{n2}:{n3}", (c2, n3), [self.jid(c1, c2)], [self.jid(c1, n2)]
