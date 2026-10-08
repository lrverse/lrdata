"""Local splicing event detection (SUPPA2-style).

Detects seven event types from a :class:`TranscriptCatalog`:

==========  =========================================================
Type        Definition
==========  =========================================================
SE          Skipped exon — middle exon E flanked by exons U and D,
            included via two junctions and excluded via one.
A5SS        Alternative 5' splice site — alternative donor (intron
            5' end varies; acceptor shared).
A3SS        Alternative 3' splice site — alternative acceptor (intron
            3' end varies; donor shared).
RI          Retained intron — a junction whose coordinates lie inside
            another transcript's exon of the same gene.
MX          Mutually exclusive exons — pair of exons sharing flanking
            U and D, never co-occurring in a transcript.
AF          Alternative first exon — different first exons sharing a
            common second exon.
AL          Alternative last exon — different last exons sharing a
            common penultimate exon.
==========  =========================================================

Event IDs follow SUPPA2 convention::

    <gene_id>;<TYPE>:<chrom>:<key_coords>:<strand>

where ``<key_coords>`` use **exonic boundary positions adjacent to the
intron(s)**, not intronic coordinates. (Junction IDs in
:mod:`lrdata._core.gtf` use 1-based intronic coordinates; the two
conventions are intentional — event IDs match SUPPA2 / SUPPA2 GTF tools.)
"""

from __future__ import annotations

from collections import defaultdict
from typing import Iterable

import pandas as pd

EVENT_TYPES: tuple[str, ...] = ("SE", "A5SS", "A3SS", "RI", "MX", "AF", "AL")


def detect_events(
    transcripts: pd.DataFrame,
    exons: pd.DataFrame,
    junctions: pd.DataFrame,
    *,
    types: Iterable[str] = EVENT_TYPES,
    min_transcripts_per_gene: int = 2,
) -> pd.DataFrame:
    """Detect splicing events from catalog tables (SUPPA2-style).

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
        Catalog junctions table.
    types
        Event types to detect. Default: all seven.
    min_transcripts_per_gene
        Skip genes with fewer than this many transcripts.

    Returns
    -------
    pandas.DataFrame
        Events indexed by SUPPA2-format ``event_id``.

    Raises
    ------
    ValueError
        ``types`` contains an unknown event type.
    """
    requested = set(types)
    unknown = requested - set(EVENT_TYPES)
    if unknown:
        raise ValueError(
            f"Unknown event types: {sorted(unknown)!r}. "
            f"Valid: {EVENT_TYPES}."
        )

    exons_by_tx: dict[str, pd.DataFrame] = {
        tid: grp.sort_values("start", kind="stable").reset_index(drop=True)
        for tid, grp in exons.groupby("tx_id", sort=False)
    }
    txs_by_gene: dict[str, list[str]] = {
        g: list(grp.index)
        for g, grp in transcripts.groupby("gene_id", sort=False)
    }

    junc_set_by_gene: dict[str, set[tuple[str, int, int, str]]] = defaultdict(set)
    junc_id_by_key: dict[tuple[str, int, int, str], str] = {}
    if len(junctions) > 0:
        for jid, jrow in junctions.iterrows():
            key = (
                jrow["chrom"],
                int(jrow["start"]),
                int(jrow["end"]),
                jrow["strand"],
            )
            junc_id_by_key[key] = jid
            for g in jrow["gene_ids_all"]:
                junc_set_by_gene[g].add(key)

    rows: list[dict[str, object]] = []

    for gene_id, gene_tx_ids in txs_by_gene.items():
        if len(gene_tx_ids) < min_transcripts_per_gene:
            continue

        gene_strand = transcripts.loc[gene_tx_ids[0], "strand"]
        gene_junc_set = junc_set_by_gene.get(gene_id, set())

        tx_exons: dict[str, list[tuple[int, int]]] = {}
        chrom_of_gene: str | None = None
        for tid in gene_tx_ids:
            if tid not in exons_by_tx:
                continue
            ex_df = exons_by_tx[tid]
            chrom_of_gene = ex_df["chrom"].iloc[0]
            tx_exons[tid] = list(
                zip(ex_df["start"].astype(int), ex_df["end"].astype(int))
            )
        if not tx_exons or chrom_of_gene is None:
            continue

        if "SE" in requested:
            rows.extend(
                _detect_se(
                    gene_id, chrom_of_gene, gene_strand, tx_exons,
                    gene_junc_set, junc_id_by_key,
                )
            )
        if "A5SS" in requested or "A3SS" in requested:
            rows.extend(
                _detect_alt_ss(
                    gene_id, chrom_of_gene, gene_strand,
                    gene_junc_set, junc_id_by_key, requested,
                )
            )
        if "RI" in requested:
            rows.extend(
                _detect_ri(
                    gene_id, chrom_of_gene, gene_strand, tx_exons,
                    gene_junc_set, junc_id_by_key,
                )
            )
        if "MX" in requested:
            rows.extend(
                _detect_mx(
                    gene_id, chrom_of_gene, gene_strand, tx_exons,
                    junc_id_by_key,
                )
            )
        if "AF" in requested:
            rows.extend(
                _detect_af(
                    gene_id, chrom_of_gene, gene_strand, tx_exons,
                    junc_id_by_key,
                )
            )
        if "AL" in requested:
            rows.extend(
                _detect_al(
                    gene_id, chrom_of_gene, gene_strand, tx_exons,
                    junc_id_by_key,
                )
            )

    columns = [
        "event_type",
        "gene_id",
        "chrom",
        "alt_start",
        "alt_end",
        "strand",
        "inclusion_junctions",
        "exclusion_junctions",
    ]
    if not rows:
        return pd.DataFrame(columns=columns).rename_axis("event_id")

    df = pd.DataFrame(rows).drop_duplicates(subset=["event_id"], keep="first")
    df = df.set_index("event_id")[columns]
    return df


def _detect_se(
    gene_id: str,
    chrom: str,
    strand: str,
    tx_exons: dict[str, list[tuple[int, int]]],
    gene_junc_set: set[tuple[str, int, int, str]],
    junc_id_by_key: dict[tuple[str, int, int, str], str],
) -> list[dict[str, object]]:
    events: list[dict[str, object]] = []
    seen: set[str] = set()

    for tid, exs in tx_exons.items():
        if len(exs) < 3:
            continue
        for i in range(1, len(exs) - 1):
            u_start, u_end = exs[i - 1]
            e_start, e_end = exs[i]
            d_start, d_end = exs[i + 1]

            excl_intron = (chrom, u_end + 1, d_start - 1, strand)
            if excl_intron not in gene_junc_set:
                continue
            incl1 = (chrom, u_end + 1, e_start - 1, strand)
            incl2 = (chrom, e_end + 1, d_start - 1, strand)
            if incl1 not in gene_junc_set or incl2 not in gene_junc_set:
                continue

            event_id = (
                f"{gene_id};SE:{chrom}:"
                f"{u_end}-{e_start}:{e_end}-{d_start}:{strand}"
            )
            if event_id in seen:
                continue
            seen.add(event_id)
            events.append({
                "event_id": event_id,
                "event_type": "SE",
                "gene_id": gene_id,
                "chrom": chrom,
                "alt_start": e_start,
                "alt_end": e_end,
                "strand": strand,
                "inclusion_junctions": [
                    junc_id_by_key[incl1], junc_id_by_key[incl2],
                ],
                "exclusion_junctions": [junc_id_by_key[excl_intron]],
            })

    return events


def _detect_alt_ss(
    gene_id: str,
    chrom: str,
    strand: str,
    gene_junc_set: set[tuple[str, int, int, str]],
    junc_id_by_key: dict[tuple[str, int, int, str], str],
    requested: set[str],
) -> list[dict[str, object]]:
    events: list[dict[str, object]] = []

    by_end: dict[tuple[str, int, str], list[int]] = defaultdict(list)
    by_start: dict[tuple[str, int, str], list[int]] = defaultdict(list)
    for c, s, e, st in sorted(gene_junc_set):
        if c != chrom or st != strand:
            continue
        by_end[(c, e, st)].append(s)
        by_start[(c, s, st)].append(e)

    end_event = "A5SS" if strand == "+" else "A3SS"
    if end_event in requested:
        for (c, e, st), starts in by_end.items():
            uniq_starts = sorted(set(starts))
            if len(uniq_starts) < 2:
                continue
            for a, b in _pairs(uniq_starts):
                j_a = junc_id_by_key[(c, a, e, st)]
                j_b = junc_id_by_key[(c, b, e, st)]
                event_id = (
                    f"{gene_id};{end_event}:{c}:"
                    f"{a - 1}-{e + 1}:{b - 1}-{e + 1}:{st}"
                )
                events.append({
                    "event_id": event_id,
                    "event_type": end_event,
                    "gene_id": gene_id,
                    "chrom": c,
                    "alt_start": a,
                    "alt_end": b - 1,
                    "strand": st,
                    "inclusion_junctions": [j_a],
                    "exclusion_junctions": [j_b],
                })

    start_event = "A3SS" if strand == "+" else "A5SS"
    if start_event in requested:
        for (c, s, st), ends in by_start.items():
            uniq_ends = sorted(set(ends))
            if len(uniq_ends) < 2:
                continue
            for a, b in _pairs(uniq_ends):
                j_a = junc_id_by_key[(c, s, a, st)]
                j_b = junc_id_by_key[(c, s, b, st)]
                event_id = (
                    f"{gene_id};{start_event}:{c}:"
                    f"{s - 1}-{a + 1}:{s - 1}-{b + 1}:{st}"
                )
                events.append({
                    "event_id": event_id,
                    "event_type": start_event,
                    "gene_id": gene_id,
                    "chrom": c,
                    "alt_start": a + 1,
                    "alt_end": b,
                    "strand": st,
                    "inclusion_junctions": [j_a],
                    "exclusion_junctions": [j_b],
                })

    return events


def _pairs(xs: list[int]) -> list[tuple[int, int]]:
    out: list[tuple[int, int]] = []
    for i in range(len(xs)):
        for j in range(i + 1, len(xs)):
            out.append((xs[i], xs[j]))
    return out


def _detect_ri(
    gene_id: str,
    chrom: str,
    strand: str,
    tx_exons: dict[str, list[tuple[int, int]]],
    gene_junc_set: set[tuple[str, int, int, str]],
    junc_id_by_key: dict[tuple[str, int, int, str], str],
) -> list[dict[str, object]]:
    events: list[dict[str, object]] = []
    seen: set[str] = set()

    unique_exons: set[tuple[int, int]] = set()
    for exs in tx_exons.values():
        unique_exons.update(exs)

    for c, j_start, j_end, st in sorted(gene_junc_set):
        if c != chrom or st != strand:
            continue
        for e_start, e_end in unique_exons:
            if e_start <= j_start - 1 and e_end >= j_end + 1:
                event_id = (
                    f"{gene_id};RI:{chrom}:"
                    f"{e_start}:{j_start - 1}-{j_end + 1}:{e_end}:{strand}"
                )
                if event_id in seen:
                    continue
                seen.add(event_id)
                events.append({
                    "event_id": event_id,
                    "event_type": "RI",
                    "gene_id": gene_id,
                    "chrom": chrom,
                    "alt_start": j_start,
                    "alt_end": j_end,
                    "strand": strand,
                    "inclusion_junctions": [],
                    "exclusion_junctions": [
                        junc_id_by_key[(chrom, j_start, j_end, strand)]
                    ],
                })
                break

    return events


def _detect_mx(
    gene_id: str,
    chrom: str,
    strand: str,
    tx_exons: dict[str, list[tuple[int, int]]],
    junc_id_by_key: dict[tuple[str, int, int, str], str],
) -> list[dict[str, object]]:
    events: list[dict[str, object]] = []
    seen: set[str] = set()

    middles_by_flank: dict[
        tuple[tuple[int, int], tuple[int, int]], set[tuple[int, int]]
    ] = defaultdict(set)
    txs_with_exon: dict[tuple[int, int], set[str]] = defaultdict(set)
    for tid, exs in tx_exons.items():
        for e in exs:
            txs_with_exon[e].add(tid)
        for i in range(1, len(exs) - 1):
            U = exs[i - 1]
            M = exs[i]
            D = exs[i + 1]
            middles_by_flank[(U, D)].add(M)

    for (U, D), ms in middles_by_flank.items():
        if len(ms) < 2:
            continue
        m_list = sorted(ms)
        for m1, m2 in _pairs(m_list):
            if m1[1] >= m2[0]:
                continue
            both = txs_with_exon[m1] & txs_with_exon[m2]
            if both:
                continue
            u_end = U[1]
            d_start = D[0]
            event_id = (
                f"{gene_id};MX:{chrom}:"
                f"{u_end}-{m1[0]}:{m1[1]}-{d_start}:"
                f"{u_end}-{m2[0]}:{m2[1]}-{d_start}:{strand}"
            )
            if event_id in seen:
                continue
            seen.add(event_id)
            j_m1_in = junc_id_by_key.get((chrom, u_end + 1, m1[0] - 1, strand))
            j_m1_out = junc_id_by_key.get((chrom, m1[1] + 1, d_start - 1, strand))
            j_m2_in = junc_id_by_key.get((chrom, u_end + 1, m2[0] - 1, strand))
            j_m2_out = junc_id_by_key.get((chrom, m2[1] + 1, d_start - 1, strand))
            if not all([j_m1_in, j_m1_out, j_m2_in, j_m2_out]):
                continue
            events.append({
                "event_id": event_id,
                "event_type": "MX",
                "gene_id": gene_id,
                "chrom": chrom,
                "alt_start": m1[0],
                "alt_end": m2[1],
                "strand": strand,
                "inclusion_junctions": [j_m1_in, j_m1_out],
                "exclusion_junctions": [j_m2_in, j_m2_out],
            })

    return events


def _detect_af(
    gene_id: str,
    chrom: str,
    strand: str,
    tx_exons: dict[str, list[tuple[int, int]]],
    junc_id_by_key: dict[tuple[str, int, int, str], str],
) -> list[dict[str, object]]:
    events: list[dict[str, object]] = []
    seen: set[str] = set()

    by_second: dict[tuple[int, int], set[tuple[int, int]]] = defaultdict(set)
    for tid, exs in tx_exons.items():
        if len(exs) < 2:
            continue
        if strand == "-":
            first, second = exs[-1], exs[-2]
        else:
            first, second = exs[0], exs[1]
        by_second[second].add(first)

    for second, firsts in by_second.items():
        if len(firsts) < 2:
            continue
        firsts_sorted = sorted(firsts)
        for f1, f2 in _pairs(firsts_sorted):
            if strand == "-":
                j1_intron = (chrom, second[1] + 1, f1[0] - 1, strand)
                j2_intron = (chrom, second[1] + 1, f2[0] - 1, strand)
            else:
                j1_intron = (chrom, f1[1] + 1, second[0] - 1, strand)
                j2_intron = (chrom, f2[1] + 1, second[0] - 1, strand)
            j1 = junc_id_by_key.get(j1_intron)
            j2 = junc_id_by_key.get(j2_intron)
            if j1 is None or j2 is None:
                continue
            event_id = (
                f"{gene_id};AF:{chrom}:"
                f"{f1[0]}:{f1[1]}-{second[0] if strand != '-' else second[1]}:"
                f"{f2[0]}:{f2[1]}-{second[0] if strand != '-' else second[1]}:"
                f"{strand}"
            )
            if event_id in seen:
                continue
            seen.add(event_id)
            events.append({
                "event_id": event_id,
                "event_type": "AF",
                "gene_id": gene_id,
                "chrom": chrom,
                "alt_start": min(f1[0], f2[0]),
                "alt_end": max(f1[1], f2[1]),
                "strand": strand,
                "inclusion_junctions": [j1],
                "exclusion_junctions": [j2],
            })

    return events


def _detect_al(
    gene_id: str,
    chrom: str,
    strand: str,
    tx_exons: dict[str, list[tuple[int, int]]],
    junc_id_by_key: dict[tuple[str, int, int, str], str],
) -> list[dict[str, object]]:
    events: list[dict[str, object]] = []
    seen: set[str] = set()

    by_penultimate: dict[tuple[int, int], set[tuple[int, int]]] = defaultdict(set)
    for tid, exs in tx_exons.items():
        if len(exs) < 2:
            continue
        if strand == "-":
            last, penult = exs[0], exs[1]
        else:
            last, penult = exs[-1], exs[-2]
        by_penultimate[penult].add(last)

    for penult, lasts in by_penultimate.items():
        if len(lasts) < 2:
            continue
        lasts_sorted = sorted(lasts)
        for l1, l2 in _pairs(lasts_sorted):
            if strand == "-":
                j1_intron = (chrom, l1[1] + 1, penult[0] - 1, strand)
                j2_intron = (chrom, l2[1] + 1, penult[0] - 1, strand)
            else:
                j1_intron = (chrom, penult[1] + 1, l1[0] - 1, strand)
                j2_intron = (chrom, penult[1] + 1, l2[0] - 1, strand)
            j1 = junc_id_by_key.get(j1_intron)
            j2 = junc_id_by_key.get(j2_intron)
            if j1 is None or j2 is None:
                continue
            event_id = (
                f"{gene_id};AL:{chrom}:"
                f"{penult[1] if strand != '-' else penult[0]}-{l1[0]}:{l1[1]}:"
                f"{penult[1] if strand != '-' else penult[0]}-{l2[0]}:{l2[1]}:"
                f"{strand}"
            )
            if event_id in seen:
                continue
            seen.add(event_id)
            events.append({
                "event_id": event_id,
                "event_type": "AL",
                "gene_id": gene_id,
                "chrom": chrom,
                "alt_start": min(l1[0], l2[0]),
                "alt_end": max(l1[1], l2[1]),
                "strand": strand,
                "inclusion_junctions": [j1],
                "exclusion_junctions": [j2],
            })

    return events
