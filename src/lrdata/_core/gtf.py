"""GTF / GFF3 parsing for :class:`TranscriptCatalog` construction.

The two formats are told apart row by row from the attribute syntax
(``key "value"`` or ``key=value``) and read into one normalized relational
structure:

- **A transcript is an id that exon rows name** — through ``transcript_id``
  in GTF, through ``Parent`` in GFF3, where one exon row may list several
  parents and counts for each of them.
- **A gene** is a ``gene`` row in GTF and a top-level ``*gene`` record
  (``gene``, ``ncRNA_gene``, ``pseudogene``, …) in GFF3.
- ``exon_number`` is the exon's rank along transcription, derived from the
  coordinates; ``transcripts["length"]`` is spliced exonic length.
- Curated GFF3 namespace prefixes (``gene:``, ``transcript:``, ``mRNA:``, …)
  are stripped so ids match their GTF spelling, and reading stops where the
  annotation ends (``##FASTA`` or a line starting with ``>``).
"""

from __future__ import annotations

import gzip
import re
import sys
import warnings
from collections import Counter
from pathlib import Path
from typing import NamedTuple, TextIO
from urllib.parse import unquote

import numpy as np
import pandas as pd
import scipy.sparse as sp

from ._tables import (
    _GENE_SCHEMA,
    _JUNCTION_SCHEMA,
    _empty_df,
)

_ATTR_RE: re.Pattern[str] = re.compile(r'(\w+)\s+"([^"]*)"')

#: Curated GFF3 namespace prefixes safe to strip without mangling coordinate/FlyBase IDs.
_GFF3_NS_PREFIXES: frozenset[str] = frozenset({
    "gene", "transcript", "mrna", "cds", "exon", "protein",
    "pseudogene", "ncrna", "lnc_rna",
})

#: Feature type -> (table, UTR side) of the rows that hang off a transcript.
_CHILD_KIND: dict[str, tuple[str, str | None]] = {
    "exon": ("exons", None),
    "CDS": ("cds", None),
    **dict.fromkeys(("five_prime_utr", "5UTR", "five_prime_UTR"), ("utr", "5p")),
    **dict.fromkeys(("three_prime_utr", "3UTR", "three_prime_UTR"), ("utr", "3p")),
}


class _TxRecord(NamedTuple):
    gene_id: str
    chrom: str
    start: int
    end: int
    strand: str
    biotype: str
    name: str
    support_level: str
    gene_biotype: str
    gene_name: str


class _GFF3Record(NamedTuple):
    feature: str
    parents: tuple[str, ...]
    chrom: str
    start: int
    end: int
    strand: str
    biotype: str
    name: str
    support_level: str


def _open_text(path: Path) -> TextIO:
    if path.suffix == ".gz":
        return gzip.open(path, "rt")
    return open(path, "rt")


def _is_gff3_attrs(attr_str: str) -> bool:
    """Detect GFF3 ``key=value`` syntax vs GTF ``key "value"`` from the first field."""
    first = attr_str.split(";", 1)[0].strip()
    eq = first.find("=")
    if eq <= 0:
        return False
    key = first[:eq]
    return " " not in key and "\t" not in key and '"' not in key


def _unquote(val: str) -> str:
    return unquote(val) if "%" in val else val


def _strip_ns(value: str) -> str:
    """Drop a known GFF3 namespace prefix (e.g. ``gene:`` / ``transcript:``)."""
    colon = value.find(":")
    if colon > 0 and value[:colon].lower() in _GFF3_NS_PREFIXES:
        return value[colon + 1:]
    return value


def _parse_gtf_attrs(attr_str: str) -> dict[str, str]:
    return dict(_ATTR_RE.findall(attr_str))


def _parse_gff3_attrs(attr_str: str) -> dict[str, str]:
    out: dict[str, str] = {}
    for field in attr_str.split(";"):
        eq = field.find("=")
        if eq > 0:
            out[field[:eq].strip()] = _unquote(field[eq + 1:].strip())
    return out


def _extract_gtf_quoted(attr_str: str, needle: str) -> str:
    """Fast-path single quoted attribute lookup in a GTF column 9 string."""
    pos = 0
    nlen = len(needle)
    while True:
        idx = attr_str.find(needle, pos)
        if idx < 0:
            return ""
        if idx == 0 or attr_str[idx - 1] in (" ", "\t", ";"):
            start = idx + nlen
            end = attr_str.find('"', start)
            return attr_str[start:end] if end > start else ""
        pos = idx + 1


def _extract_gff3_parents(attr_str: str) -> list[str]:
    """Fast-path extraction of ``Parent=...`` ids on GFF3 child rows."""
    for field in attr_str.split(";"):
        s = field.strip()
        if s.startswith("Parent="):
            raw = s[7:].strip()
            if not raw:
                return []
            return [
                _strip_ns(_unquote(p.strip()))
                for p in raw.split(",")
                if p.strip()
            ]
    return []


def _gff3_parents_from_attrs(attrs: dict[str, str]) -> tuple[str, ...]:
    raw = attrs.get("Parent", "")
    if not raw:
        return ()
    return tuple(
        _strip_ns(p.strip())
        for p in raw.split(",")
        if p.strip()
    )


def _gene_of(
    tid: str,
    records: dict[str, _GFF3Record],
    gene_rows: dict[str, dict[str, object]],
) -> str:
    """Follow GFF3 ``Parent`` links up from *tid* to its gene."""
    seen = {tid}
    gid = tid
    while gid not in gene_rows and gid in records:
        parents = records[gid].parents
        if not parents:
            break
        if len(parents) > 1 or parents[0] in seen:
            raise ValueError(
                f"transcript {tid!r}: record {gid!r} has parents {list(parents)!r}; "
                f"a transcript belongs to one gene"
            )
        gid = parents[0]
        seen.add(gid)
    return gid


def _cover_transcripts(
    genes: pd.DataFrame,
    transcripts: pd.DataFrame,
    spans: pd.DataFrame,
) -> None:
    """Widen every gene in place to ``spans`` and reject chrom/strand conflicts."""
    tx_gids = transcripts["gene_id"].to_numpy()
    own_chrom = genes["chrom"].reindex(tx_gids).to_numpy()
    own_strand = genes["strand"].reindex(tx_gids).to_numpy()
    off = (own_chrom != transcripts["chrom"].to_numpy()) | (
        own_strand != transcripts["strand"].to_numpy()
    )
    if off.any():
        raise ValueError(
            f"{int(off.sum())} transcript(s) lie on another chromosome or strand than "
            f"their gene, e.g. {list(transcripts.index[off][:3])!r}; a gene_id names one locus"
        )
    span = spans.reindex(genes.index)
    genes["start"] = np.fmin(genes["start"].to_numpy(), span["start"].to_numpy()).astype(np.int64)
    genes["end"] = np.fmax(genes["end"].to_numpy(), span["end"].to_numpy()).astype(np.int64)


def parse_gtf(path: str | Path) -> dict[str, object]:
    """Parse a GTF/GFF3 into the table set required by :class:`TranscriptCatalog`.

    Parameters
    ----------
    path
        Path to a GTF/GFF3, optionally gzipped (``.gz``).

    Returns
    -------
    dict
        Keys: ``genes``, ``transcripts``, ``exons``, ``cds``, ``utr``,
        ``junctions``, ``tx2junctions``.
    """
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"GTF not found: {path}")

    intern = sys.intern
    gene_rows: dict[str, dict[str, object]] = {}
    gtf_tx_records: dict[str, _TxRecord] = {}
    gff3_records: dict[str, _GFF3Record] = {}
    gff3_gene_records: dict[str, _GFF3Record] = {}
    first_exon_gtf: dict[str, tuple[str, str, str]] = {}

    # Columnar lists for child features (avoids millions of 7-tuples).
    ex_tx: list[str] = []
    ex_chrom: list[str] = []
    ex_start: list[int] = []
    ex_end: list[int] = []
    ex_strand: list[str] = []

    cds_tx: list[str] = []
    cds_chrom: list[str] = []
    cds_start: list[int] = []
    cds_end: list[int] = []
    cds_strand: list[str] = []
    cds_frame: list[str] = []

    utr_tx: list[str] = []
    utr_side: list[str] = []
    utr_chrom: list[str] = []
    utr_start: list[int] = []
    utr_end: list[int] = []

    n_dropped = 0
    _tx_needle = 'transcript_id "'

    with _open_text(path) as fh:
        for line_no, raw in enumerate(fh, start=1):
            if raw.startswith(("##FASTA", ">")):
                break
            if raw[0] == "#" or not raw.strip():
                continue
            fields = raw.rstrip("\r\n").split("\t")
            if len(fields) != 9:
                raise ValueError(
                    f"GTF parse error at {path}:{line_no}: expected 9 "
                    f"tab-separated fields, got {len(fields)}.\n"
                    f"  Line: {raw[:120]!r}"
                )
            feature = fields[2]
            kind = _CHILD_KIND.get(feature)
            is_gene_feat = (kind is None) and feature.lower().endswith("gene")
            attr_str = fields[8].strip()

            try:
                start = int(fields[3])
                end = int(fields[4])
            except ValueError as e:
                raise ValueError(
                    f"GTF parse error at {path}:{line_no}: "
                    f"non-integer coordinate.\n  Line: {raw[:120]!r}"
                ) from e
            if start < 1 or start > end:
                raise ValueError(
                    f"GTF parse error at {path}:{line_no}: "
                    f"invalid coordinate span {start}..{end}.\n  Line: {raw[:120]!r}"
                )

            gff3 = _is_gff3_attrs(attr_str)
            if kind is None and not is_gene_feat and not gff3 and feature != "transcript":
                continue

            chrom = intern(fields[0])
            strand = intern(fields[6])

            if kind is not None:
                tbl, side = kind
                if gff3:
                    owners = _extract_gff3_parents(attr_str)
                    if len(owners) > 1 and len(set(owners)) < len(owners):
                        raise ValueError(
                            f"{feature} row names one parent twice: {raw[:120]!r}"
                        )
                    if not owners:
                        n_dropped += 1
                        continue
                    owners = [intern(o) for o in owners]
                else:
                    tid = _extract_gtf_quoted(attr_str, _tx_needle)
                    if not tid:
                        raise ValueError(
                            f"{feature} row without a 'transcript_id': {raw[:120]!r}"
                        )
                    tid = intern(tid)
                    owners = [tid]
                    if tbl == "exons" and tid not in gtf_tx_records and tid not in first_exon_gtf:
                        first_exon_gtf[tid] = (chrom, strand, attr_str)

                if tbl == "exons":
                    for tid in owners:
                        ex_tx.append(tid)
                        ex_chrom.append(chrom)
                        ex_start.append(start)
                        ex_end.append(end)
                        ex_strand.append(strand)
                elif tbl == "cds":
                    frame = intern(fields[7])
                    for tid in owners:
                        cds_tx.append(tid)
                        cds_chrom.append(chrom)
                        cds_start.append(start)
                        cds_end.append(end)
                        cds_strand.append(strand)
                        cds_frame.append(frame)
                else:
                    assert side is not None
                    side_i = intern(side)
                    for tid in owners:
                        utr_tx.append(tid)
                        utr_side.append(side_i)
                        utr_chrom.append(chrom)
                        utr_start.append(start)
                        utr_end.append(end)

            elif is_gene_feat:
                attrs = _parse_gff3_attrs(attr_str) if gff3 else _parse_gtf_attrs(attr_str)
                if gff3 and "Parent" in attrs:
                    if "ID" in attrs:
                        rid = intern(_strip_ns(attrs["ID"]))
                        gff3_records.setdefault(
                            rid,
                            _GFF3Record(
                                intern(feature),
                                tuple(intern(p) for p in _gff3_parents_from_attrs(attrs)),
                                chrom, start, end, strand,
                                intern(attrs.get("biotype") or ""),
                                attrs.get("Name") or "",
                                intern(attrs.get("transcript_support_level", "")),
                            ),
                        )
                    continue
                gid = _strip_ns(attrs.get("ID", "")) if gff3 else attrs.get("gene_id", "")
                if not gid:
                    raise ValueError(
                        f"gene row without a 'gene_id' or 'ID': {raw[:120]!r}"
                    )
                gid = intern(gid)
                if gid in gene_rows:
                    prev = gene_rows[gid]
                    if prev["chrom"] != chrom or prev["strand"] != strand:
                        raise ValueError(
                            f"gene {gid!r} appears on conflicting loci "
                            f"({prev['chrom']}:{prev['strand']} vs {chrom}:{strand})"
                        )
                    prev["start"] = min(int(prev["start"]), start)
                    prev["end"] = max(int(prev["end"]), end)
                else:
                    biotype = intern(
                        attrs.get("gene_biotype")
                        or attrs.get("gene_type")
                        or attrs.get("biotype")
                        or ""
                    )
                    gname = attrs.get("gene_name") or attrs.get("Name") or ""
                    gene_rows[gid] = {
                        "chrom": chrom,
                        "start": start,
                        "end": end,
                        "strand": strand,
                        "biotype": biotype,
                        "name": gname,
                    }
                    if gff3:
                        gff3_gene_records[gid] = _GFF3Record(
                            intern(feature), (), chrom, start, end, strand,
                            biotype, gname, intern(""),
                        )

            elif gff3:
                attrs = _parse_gff3_attrs(attr_str)
                if "ID" in attrs:
                    rid = intern(_strip_ns(attrs["ID"]))
                    rec = _GFF3Record(
                        intern(feature),
                        tuple(intern(p) for p in _gff3_parents_from_attrs(attrs)),
                        chrom, start, end, strand,
                        intern(
                            attrs.get("transcript_biotype")
                            or attrs.get("transcript_type")
                            or attrs.get("biotype")
                            or ""
                        ),
                        attrs.get("transcript_name") or attrs.get("Name") or "",
                        intern(attrs.get("transcript_support_level", "")),
                    )
                    if rid in gff3_records:
                        prev_rec = gff3_records[rid]
                        if (prev_rec.chrom != chrom or prev_rec.strand != strand
                                or prev_rec.parents != rec.parents):
                            raise ValueError(
                                f"GFF3 record {rid!r} appears on conflicting loci "
                                f"({prev_rec.chrom}:{prev_rec.strand} vs {chrom}:{strand})"
                            )
                    else:
                        gff3_records[rid] = rec

            elif feature == "transcript":
                attrs = _parse_gtf_attrs(attr_str)
                tid = attrs.get("transcript_id", "")
                gid = attrs.get("gene_id", "")
                if not tid or not gid:
                    raise ValueError(
                        f"transcript row without a 'transcript_id' or 'gene_id': {raw[:120]!r}"
                    )
                tid = intern(tid)
                gid = intern(gid)
                rec = _TxRecord(
                    gid, chrom, start, end, strand,
                    intern(
                        attrs.get("transcript_biotype")
                        or attrs.get("transcript_type")
                        or attrs.get("biotype")
                        or ""
                    ),
                    attrs.get("transcript_name") or attrs.get("Name") or "",
                    intern(attrs.get("transcript_support_level", "")),
                    intern(attrs.get("gene_biotype") or attrs.get("gene_type") or ""),
                    attrs.get("gene_name") or "",
                )
                if tid in gtf_tx_records:
                    prev_tx = gtf_tx_records[tid]
                    if (prev_tx.gene_id != gid or prev_tx.chrom != chrom
                            or prev_tx.strand != strand
                            or prev_tx.start != start or prev_tx.end != end):
                        raise ValueError(
                            f"transcript {tid!r} appears on conflicting loci "
                            f"({prev_tx.gene_id} {prev_tx.chrom}:{prev_tx.start}-{prev_tx.end}:{prev_tx.strand} "
                            f"vs {gid} {chrom}:{start}-{end}:{strand})"
                        )
                else:
                    gtf_tx_records[tid] = rec
                    first_exon_gtf.pop(tid, None)

    if not ex_tx:
        if n_dropped:
            warnings.warn(
                f"parse_gtf: dropped {n_dropped} exon/CDS/UTR row(s) that belong to no "
                f"transcript, i.e. to no id that exon rows name ({path}).",
                stacklevel=2,
            )
        raise ValueError(f"GTF {path} contains no exon rows that belong to a transcript.")

    # Resolve unique exon-bearing transcript IDs in first-appearance order.
    ex_tx_arr = np.asarray(ex_tx, dtype=object)
    ex_start_arr = np.asarray(ex_start, dtype=np.int64)
    ex_end_arr = np.asarray(ex_end, dtype=np.int64)

    tx_order: list[str] = []
    tx_to_code: dict[str, int] = {}
    ex_valid_mask = np.ones(len(ex_tx), dtype=bool)

    # First pass: determine which exon tx_ids resolve to valid transcripts.
    # GTF transcripts resolve via gtf_tx_records or first_exon_gtf;
    # GFF3 transcripts resolve via gff3_records or gff3_gene_records.
    seen_exon_ids: dict[str, bool] = {}
    for i, tid in enumerate(ex_tx):
        ok = seen_exon_ids.get(tid)
        if ok is None:
            ok = (
                tid in gtf_tx_records
                or tid in gff3_records
                or tid in gff3_gene_records
                or tid in first_exon_gtf
            )
            seen_exon_ids[tid] = ok
            if ok:
                tx_to_code[tid] = len(tx_order)
                tx_order.append(tid)
        if not ok:
            ex_valid_mask[i] = False

    n_ex_dropped = int((~ex_valid_mask).sum())
    n_dropped += n_ex_dropped

    if not tx_order:
        if n_dropped:
            warnings.warn(
                f"parse_gtf: dropped {n_dropped} exon/CDS/UTR row(s) that belong to no "
                f"transcript, i.e. to no id that exon rows name ({path}).",
                stacklevel=2,
            )
        raise ValueError(f"GTF {path} contains no exon rows that belong to a transcript.")

    if n_ex_dropped:
        ex_tx_arr = ex_tx_arr[ex_valid_mask]
        ex_chrom_arr = np.asarray(ex_chrom, dtype=object)[ex_valid_mask]
        ex_start_arr = ex_start_arr[ex_valid_mask]
        ex_end_arr = ex_end_arr[ex_valid_mask]
        ex_strand_arr = np.asarray(ex_strand, dtype=object)[ex_valid_mask]
    else:
        ex_chrom_arr = np.asarray(ex_chrom, dtype=object)
        ex_strand_arr = np.asarray(ex_strand, dtype=object)

    # Single lexsort of exons by (tx_code, start) — powers extent, length,
    # exon_number, locus validation, and junction derivation in one pass.
    ex_codes = np.fromiter(
        (tx_to_code[t] for t in ex_tx_arr), dtype=np.int32, count=len(ex_tx_arr),
    )
    ex_order = np.lexsort((ex_start_arr, ex_codes))
    ex_codes = ex_codes[ex_order]
    ex_chrom_arr = ex_chrom_arr[ex_order]
    ex_start_arr = ex_start_arr[ex_order]
    ex_end_arr = ex_end_arr[ex_order]
    ex_strand_arr = ex_strand_arr[ex_order]

    n_ex = len(ex_codes)
    n_tx = len(tx_order)
    same_tx = ex_codes[1:] == ex_codes[:-1]
    run_starts = np.empty(n_tx, dtype=np.int64)
    run_starts[0] = 0
    if n_tx > 1:
        run_starts[1:] = np.flatnonzero(~same_tx) + 1
    run_ends = np.empty(n_tx, dtype=np.int64)
    run_ends[:-1] = run_starts[1:]
    run_ends[-1] = n_ex
    run_lens = run_ends - run_starts

    # Exon min/max per transcript (for GTF 2.2 transcripts without a transcript row
    # and for widening transcript bounds if needed).
    ex_min = ex_start_arr[run_starts]
    ex_max = np.maximum.reduceat(ex_end_arr, run_starts)
    tx_lengths = np.bincount(
        ex_codes, weights=(ex_end_arr - ex_start_arr + 1), minlength=n_tx,
    ).astype(np.int64)

    # Build transcripts columns & gene fallback labels.
    tx_gene_id: list[str] = []
    tx_chrom: list[str] = []
    tx_start = np.empty(n_tx, dtype=np.int64)
    tx_end = np.empty(n_tx, dtype=np.int64)
    tx_strand: list[str] = []
    tx_biotype: list[str] = []
    tx_name: list[str] = []
    tx_support: list[str] = []
    gene_labels_from_tx: dict[str, tuple[str, str]] = {}

    for ti, tid in enumerate(tx_order):
        if tid in gtf_tx_records:
            rec = gtf_tx_records[tid]
            gid = rec.gene_id
            tx_gene_id.append(gid)
            tx_chrom.append(rec.chrom)
            tx_start[ti] = rec.start
            tx_end[ti] = rec.end
            tx_strand.append(rec.strand)
            tx_biotype.append(rec.biotype)
            tx_name.append(rec.name)
            tx_support.append(rec.support_level)
            gene_labels_from_tx.setdefault(gid, (rec.gene_biotype, rec.gene_name))
        elif tid in gff3_records or tid in gff3_gene_records:
            rec_g = gff3_records.get(tid) or gff3_gene_records[tid]
            gid = _gene_of(tid, gff3_records, gene_rows)
            tx_gene_id.append(gid)
            tx_chrom.append(rec_g.chrom)
            tx_start[ti] = rec_g.start
            tx_end[ti] = rec_g.end
            tx_strand.append(rec_g.strand)
            tx_biotype.append(rec_g.biotype)
            tx_name.append(rec_g.name)
            tx_support.append(rec_g.support_level)
            if gid == tid:
                gene_labels_from_tx.setdefault(gid, (rec_g.biotype, rec_g.name))
            else:
                gene_labels_from_tx.setdefault(gid, ("", ""))
        else:
            # GTF 2.2 exon-only transcript: parse saved attr string once.
            f_chrom, f_strand, f_attr_str = first_exon_gtf[tid]
            attrs = _parse_gtf_attrs(f_attr_str)
            gid = attrs.get("gene_id", "")
            if not gid:
                raise ValueError(
                    f"transcript {tid!r} has no 'gene_id': {f_attr_str[:120]!r}"
                )
            gid = intern(gid)
            tx_gene_id.append(gid)
            tx_chrom.append(f_chrom)
            tx_start[ti] = int(ex_min[ti])
            tx_end[ti] = int(ex_max[ti])
            tx_strand.append(f_strand)
            tx_biotype.append(
                intern(
                    attrs.get("transcript_biotype")
                    or attrs.get("transcript_type")
                    or attrs.get("biotype")
                    or ""
                )
            )
            tx_name.append(attrs.get("transcript_name") or attrs.get("Name") or "")
            tx_support.append(intern(attrs.get("transcript_support_level", "")))
            gene_labels_from_tx.setdefault(
                gid,
                (
                    intern(attrs.get("gene_biotype") or attrs.get("gene_type") or ""),
                    attrs.get("gene_name") or "",
                ),
            )

    tx_chrom_arr = np.asarray(tx_chrom, dtype=object)
    tx_strand_arr = np.asarray(tx_strand, dtype=object)

    # Validate exon (chrom, strand) matches transcript (prevents chimeric junctions).
    bad_ex = (ex_chrom_arr != tx_chrom_arr[ex_codes]) | (
        ex_strand_arr != tx_strand_arr[ex_codes]
    )
    if bad_ex.any():
        bad_idx = int(np.flatnonzero(bad_ex)[0])
        bad_tid = tx_order[int(ex_codes[bad_idx])]
        raise ValueError(
            f"exon(s) of transcript {bad_tid!r} lie on another chromosome or strand "
            f"({ex_chrom_arr[bad_idx]}:{ex_strand_arr[bad_idx]} vs "
            f"{tx_chrom_arr[ex_codes[bad_idx]]}:{tx_strand_arr[ex_codes[bad_idx]]})"
        )

    # Filter CDS & UTR rows to resolved transcripts + count dropped rows.
    cds_df: pd.DataFrame | None = None
    if cds_tx:
        cds_keep = np.fromiter(
            (t in tx_to_code for t in cds_tx), dtype=bool, count=len(cds_tx),
        )
        n_cds_drop = int((~cds_keep).sum())
        n_dropped += n_cds_drop
        if cds_keep.any():
            c_tx_arr = np.asarray(cds_tx, dtype=object)[cds_keep]
            c_chrom_arr = np.asarray(cds_chrom, dtype=object)[cds_keep]
            c_start_arr = np.asarray(cds_start, dtype=np.int64)[cds_keep]
            c_end_arr = np.asarray(cds_end, dtype=np.int64)[cds_keep]
            c_strand_arr = np.asarray(cds_strand, dtype=object)[cds_keep]
            c_frame_arr = np.asarray(cds_frame, dtype=object)[cds_keep]
            c_codes = np.fromiter(
                (tx_to_code[t] for t in c_tx_arr), dtype=np.int32, count=len(c_tx_arr),
            )
            bad_cds = (c_chrom_arr != tx_chrom_arr[c_codes]) | (
                c_strand_arr != tx_strand_arr[c_codes]
            )
            if bad_cds.any():
                bi = int(np.flatnonzero(bad_cds)[0])
                raise ValueError(
                    f"CDS row(s) of transcript {tx_order[int(c_codes[bi])]!r} lie on "
                    f"another chromosome or strand than their transcript"
                )
            # Check overlapping CDS rows without sorting a full DataFrame.
            if len(c_codes) > 1:
                co = np.lexsort((c_start_arr, c_codes))
                sc = c_codes[co]
                overlap = (sc[1:] == sc[:-1]) & (c_start_arr[co[1:]] <= c_end_arr[co[:-1]])
                if overlap.any():
                    hit_codes = pd.unique(sc[1:][overlap])
                    hit_names = [tx_order[int(c)] for c in hit_codes[:3]]
                    warnings.warn(
                        f"parse_gtf: {len(hit_codes)} transcript(s) have overlapping CDS rows, "
                        f"e.g. {hit_names!r} — several CDSs of one transcript, or a ribosomal "
                        f"frameshift; the rows are kept as given ({path}).",
                        stacklevel=2,
                    )
            cds_df = pd.DataFrame({
                "tx_id": c_tx_arr,
                "chrom": c_chrom_arr,
                "start": c_start_arr,
                "end": c_end_arr,
                "strand": c_strand_arr,
                "frame": c_frame_arr,
            })

    utr_df: pd.DataFrame | None = None
    if utr_tx:
        utr_keep = np.fromiter(
            (t in tx_to_code for t in utr_tx), dtype=bool, count=len(utr_tx),
        )
        n_utr_drop = int((~utr_keep).sum())
        n_dropped += n_utr_drop
        if utr_keep.any():
            u_tx_arr = np.asarray(utr_tx, dtype=object)[utr_keep]
            u_side_arr = np.asarray(utr_side, dtype=object)[utr_keep]
            u_chrom_arr = np.asarray(utr_chrom, dtype=object)[utr_keep]
            u_start_arr = np.asarray(utr_start, dtype=np.int64)[utr_keep]
            u_end_arr = np.asarray(utr_end, dtype=np.int64)[utr_keep]
            u_codes = np.fromiter(
                (tx_to_code[t] for t in u_tx_arr), dtype=np.int32, count=len(u_tx_arr),
            )
            bad_utr = u_chrom_arr != tx_chrom_arr[u_codes]
            if bad_utr.any():
                bi = int(np.flatnonzero(bad_utr)[0])
                raise ValueError(
                    f"UTR row(s) of transcript {tx_order[int(u_codes[bi])]!r} lie on "
                    f"another chromosome than their transcript"
                )
            utr_df = pd.DataFrame({
                "tx_id": u_tx_arr,
                "side": u_side_arr,
                "chrom": u_chrom_arr,
                "start": u_start_arr,
                "end": u_end_arr,
            })

    if n_dropped:
        warnings.warn(
            f"parse_gtf: dropped {n_dropped} exon/CDS/UTR row(s) that belong to no "
            f"transcript, i.e. to no id that exon rows name ({path}).",
            stacklevel=2,
        )

    # Warn on exonless transcript/gene-child records.
    exonless: Counter[str] = Counter()
    for tid in gtf_tx_records:
        if tid not in tx_to_code:
            exonless["transcript"] += 1
    for rid, rec in gff3_records.items():
        if rid not in tx_to_code and rid not in gene_rows:
            if any(p in gene_rows for p in rec.parents):
                exonless[rec.feature] += 1
    if exonless:
        warnings.warn(
            f"parse_gtf: {sum(exonless.values())} record(s) under a gene have no exon rows "
            f"and are not transcripts: {dict(exonless)} ({path}).",
            stacklevel=2,
        )

    # Vectorized exon_number along transcription (1..k on +/., k..1 on -).
    pos_in_run = np.arange(n_ex, dtype=np.int64) - np.repeat(run_starts, run_lens)
    lens_per_row = np.repeat(run_lens, run_lens)
    exon_numbers = np.where(
        ex_strand_arr == "-", lens_per_row - pos_in_run, pos_in_run + 1,
    ).astype(np.int64)

    tx_index = pd.Index(tx_order, name="tx_id")
    tx_order_arr = np.asarray(tx_order, dtype=object)
    exons = pd.DataFrame({
        "tx_id": tx_order_arr[ex_codes],
        "exon_number": exon_numbers,
        "chrom": ex_chrom_arr,
        "start": ex_start_arr,
        "end": ex_end_arr,
        "strand": ex_strand_arr,
    })

    transcripts = pd.DataFrame(
        {
            "gene_id": tx_gene_id,
            "chrom": tx_chrom,
            "start": tx_start,
            "end": tx_end,
            "strand": tx_strand,
            "biotype": tx_biotype,
            "length": tx_lengths,
            "name": tx_name,
            "support_level": tx_support,
        },
        index=tx_index,
    )

    spans = transcripts.groupby("gene_id", sort=False).agg(
        chrom=("chrom", "first"),
        start=("start", "min"),
        end=("end", "max"),
        strand=("strand", "first"),
    )
    missing_genes = spans.index.difference(list(gene_rows), sort=False)
    if len(missing_genes):
        sub_spans = spans.loc[missing_genes]
        for gid, chrom_v, s_v, e_v, st_v in zip(
            sub_spans.index,
            sub_spans["chrom"].to_numpy(),
            sub_spans["start"].to_numpy().tolist(),
            sub_spans["end"].to_numpy().tolist(),
            sub_spans["strand"].to_numpy(),
        ):
            bio_v, name_v = gene_labels_from_tx[gid]
            gene_rows[gid] = {
                "chrom": chrom_v,
                "start": int(s_v),
                "end": int(e_v),
                "strand": st_v,
                "biotype": bio_v,
                "name": name_v,
            }

    if gene_rows:
        g_idx = pd.Index(list(gene_rows), name="gene_id")
        g_vals = list(gene_rows.values())
        genes = pd.DataFrame(
            {
                "chrom": [r["chrom"] for r in g_vals],
                "start": np.asarray([r["start"] for r in g_vals], dtype=np.int64),
                "end": np.asarray([r["end"] for r in g_vals], dtype=np.int64),
                "strand": [r["strand"] for r in g_vals],
                "biotype": [r["biotype"] for r in g_vals],
                "name": [r["name"] for r in g_vals],
            },
            index=g_idx,
        )
    else:
        genes = _empty_df(_GENE_SCHEMA, index_name="gene_id")

    _cover_transcripts(genes, transcripts, spans)

    junctions, tx2junctions = _build_junctions_vectorized(
        tx_order=tx_order,
        tx_gene_id=transcripts["gene_id"],
        tx_chrom=transcripts["chrom"],
        tx_strand=transcripts["strand"],
        ex_codes=ex_codes,
        ex_start=ex_start_arr,
        ex_end=ex_end_arr,
        same_tx=same_tx,
    )

    return {
        "genes": genes,
        "transcripts": transcripts,
        "exons": exons,
        "cds": cds_df,
        "utr": utr_df,
        "junctions": junctions,
        "tx2junctions": tx2junctions,
    }


def _build_junctions_vectorized(
    *,
    tx_order: list[str],
    tx_gene_id: pd.Series,
    tx_chrom: pd.Series,
    tx_strand: pd.Series,
    ex_codes: np.ndarray,
    ex_start: np.ndarray,
    ex_end: np.ndarray,
    same_tx: np.ndarray,
) -> tuple[pd.DataFrame, sp.csr_matrix]:
    """Derive deduplicated junctions & boolean CSR ``tx2junctions`` in one vectorized pass."""
    n_tx = len(tx_order)
    if not same_tx.any():
        return (
            _empty_df(_JUNCTION_SCHEMA, index_name="junction_id"),
            sp.csr_matrix((n_tx, 0), dtype=bool),
        )

    i_tx = ex_codes[:-1][same_tx]
    i_start = ex_end[:-1][same_tx] + 1
    i_end = ex_start[1:][same_tx] - 1

    bad = i_end < i_start
    if bad.any():
        bi = int(np.flatnonzero(bad)[0])
        tid = tx_order[int(i_tx[bi])]
        raise ValueError(
            f"transcript {tid!r} has overlapping or touching adjacent exons; "
            f"cannot form a valid junction (intron start {int(i_start[bi])} > "
            f"end {int(i_end[bi])})."
        )

    tx_chrom_codes, chrom_uniques = pd.factorize(tx_chrom.to_numpy(), sort=False)
    tx_strand_codes, strand_uniques = pd.factorize(tx_strand.to_numpy(), sort=False)
    tx_gene_codes, gene_uniques = pd.factorize(tx_gene_id.to_numpy(), sort=False)

    i_chrom_code = tx_chrom_codes.astype(np.int32, copy=False)[i_tx]
    i_strand_code = tx_strand_codes.astype(np.int8, copy=False)[i_tx]
    i_gene_code = tx_gene_codes.astype(np.int32, copy=False)[i_tx]

    n_introns = len(i_tx)
    keys = np.empty(
        n_introns,
        dtype=[("c", "<i4"), ("s", "<i8"), ("e", "<i8"), ("st", "<i1")],
    )
    keys["c"] = i_chrom_code
    keys["s"] = i_start
    keys["e"] = i_end
    keys["st"] = i_strand_code

    _, first_idx, inv = np.unique(keys, return_index=True, return_inverse=True)
    # Restore exact first-appearance order.
    order = np.argsort(first_idx, kind="mergesort")
    rank = np.empty(len(order), dtype=np.int32)
    rank[order] = np.arange(len(order), dtype=np.int32)
    j_codes = rank[inv]
    u_idx = first_idx[order]

    u_chrom_codes = i_chrom_code[u_idx]
    u_start = i_start[u_idx]
    u_end = i_end[u_idx]
    u_strand_codes = i_strand_code[u_idx]
    u_gene_codes = i_gene_code[u_idx]

    chrom_cats = np.asarray(chrom_uniques, dtype=object)
    strand_cats = np.asarray(strand_uniques, dtype=object)
    gene_cats = np.asarray(gene_uniques, dtype=object)

    u_chrom_vals = chrom_cats[u_chrom_codes]
    u_strand_vals = strand_cats[u_strand_codes]
    u_gene_vals = gene_cats[u_gene_codes]

    jids = [
        f"{c}:{s}-{e}:{st}"
        for c, s, e, st in zip(
            u_chrom_vals, u_start.tolist(), u_end.tolist(), u_strand_vals,
        )
    ]

    # Build gene_ids_all: >98% of junctions belong to a single gene; only touch multi-gene ones.
    gene_ids_all: list[tuple[str, ...]] = [(str(g),) for g in u_gene_vals]
    diff_mask = i_gene_code != u_gene_codes[j_codes]
    if diff_mask.any():
        extra_idx = np.flatnonzero(diff_mask)
        multi: dict[int, list[str]] = {}
        for idx in extra_idx.tolist():
            jc = int(j_codes[idx])
            g = str(gene_cats[int(i_gene_code[idx])])
            lst = multi.get(jc)
            if lst is None:
                multi[jc] = [str(u_gene_vals[jc]), g]
            elif g not in lst:
                lst.append(g)
        for jc, lst in multi.items():
            gene_ids_all[jc] = tuple(lst)

    is_plus = u_strand_vals == "+"
    is_minus = u_strand_vals == "-"
    stranded = is_plus | is_minus

    donor = pd.array(np.where(is_minus, u_end, u_start), dtype="Int64")
    acceptor = pd.array(np.where(is_minus, u_start, u_end), dtype="Int64")
    if not stranded.all():
        donor[~stranded] = pd.NA
        acceptor[~stranded] = pd.NA

    junctions = pd.DataFrame(
        {
            "chrom": u_chrom_vals,
            "start": u_start,
            "end": u_end,
            "strand": u_strand_vals,
            "gene_id": u_gene_vals,
            "gene_ids_all": gene_ids_all,
            "donor_site": donor,
            "acceptor_site": acceptor,
        },
        index=pd.Index(jids, name="junction_id"),
    )

    tx2junctions = sp.csr_matrix(
        (np.ones(n_introns, dtype=bool), (i_tx.astype(np.int64), j_codes.astype(np.int64))),
        shape=(n_tx, len(jids)),
        dtype=bool,
    )
    return junctions, tx2junctions
