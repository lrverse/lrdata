"""GTF / GFF3 parsing for :class:`TranscriptCatalog` construction.

GTF rows are recognised by their attribute keys (``gene_id`` /
``transcript_id``). GFF3 rows are recognised *structurally*: any
top-level ``*gene`` record is a gene (``gene``, ``ncRNA_gene``,
``pseudogene``, …), and any other ``ID`` + ``Parent`` record whose
parent is a gene is a transcript (``mRNA``, ``lnc_RNA``, ``miRNA``,
``pseudogenic_transcript``, …) — matching literal feature names instead
would silently drop every non-coding transcript. GFF3 namespace
prefixes (``gene:`` / ``transcript:``) are stripped so ids match their
GTF spelling.
"""

from __future__ import annotations

import gzip
import re
import warnings
from collections import defaultdict
from pathlib import Path
from typing import Iterator, NamedTuple, TextIO

import numpy as np
import pandas as pd
import scipy.sparse as sp

_ATTR_RE: re.Pattern[str] = re.compile(r'(\w+)\s+"([^"]*)"')

_FEAT_TX: frozenset[str] = frozenset({"transcript", "mRNA"})
_FEAT_EXON: frozenset[str] = frozenset({"exon"})
_FEAT_CDS: frozenset[str] = frozenset({"CDS"})
_FEAT_5UTR: frozenset[str] = frozenset({"five_prime_utr", "5UTR", "five_prime_UTR"})
_FEAT_3UTR: frozenset[str] = frozenset({"three_prime_utr", "3UTR", "three_prime_UTR"})


class _GTFRow(NamedTuple):
    chrom: str
    source: str
    feature: str
    start: int
    end: int
    score: str
    strand: str
    frame: str
    attrs: dict[str, str]
    raw: str


def _open_text(path: Path) -> TextIO:
    if path.suffix == ".gz":
        return gzip.open(path, "rt")
    return open(path, "rt")


def _parse_attributes(attr_str: str) -> dict[str, str]:
    quoted = dict(_ATTR_RE.findall(attr_str))
    if quoted:
        return quoted
    attrs: dict[str, str] = {}
    for field in attr_str.strip().rstrip(";").split(";"):
        if not field.strip() or "=" not in field:
            continue
        key, value = field.split("=", 1)
        attrs[key.strip()] = value.strip()
    return attrs


def _strip_ns(value: str) -> str:
    """Drop a GFF3 ``gene:`` / ``transcript:``-style namespace prefix."""
    return value.split(":", 1)[1] if ":" in value else value


def _resolve_id(
    attrs: dict[str, str], native: str, structural: str,
) -> str | None:
    """First id from *native* (GTF attribute) or *structural* (GFF3 ``ID`` /
    ``Parent``). Structural values are namespace-stripped; multi-value
    fields (``Parent=a,b``) keep their first entry."""
    value = attrs.get(native)
    if value:
        return value.split(",", 1)[0]
    value = attrs.get(structural)
    if value:
        return _strip_ns(value.split(",", 1)[0])
    return None


def _tx_fields(
    row: _GTFRow, attrs: dict[str, str], gid: str, tid: str,
) -> dict[str, object]:
    """The transcripts-table fields for one transcript-level record."""
    return {
        "gene_id": gid,
        "chrom": row.chrom,
        "start": row.start,
        "end": row.end,
        "strand": row.strand,
        "biotype": (
            attrs.get("transcript_biotype")
            or attrs.get("transcript_type")
            or attrs.get("biotype")
            or ""
        ),
        "length": row.end - row.start + 1,
        "name": attrs.get("transcript_name") or attrs.get("Name") or "",
        "novel": tid.startswith("BambuTx"),
        "id_base": tid.split(".", 1)[0],
        "support_level": attrs.get("transcript_support_level", ""),
    }


def _iter_gtf(path: Path) -> Iterator[_GTFRow]:
    """Yield parsed rows from a GTF, skipping comment / empty lines."""
    with _open_text(path) as fh:
        for line_no, raw in enumerate(fh, start=1):
            if not raw.strip() or raw.startswith("#"):
                continue
            fields = raw.rstrip("\n").split("\t")
            if len(fields) != 9:
                raise ValueError(
                    f"GTF parse error at {path}:{line_no}: expected 9 "
                    f"tab-separated fields, got {len(fields)}.\n"
                    f"  Line: {raw[:120]!r}"
                )
            try:
                start = int(fields[3])
                end = int(fields[4])
            except ValueError as e:
                raise ValueError(
                    f"GTF parse error at {path}:{line_no}: "
                    f"non-integer coordinate.\n  Line: {raw[:120]!r}"
                ) from e
            yield _GTFRow(
                chrom=fields[0],
                source=fields[1],
                feature=fields[2],
                start=start,
                end=end,
                score=fields[5],
                strand=fields[6],
                frame=fields[7],
                attrs=_parse_attributes(fields[8]),
                raw=raw,
            )


def _cover_transcripts(genes: pd.DataFrame, transcripts: pd.DataFrame, spans: pd.DataFrame) -> None:
    """Widen every gene in place to ``spans``, the extent of its transcripts.

    A transcript on another chromosome or strand than its gene raises.
    """
    own = genes.loc[transcripts["gene_id"], ["chrom", "strand"]].to_numpy()
    off = (own != transcripts[["chrom", "strand"]].to_numpy()).any(axis=1)
    if off.any():
        raise ValueError(
            f"{int(off.sum())} transcript(s) lie on another chromosome or strand than "
            f"their gene, e.g. {list(transcripts.index[off][:3])!r}; a gene_id names one locus"
        )
    span = spans.reindex(genes.index)
    genes["start"] = np.fmin(genes["start"], span["start"]).astype(np.int64)
    genes["end"] = np.fmax(genes["end"], span["end"]).astype(np.int64)


def parse_gtf(path: str | Path) -> dict[str, object]:
    """Parse a GTF/GFF3 into the table set required by :class:`TranscriptCatalog`.

    See the module docstring for how GFF3 gene/transcript levels are
    recognised structurally and namespace prefixes stripped. Child rows
    whose parent never resolves to a transcript-level record are dropped
    with a warning.

    Every gene spans its transcripts: an extended annotation can add
    isoforms beyond a gene record, and a gene's extent is what read walks
    fetch. A gene with no gene record is built from its transcripts and
    takes their ``gene_name`` / ``gene_type`` (or ``gene_biotype``).

    Parameters
    ----------
    path
        Path to a GTF/GFF3, optionally gzipped (``.gz``).

    Returns
    -------
    dict
        Keys: ``genes``, ``transcripts``, ``exons``, ``cds``, ``utr``,
        ``junctions``, ``tx2junctions``.

    Raises
    ------
    FileNotFoundError
        The path does not exist.
    ValueError
        The file is malformed, lacks required attributes, contains
        pathological exon overlap, or places a transcript on another
        chromosome or strand than its gene.
    """
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"GTF not found: {path}")

    gene_rows: dict[str, dict[str, object]] = {}
    tx_rows: dict[str, dict[str, object]] = {}
    exon_rows: list[dict[str, object]] = []
    cds_rows: list[dict[str, object]] = []
    utr_rows: list[dict[str, object]] = []
    deferred_tx: list[tuple[str, str, dict[str, object]]] = []
    gene_labels_from_tx: dict[str, dict[str, str]] = {}

    exon_counter: dict[str, int] = defaultdict(int)

    for row in _iter_gtf(path):
        a = row.attrs

        if row.feature.lower().endswith("gene") and "Parent" not in a:
            gid = _resolve_id(a, "gene_id", "ID")
            if gid is None:
                raise ValueError(
                    f"gene feature missing 'gene_id' or 'ID' attribute: "
                    f"{row.raw[:120]!r}"
                )
            gene_rows.setdefault(
                gid,
                {
                    "chrom": row.chrom,
                    "start": row.start,
                    "end": row.end,
                    "strand": row.strand,
                    "biotype": (
                        a.get("gene_biotype")
                        or a.get("gene_type")
                        or a.get("biotype")
                        or ""
                    ),
                    "name": a.get("gene_name") or a.get("Name") or "",
                },
            )

        elif row.feature in _FEAT_TX:
            tid = _resolve_id(a, "transcript_id", "ID")
            gid = _resolve_id(a, "gene_id", "Parent")
            if tid is None or gid is None:
                raise ValueError(
                    f"transcript feature missing transcript ID or gene "
                    f"parent: {row.raw[:120]!r}"
                )
            tx_rows.setdefault(tid, _tx_fields(row, a, gid, tid))
            gene_labels_from_tx.setdefault(gid, {
                "biotype": a.get("gene_biotype") or a.get("gene_type") or "",
                "name": a.get("gene_name") or "",
            })

        elif row.feature in _FEAT_EXON:
            tid = _resolve_id(a, "transcript_id", "Parent")
            if tid is None:
                raise ValueError(
                    f"exon feature missing 'transcript_id' or 'Parent': "
                    f"{row.raw[:120]!r}"
                )
            exon_number = a.get("exon_number")
            if exon_number is None:
                exon_counter[tid] += 1
                exon_number_val = exon_counter[tid]
            else:
                exon_number_val = int(exon_number)
            exon_rows.append(
                {
                    "tx_id": tid,
                    "exon_number": exon_number_val,
                    "chrom": row.chrom,
                    "start": row.start,
                    "end": row.end,
                    "strand": row.strand,
                }
            )

        elif row.feature in _FEAT_CDS:
            tid = _resolve_id(a, "transcript_id", "Parent")
            if tid is None:
                raise ValueError(
                    f"CDS feature missing 'transcript_id' or 'Parent': "
                    f"{row.raw[:120]!r}"
                )
            cds_rows.append(
                {
                    "tx_id": tid,
                    "chrom": row.chrom,
                    "start": row.start,
                    "end": row.end,
                    "strand": row.strand,
                    "frame": row.frame,
                }
            )

        elif row.feature in _FEAT_5UTR:
            tid = _resolve_id(a, "transcript_id", "Parent")
            if tid is None:
                raise ValueError(
                    f"5'UTR feature missing 'transcript_id' or 'Parent': "
                    f"{row.raw[:120]!r}"
                )
            utr_rows.append(
                {
                    "tx_id": tid,
                    "side": "5p",
                    "chrom": row.chrom,
                    "start": row.start,
                    "end": row.end,
                }
            )

        elif row.feature in _FEAT_3UTR:
            tid = _resolve_id(a, "transcript_id", "Parent")
            if tid is None:
                raise ValueError(
                    f"3'UTR feature missing 'transcript_id' or 'Parent': "
                    f"{row.raw[:120]!r}"
                )
            utr_rows.append(
                {
                    "tx_id": tid,
                    "side": "3p",
                    "chrom": row.chrom,
                    "start": row.start,
                    "end": row.end,
                }
            )

        elif "ID" in a and "Parent" in a:
            # GFF3 transcript-level record of any SO type (lnc_RNA, miRNA,
            # pseudogenic_transcript, …); resolved against the gene set
            # after the pass, since genes may appear later in the file.
            tid = _strip_ns(a["ID"].split(",", 1)[0])
            gid = _strip_ns(a["Parent"].split(",", 1)[0])
            deferred_tx.append((tid, gid, _tx_fields(row, a, gid, tid)))

    for tid, gid, fields in deferred_tx:
        if gid in gene_rows:
            tx_rows.setdefault(tid, fields)

    n_orphan = sum(
        1
        for rows_ in (exon_rows, cds_rows, utr_rows)
        for r in rows_
        if r["tx_id"] not in tx_rows
    )
    if n_orphan:
        warnings.warn(
            f"parse_gtf: dropped {n_orphan} exon/CDS/UTR row(s) whose "
            f"parent is not a recognised transcript-level record ({path}).",
            stacklevel=2,
        )
        exon_rows = [r for r in exon_rows if r["tx_id"] in tx_rows]
        cds_rows = [r for r in cds_rows if r["tx_id"] in tx_rows]
        utr_rows = [r for r in utr_rows if r["tx_id"] in tx_rows]

    if not tx_rows:
        raise ValueError(f"GTF {path} contains no transcript rows.")
    if not exon_rows:
        raise ValueError(f"GTF {path} contains no exon rows.")

    transcripts = pd.DataFrame.from_dict(tx_rows, orient="index")
    transcripts.index.name = "tx_id"

    spans = transcripts.groupby("gene_id").agg(
        chrom=("chrom", "first"), start=("start", "min"), end=("end", "max"), strand=("strand", "first"),
    )
    for gid in spans.index.difference(list(gene_rows)):
        gene_rows[gid] = {**spans.loc[gid].to_dict(), **gene_labels_from_tx[gid]}
    genes = pd.DataFrame.from_dict(gene_rows, orient="index")
    genes.index.name = "gene_id"
    _cover_transcripts(genes, transcripts, spans)

    exons = pd.DataFrame(exon_rows)
    cds = pd.DataFrame(cds_rows) if cds_rows else None
    utr = pd.DataFrame(utr_rows) if utr_rows else None

    junctions, tx2junctions = _build_junctions(transcripts, exons)

    return {
        "genes": genes,
        "transcripts": transcripts,
        "exons": exons,
        "cds": cds,
        "utr": utr,
        "junctions": junctions,
        "tx2junctions": tx2junctions,
    }


def _build_junctions(
    transcripts: pd.DataFrame,
    exons: pd.DataFrame,
) -> tuple[pd.DataFrame, sp.csr_matrix]:
    """Derive a deduplicated junctions table and the tx → junctions sparse map.

    A junction is the intron between two adjacent exons of the same
    transcript. Junction IDs use 1-based inclusive intronic coordinates:
    ``chrom:intron_start-intron_end:strand``. Multiple transcripts using
    the same intronic coordinates collapse to the same junction.
    """
    tx_to_gene = dict(transcripts["gene_id"].items())
    junction_rows: dict[str, dict[str, object]] = {}
    tx_to_junctions: dict[str, list[str]] = defaultdict(list)

    exons_sorted = exons.sort_values(
        ["tx_id", "start"], kind="stable"
    ).reset_index(drop=True)

    tx_id_arr = exons_sorted["tx_id"].to_numpy()
    starts = exons_sorted["start"].to_numpy()
    ends = exons_sorted["end"].to_numpy()
    chroms = exons_sorted["chrom"].to_numpy()
    strands = exons_sorted["strand"].to_numpy()

    n = len(exons_sorted)
    if n == 0:
        return _empty_junctions(transcripts)

    run_starts: list[int] = [0]
    for i in range(1, n):
        if tx_id_arr[i] != tx_id_arr[i - 1]:
            run_starts.append(i)
    run_starts.append(n)

    for k in range(len(run_starts) - 1):
        i0 = run_starts[k]
        i1 = run_starts[k + 1]
        if i1 - i0 < 2:
            continue

        tid = tx_id_arr[i0]
        if tid not in tx_to_gene:
            raise ValueError(
                f"exon references unknown transcript_id {tid!r} "
                f"(no transcript feature row)."
            )
        gid = tx_to_gene[tid]
        chrom = chroms[i0]
        strand = strands[i0]

        for j in range(i0, i1 - 1):
            intron_start = ends[j] + 1
            intron_end = starts[j + 1] - 1
            if intron_end < intron_start:
                raise ValueError(
                    f"transcript {tid!r} has overlapping or non-sorted "
                    f"adjacent exons (rows {j}, {j+1}); cannot form a "
                    f"valid junction (intron start {intron_start} > end "
                    f"{intron_end})."
                )
            jid = f"{chrom}:{intron_start}-{intron_end}:{strand}"
            if jid not in junction_rows:
                if strand == "+":
                    donor, acceptor = intron_start, intron_end
                elif strand == "-":
                    donor, acceptor = intron_end, intron_start
                else:
                    donor, acceptor = intron_start, intron_end
                junction_rows[jid] = {
                    "chrom": chrom,
                    "start": int(intron_start),
                    "end": int(intron_end),
                    "strand": strand,
                    "motif": "unknown",
                    "canonical": False,
                    "novel": False,
                    "gene_id": gid,
                    "gene_ids_all": [gid],
                    "donor_site": int(donor),
                    "acceptor_site": int(acceptor),
                }
            else:
                gene_ids = junction_rows[jid]["gene_ids_all"]
                if gid not in gene_ids:
                    gene_ids.append(gid)
            tx_to_junctions[tid].append(jid)

    junctions = pd.DataFrame.from_dict(junction_rows, orient="index")
    junctions.index.name = "junction_id"

    tx_index = {t: i for i, t in enumerate(transcripts.index)}
    j_index = {j: i for i, j in enumerate(junctions.index)}

    rows: list[int] = []
    cols: list[int] = []
    for tid, jids in tx_to_junctions.items():
        ti = tx_index[tid]
        for jid in jids:
            rows.append(ti)
            cols.append(j_index[jid])
    data = np.ones(len(rows), dtype=bool)
    tx2junctions = sp.csr_matrix(
        (
            data,
            (
                np.asarray(rows, dtype=np.int64),
                np.asarray(cols, dtype=np.int64),
            ),
        ),
        shape=(len(transcripts), len(junctions)),
        dtype=bool,
    )
    return junctions, tx2junctions


def _empty_junctions(
    transcripts: pd.DataFrame,
) -> tuple[pd.DataFrame, sp.csr_matrix]:
    """Return empty junctions table + zero-column sparse map.

    Used when the catalog contains only single-exon transcripts.
    """
    junctions = pd.DataFrame(
        columns=[
            "chrom",
            "start",
            "end",
            "strand",
            "motif",
            "canonical",
            "novel",
            "gene_id",
            "gene_ids_all",
            "donor_site",
            "acceptor_site",
        ]
    )
    junctions.index.name = "junction_id"
    tx2junctions = sp.csr_matrix((len(transcripts), 0), dtype=bool)
    return junctions, tx2junctions
