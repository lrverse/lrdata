"""GTF / GFF3 parsing for :class:`TranscriptCatalog` construction.

The two formats are told apart row by row from the attribute syntax
(``key "value"`` or ``key=value``) and read into one structure:

- **A transcript is an id that exon rows name** — through ``transcript_id``
  in GTF, through ``Parent`` in GFF3, where one exon row may list several
  parents and counts for each of them. Its fields come from its own record
  (the GTF ``transcript`` row; the GFF3 record carrying that ``ID``,
  whatever SO term types it: ``mRNA``, ``lnc_RNA``, ``V_gene_segment``, …).
  A GTF transcript without such a row is built from its exons, and a GFF3
  gene whose exons hang directly off it is its own transcript. Records that
  no exon row names (``TF_binding_site``, ``polyA_site``, an ``mRNA`` with
  CDS rows only) are not transcripts.
- **A gene** is a ``gene`` row in GTF and a top-level ``*gene`` record
  (``gene``, ``ncRNA_gene``, ``pseudogene``, …) in GFF3. A GFF3 transcript
  belongs to the gene its ``Parent`` chain leads to, so a ``miRNA`` under a
  ``primary_transcript`` reaches the gene above both.
- ``exon_number`` is the exon's rank along transcription, derived from the
  coordinates; an ``exon_number`` attribute is not read.
- GFF3 namespace prefixes (``gene:`` / ``transcript:``) are stripped so ids
  match their GTF spelling, and reading stops where the annotation ends
  (``##FASTA``, or a line starting with ``>``).
"""

from __future__ import annotations

import gzip
import re
import warnings
from collections import Counter, defaultdict
from pathlib import Path
from typing import Iterator, NamedTuple, TextIO

import numpy as np
import pandas as pd
import scipy.sparse as sp

_ATTR_RE: re.Pattern[str] = re.compile(r'(\w+)\s+"([^"]*)"')

#: Feature type → (table, UTR side) of the rows that hang off a transcript.
_CHILD_KIND: dict[str, tuple[str, str | None]] = {
    "exon": ("exons", None),
    "CDS": ("cds", None),
    **dict.fromkeys(("five_prime_utr", "5UTR", "five_prime_UTR"), ("utr", "5p")),
    **dict.fromkeys(("three_prime_utr", "3UTR", "three_prime_UTR"), ("utr", "3p")),
}
_CHILD_COLS: list[str] = ["tx_id", "side", "chrom", "start", "end", "strand", "frame"]

_JUNCTION_COLS: list[str] = [
    "chrom", "start", "end", "strand", "motif", "canonical", "novel",
    "gene_id", "gene_ids_all", "donor_site", "acceptor_site",
]


class _GTFRow(NamedTuple):
    chrom: str
    feature: str
    start: int
    end: int
    strand: str
    frame: str
    attrs: dict[str, str]
    gff3: bool
    raw: str


def _open_text(path: Path) -> TextIO:
    if path.suffix == ".gz":
        return gzip.open(path, "rt")
    return open(path, "rt")


def _parse_attributes(attr_str: str) -> tuple[dict[str, str], bool]:
    """The attributes, and whether they are GFF3 ``key=value`` pairs rather than GTF ``key "value"``."""
    attr_str = attr_str.strip()
    if _ATTR_RE.match(attr_str):
        return dict(_ATTR_RE.findall(attr_str)), False
    pairs = (field.split("=", 1) for field in attr_str.split(";") if "=" in field)
    return {key.strip(): value.strip() for key, value in pairs}, True


def _strip_ns(value: str) -> str:
    """Drop a GFF3 ``gene:`` / ``transcript:``-style namespace prefix."""
    return value.split(":", 1)[1] if ":" in value else value


def _parents(attrs: dict[str, str]) -> list[str]:
    """Every id in a GFF3 ``Parent`` attribute, namespace-stripped."""
    return [_strip_ns(p) for p in attrs.get("Parent", "").split(",") if p]


def _gene_of(tid: str, records: dict[str, _GTFRow], gene_rows: dict[str, dict]) -> str:
    """Follow GFF3 ``Parent`` links up from *tid* to its gene.

    The walk ends at a gene record, at an id with no record (a gene absent
    from the file) or at a record without a parent, which is then its own gene.
    """
    seen = {tid}
    gid = tid
    while gid not in gene_rows and gid in records:
        parents = _parents(records[gid].attrs)
        if not parents:
            break
        if len(parents) > 1 or parents[0] in seen:
            raise ValueError(
                f"transcript {tid!r}: record {gid!r} has parents {parents!r}; "
                f"a transcript belongs to one gene"
            )
        gid = parents[0]
        seen.add(gid)
    return gid


def _tx_fields(row: _GTFRow, gid: str, tid: str) -> dict[str, object]:
    """The transcripts-table fields for one transcript-level record."""
    attrs = row.attrs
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
    """Yield parsed rows up to the end of the annotation, skipping comment / empty lines."""
    with _open_text(path) as fh:
        for line_no, raw in enumerate(fh, start=1):
            if raw.startswith(("##FASTA", ">")):
                return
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
            attrs, gff3 = _parse_attributes(fields[8])
            yield _GTFRow(fields[0], fields[2], start, end, fields[6], fields[7], attrs, gff3, raw)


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

    The module docstring states what counts as a transcript and a gene in
    each format. Three things are reported as warnings: exon / CDS / UTR rows
    that belong to no transcript (dropped), records under a gene that no exon
    row names (not transcripts), and transcripts whose CDS rows overlap (an
    alternative start codon or a ribosomal frameshift; kept as given).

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
        The file is malformed, lacks required attributes, has no exon row
        that belongs to a transcript, lists one parent twice on a row or
        several genes for a transcript, contains overlapping exons within a
        transcript, or places a transcript on another chromosome or strand
        than its gene.
    """
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"GTF not found: {path}")

    gene_rows: dict[str, dict[str, object]] = {}
    records: dict[str, _GTFRow] = {}
    first_exon: dict[str, _GTFRow] = {}
    children: dict[str, list[tuple]] = {"exons": [], "cds": [], "utr": []}
    n_dropped = 0

    for row in _iter_gtf(path):
        a = row.attrs
        kind = _CHILD_KIND.get(row.feature)

        if kind is not None:
            if row.gff3:
                owners = _parents(a)
                if len(set(owners)) < len(owners):
                    raise ValueError(f"{row.feature} row names one parent twice: {row.raw[:120]!r}")
                n_dropped += not owners
            elif a.get("transcript_id"):
                owners = [a["transcript_id"]]
                if kind[0] == "exons":
                    first_exon.setdefault(owners[0], row)
            else:
                raise ValueError(f"{row.feature} row without a 'transcript_id': {row.raw[:120]!r}")
            children[kind[0]] += [
                (tid, kind[1], row.chrom, row.start, row.end, row.strand, row.frame) for tid in owners
            ]

        elif row.feature.lower().endswith("gene") and "Parent" not in a:
            gid = _strip_ns(a.get("ID", "")) if row.gff3 else a.get("gene_id")
            if not gid:
                raise ValueError(f"gene row without a 'gene_id' or 'ID': {row.raw[:120]!r}")
            gene_rows.setdefault(
                gid,
                {
                    "chrom": row.chrom,
                    "start": row.start,
                    "end": row.end,
                    "strand": row.strand,
                    "biotype": a.get("gene_biotype") or a.get("gene_type") or a.get("biotype") or "",
                    "name": a.get("gene_name") or a.get("Name") or "",
                },
            )
            if row.gff3:
                records.setdefault(gid, row)

        elif row.gff3:
            if "ID" in a:
                records.setdefault(_strip_ns(a["ID"]), row)

        elif row.feature == "transcript":
            if not a.get("transcript_id") or not a.get("gene_id"):
                raise ValueError(f"transcript row without a 'transcript_id' or 'gene_id': {row.raw[:120]!r}")
            records.setdefault(a["transcript_id"], row)

    tables = {name: pd.DataFrame(rows, columns=_CHILD_COLS) for name, rows in children.items()}

    tx_rows: dict[str, dict[str, object]] = {}
    gene_labels_from_tx: dict[str, dict[str, str]] = {}
    extents = tables["exons"].groupby("tx_id", sort=False).agg(start=("start", "min"), end=("end", "max"))
    for tid, lo, hi in extents.itertuples():
        row = records.get(tid)
        if row is None:
            if tid not in first_exon:
                continue
            row = first_exon[tid]._replace(start=lo, end=hi)
        gid = _gene_of(tid, records, gene_rows) if row.gff3 else row.attrs.get("gene_id")
        if not gid:
            raise ValueError(f"transcript {tid!r} has no 'gene_id': {row.raw[:120]!r}")
        tx_rows[tid] = _tx_fields(row, gid, tid)
        gene_labels_from_tx.setdefault(gid, {
            "biotype": row.attrs.get("gene_biotype") or row.attrs.get("gene_type") or "",
            "name": row.attrs.get("gene_name") or "",
        })

    kept = {name: table["tx_id"].isin(tx_rows) for name, table in tables.items()}
    n_dropped += sum(int((~keep).sum()) for keep in kept.values())
    if n_dropped:
        warnings.warn(
            f"parse_gtf: dropped {n_dropped} exon/CDS/UTR row(s) that belong to no "
            f"transcript, i.e. to no id that exon rows name ({path}).",
            stacklevel=2,
        )
    exons, cds, utr = (tables[name][kept[name]].reset_index(drop=True) for name in ("exons", "cds", "utr"))
    if exons.empty:
        raise ValueError(f"GTF {path} contains no exon rows that belong to a transcript.")

    exonless = Counter(
        row.feature
        for rid, row in records.items()
        if rid not in tx_rows and rid not in gene_rows
        and (not row.gff3 or any(p in gene_rows for p in _parents(row.attrs)))
    )
    if exonless:
        warnings.warn(
            f"parse_gtf: {sum(exonless.values())} record(s) under a gene have no exon rows "
            f"and are not transcripts: {dict(exonless)} ({path}).",
            stacklevel=2,
        )

    by_start = cds.sort_values(["tx_id", "start"], kind="stable")
    same_tx = by_start["tx_id"].to_numpy()[1:] == by_start["tx_id"].to_numpy()[:-1]
    overlap = same_tx & (by_start["start"].to_numpy()[1:] <= by_start["end"].to_numpy()[:-1])
    if overlap.any():
        hit = pd.unique(by_start["tx_id"].to_numpy()[1:][overlap])
        warnings.warn(
            f"parse_gtf: {len(hit)} transcript(s) have overlapping CDS rows, e.g. "
            f"{list(hit[:3])!r} — several CDSs of one transcript, or a ribosomal "
            f"frameshift; the rows are kept as given ({path}).",
            stacklevel=2,
        )

    along = exons["start"].where(exons["strand"] != "-", -exons["start"])
    exons.insert(1, "exon_number", along.groupby(exons["tx_id"]).rank(method="first").astype(np.int64))
    exons = exons.drop(columns=["side", "frame"])
    cds = cds.drop(columns="side") if len(cds) else None
    utr = utr.drop(columns=["strand", "frame"]) if len(utr) else None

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
    the same intronic coordinates collapse to the same junction. With only
    single-exon transcripts the table is empty but keeps its columns.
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
                donor, acceptor = (
                    (intron_end, intron_start) if strand == "-"
                    else (intron_start, intron_end)
                )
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

    junctions = pd.DataFrame.from_dict(
        junction_rows, orient="index", columns=_JUNCTION_COLS,
    )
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
