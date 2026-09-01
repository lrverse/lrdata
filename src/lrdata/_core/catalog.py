"""Structural transcript, gene, exon, and junction catalog."""

from __future__ import annotations

import hashlib
import json
import warnings
from pathlib import Path
from typing import Iterable, Literal

import numpy as np
import pandas as pd
import scipy.sparse as sp

from .events import EVENT_TYPES

_GENE_STRUCT_COLS: tuple[str, ...] = (
    "chrom", "start", "end", "strand", "biotype", "name",
)
_TX_STRUCT_COLS: tuple[str, ...] = (
    "gene_id", "chrom", "start", "end", "strand",
    "biotype", "length", "name", "novel", "id_base", "support_level",
)
_EXON_STRUCT_COLS: tuple[str, ...] = (
    "tx_id", "exon_number", "chrom", "start", "end", "strand",
)
_JUNC_STRUCT_COLS: tuple[str, ...] = (
    "chrom", "start", "end", "strand",
    "motif", "canonical", "novel",
    "gene_id", "gene_ids_all", "donor_site", "acceptor_site",
)
_CDS_STRUCT_COLS: tuple[str, ...] = (
    "tx_id", "chrom", "start", "end", "strand", "frame",
)
_UTR_STRUCT_COLS: tuple[str, ...] = (
    "tx_id", "side", "chrom", "start", "end",
)
_EVENT_STRUCT_COLS: tuple[str, ...] = (
    "event_type", "gene_id", "alt_region", "strand",
    "inclusion_junctions", "exclusion_junctions",
)


class TranscriptCatalog:
    """Structural catalog for long-read transcriptomics.

    Parameters
    ----------
    genes
        Indexed by ``gene_id``.
    transcripts
        Indexed by ``tx_id``. Must have a ``gene_id`` column.
    exons
        Long-form table; one row per exon.
    junctions
        Indexed by ``junction_id`` (``chrom:start-end:strand``).
    tx2junctions
        Boolean CSR of shape ``(n_transcripts, n_junctions)``. Row order
        matches ``transcripts.index``; column order matches
        ``junctions.index``.
    cds, utr
        Optional long-form tables with CDS / UTR coordinates per
        transcript.
    events
        Optional table populated by :meth:`detect_events`.

    Raises
    ------
    TypeError
        ``tx2junctions`` is not a scipy.sparse matrix.
    ValueError
        ``tx2junctions`` shape inconsistent with the transcript /
        junction tables, ``transcripts.gene_id`` references unknown
        gene IDs, or ``exons.tx_id`` references unknown transcript IDs.
    """

    def __init__(
        self,
        *,
        genes: pd.DataFrame,
        transcripts: pd.DataFrame,
        exons: pd.DataFrame,
        junctions: pd.DataFrame,
        tx2junctions: sp.csr_matrix,
        cds: pd.DataFrame | None = None,
        utr: pd.DataFrame | None = None,
        events: pd.DataFrame | None = None,
    ) -> None:
        self.genes = genes
        self.transcripts = transcripts
        self.exons = exons
        self.junctions = junctions
        self.tx2junctions = tx2junctions
        self.cds = cds
        self.utr = utr
        self.events = events
        self._validate()

    def _validate(self) -> None:
        n_tx = len(self.transcripts)
        n_jc = len(self.junctions)

        if not sp.issparse(self.tx2junctions):
            raise TypeError(
                "tx2junctions must be a scipy.sparse matrix, got "
                f"{type(self.tx2junctions).__name__}."
            )
        if self.tx2junctions.shape != (n_tx, n_jc):
            raise ValueError(
                f"tx2junctions shape {self.tx2junctions.shape} does not "
                f"match (n_transcripts={n_tx}, n_junctions={n_jc})."
            )

        if "gene_id" not in self.transcripts.columns:
            raise ValueError("transcripts must have a 'gene_id' column.")
        missing_genes = set(self.transcripts["gene_id"]) - set(self.genes.index)
        if missing_genes:
            sample = sorted(missing_genes)[:3]
            raise ValueError(
                f"{len(missing_genes)} gene_id(s) in transcripts not "
                f"present in genes table (e.g. {sample!r})."
            )

        if len(self.exons):
            missing_tx = set(self.exons["tx_id"]) - set(self.transcripts.index)
            if missing_tx:
                sample = sorted(missing_tx)[:3]
                raise ValueError(
                    f"{len(missing_tx)} tx_id(s) in exons not present in "
                    f"transcripts table (e.g. {sample!r})."
                )

    @classmethod
    def from_gtf(cls, path: str | Path) -> "TranscriptCatalog":
        """Build a catalog from a GTF / GFF file (gzipped accepted).

        Raises
        ------
        FileNotFoundError
            ``path`` does not exist.
        ValueError
            The file is malformed or lacks required attributes.
        """
        from .gtf import parse_gtf

        tables = parse_gtf(path)
        return cls(
            genes=tables["genes"],
            transcripts=tables["transcripts"],
            exons=tables["exons"],
            junctions=tables["junctions"],
            tx2junctions=tables["tx2junctions"],
            cds=tables["cds"],
            utr=tables["utr"],
        )

    def detect_events(
        self,
        types: Iterable[str] = EVENT_TYPES,
        *,
        min_transcripts_per_gene: int = 2,
    ) -> pd.DataFrame:
        """Detect local splicing events (SUPPA2-style) and store them in :attr:`events`.

        Use this for **quantitative / comparative** splicing analysis. Every
        event carries inclusion vs exclusion junction sets — the inputs for a
        PSI ("percent spliced in") calculation and differential-splicing
        (ΔPSI) testing between conditions. The output is a flat, genome-wide,
        SUPPA2-formatted table, well suited to cross-gene statistics and to
        interoperating with SUPPA2 tooling.

        Seven event types are detected (``SE``, ``A5SS``, ``A3SS``, ``RI``,
        ``MX``, ``AF``, ``AL``). A single structural change may legitimately
        appear under more than one type — e.g. an exon skip is also an
        ``A5SS``/``A3SS`` relative to its flanking junctions — because each
        local event is a junction-pair pattern. That decomposition is by
        design.

        For the complementary *per-gene structural* view (how isoforms branch
        and merge, which transcripts take which path), use
        :meth:`build_splice_graph`.

        Re-running overwrites the previous events table.
        """
        from .events import detect_events as _detect

        self.events = _detect(
            self.transcripts,
            self.exons,
            self.junctions,
            types=types,
            min_transcripts_per_gene=min_transcripts_per_gene,
        )
        return self.events

    def build_splice_graph(
        self,
        gene_id: str,
        *,
        include_termini: bool = True,
        max_paths_per_bubble: int = 8,
    ):
        """Build a per-gene splice graph and detect its alternative-splicing bubbles.

        Use this for **structural understanding and visualization** of a
        single gene: how its isoforms branch and merge, where the alternative
        regions ("bubbles") are, and which transcripts take which path. It
        returns a :class:`~lrdata._core.splice_graph.SpliceGraph` — a
        ``networkx`` graph plus typed bubbles — meant to be traversed or
        plotted one gene at a time, not aggregated genome-wide.

        Bubble ``type`` labels are a coarse, geometry-based heuristic. For
        standardized, quantification-ready event calls (PSI/ΔPSI, genome-wide,
        SUPPA2-comparable), use :meth:`detect_events` instead.

        See :func:`lrdata._core.splice_graph.build_splice_graph`.
        """
        from .splice_graph import build_splice_graph as _impl

        return _impl(
            self, gene_id,
            include_termini=include_termini,
            max_paths_per_bubble=max_paths_per_bubble,
        )

    def get_exons(self, tx_id: str) -> pd.DataFrame:
        """All exons of a given transcript, ordered by ``exon_number``."""
        if tx_id not in self.transcripts.index:
            raise KeyError(f"{tx_id!r} not in transcripts.")
        out = self.exons[self.exons["tx_id"] == tx_id]
        if "exon_number" in out.columns:
            out = out.sort_values("exon_number")
        return out

    def get_cds(self, tx_id: str) -> pd.DataFrame:
        """CDS regions of a transcript. Empty DataFrame if no CDS table."""
        if self.cds is None:
            return pd.DataFrame()
        return self.cds[self.cds["tx_id"] == tx_id]

    def get_utr(
        self,
        tx_id: str,
        side: Literal["5p", "3p"] | None = None,
    ) -> pd.DataFrame:
        """UTR regions of a transcript, optionally filtered by side.

        When the catalog carries an explicit ``utr`` table it is used
        directly. When it does not (e.g. a GTF that annotated CDS but no
        ``UTR``/``five_prime_utr`` features), the UTRs are *derived* as
        the exonic regions outside the CDS — ``exon ∖ cds`` — which is
        the structural definition of a UTR (ggtranscript ``add_utr`` uses
        the same ``GenomicRanges::setdiff(exons, cds)``). Derivation is a
        property of the structure, so it belongs here in the catalog
        rather than being re-computed by every figure that needs UTRs.

        Returns an empty frame only when neither an explicit table nor a
        CDS (needed to derive) is available.
        """
        if self.utr is not None:
            out = self.utr[self.utr["tx_id"] == tx_id]
        else:
            out = self._derive_utr(tx_id)
        if side is not None:
            out = out[out["side"] == side]
        return out

    def _derive_utr(self, tx_id: str) -> pd.DataFrame:
        """Derive UTR rows as ``exon ∖ cds`` for one transcript.

        Empty when the transcript has no CDS (UTR is defined relative to
        the CDS). Sides are assigned by strand: the piece upstream of the
        CDS is the 5′ UTR, downstream is the 3′ UTR.

        Raises
        ------
        ValueError
            A CDS base falls outside the transcript's exons (an
            exon/CDS inconsistency that would silently corrupt the
            subtraction).
        """
        exons = self.get_exons(tx_id)
        cds = self.get_cds(tx_id)
        if exons.empty or cds.empty:
            return pd.DataFrame(columns=list(_UTR_STRUCT_COLS))

        exon_iv = list(
            zip(exons["start"].astype(int), exons["end"].astype(int))
        )
        cds_iv = list(zip(cds["start"].astype(int), cds["end"].astype(int)))

        # fail loud on exon/CDS inconsistency: every CDS base must be exonic
        leftover = _subtract_inclusive(cds_iv, exon_iv)
        if leftover:
            raise ValueError(
                f"_derive_utr: transcript {tx_id!r} has CDS bases outside "
                f"its exons (e.g. {leftover[0]!r}); the exon/CDS annotation "
                f"is inconsistent."
            )

        utr_iv = _subtract_inclusive(exon_iv, cds_iv)
        if not utr_iv:
            return pd.DataFrame(columns=list(_UTR_STRUCT_COLS))

        cds_min = min(s for s, _ in cds_iv)
        cds_max = max(e for _, e in cds_iv)
        strand = str(exons["strand"].iloc[0])
        chrom = exons["chrom"].iloc[0] if "chrom" in exons.columns else None

        rows = []
        for s, e in utr_iv:
            upstream = e < cds_min  # entirely 5′-genomic of the CDS span
            if strand == "-":
                side = "3p" if upstream else "5p"
            else:  # "+" (and treat unknown/"." as +)
                side = "5p" if upstream else "3p"
            rows.append(
                {"tx_id": tx_id, "side": side, "chrom": chrom,
                 "start": s, "end": e}
            )
        return pd.DataFrame(rows, columns=list(_UTR_STRUCT_COLS))

    def get_junctions(self, tx_id: str) -> list[str]:
        """All junction IDs used by a given transcript."""
        if tx_id not in self.transcripts.index:
            raise KeyError(f"{tx_id!r} not in transcripts.")
        idx = self.transcripts.index.get_loc(tx_id)
        col_indices = self.tx2junctions[idx].nonzero()[1]
        return list(self.junctions.index[col_indices])

    def txs_containing(self, junction_id: str) -> list[str]:
        """All transcript IDs that use a given junction."""
        if junction_id not in self.junctions.index:
            raise KeyError(f"{junction_id!r} not in junctions.")
        idx = self.junctions.index.get_loc(junction_id)
        row_indices = self.tx2junctions[:, idx].nonzero()[0]
        return list(self.transcripts.index[row_indices])

    def fingerprint(self) -> str:
        """Return a deterministic SHA256 hex digest of catalog state.

        The hash covers, in this order:

        - the genes / transcripts / exons / junctions / cds / utr /
          events tables (absent tables are explicitly marked);
        - per table, the index dtype, name, and values;
        - per table, structural columns first (in the order declared
          above), then any remaining columns sorted alphabetically;
        - the ``tx2junctions`` sparse matrix as shape + indices +
          indptr + data.

        The hash is stable across Python processes and pandas /
        scipy minor versions because we never feed pickled / native
        binary objects to the hasher — only canonical text + bytes
        derived from per-element Python values.
        """
        h = hashlib.sha256()
        h.update(b"lrdata-catalog:v1\n")

        tables: list[tuple[str, pd.DataFrame | None, tuple[str, ...]]] = [
            ("genes", self.genes, _GENE_STRUCT_COLS),
            ("transcripts", self.transcripts, _TX_STRUCT_COLS),
            ("exons", self.exons, _EXON_STRUCT_COLS),
            ("junctions", self.junctions, _JUNC_STRUCT_COLS),
            ("cds", self.cds, _CDS_STRUCT_COLS),
            ("utr", self.utr, _UTR_STRUCT_COLS),
            ("events", self.events, _EVENT_STRUCT_COLS),
        ]
        for name, df, struct_cols in tables:
            h.update(b"\n--TABLE:")
            h.update(name.encode())
            h.update(b"--\n")
            if df is None:
                h.update(b"absent\n")
                continue
            h.update(f"shape={df.shape[0]}x{df.shape[1]}\n".encode())
            _hash_index(h, df.index)
            present_struct = [c for c in struct_cols if c in df.columns]
            remaining = sorted(
                str(c) for c in df.columns if c not in struct_cols
            )
            for col in (*present_struct, *remaining):
                _hash_column(h, col, df[col])

        h.update(b"\n--TX2JUNCTIONS--\n")
        m = self.tx2junctions
        h.update(f"shape={m.shape[0]}x{m.shape[1]}\n".encode())
        h.update(m.indices.astype(np.int64, copy=False).tobytes())
        h.update(m.indptr.astype(np.int64, copy=False).tobytes())
        h.update(np.asarray(m.data, dtype=np.uint8).tobytes())

        return h.hexdigest()

    def copy(self) -> "TranscriptCatalog":
        """Return an independent deep copy.

        All seven DataFrames and the CSR matrix are deep-copied.
        """
        return type(self)(
            genes=self.genes.copy(deep=True),
            transcripts=self.transcripts.copy(deep=True),
            exons=self.exons.copy(deep=True),
            junctions=self.junctions.copy(deep=True),
            tx2junctions=self.tx2junctions.copy(),
            cds=None if self.cds is None else self.cds.copy(deep=True),
            utr=None if self.utr is None else self.utr.copy(deep=True),
            events=None if self.events is None else self.events.copy(deep=True),
        )

    def __repr__(self) -> str:
        lines = [
            "TranscriptCatalog: "
            f"{len(self.genes):,} genes, "
            f"{len(self.transcripts):,} transcripts, "
            f"{len(self.junctions):,} junctions",
        ]
        lines.append(f"  cds: {'present' if self.cds is not None else 'absent'}")
        lines.append(f"  utr: {'present' if self.utr is not None else 'absent'}")
        if self.events is None:
            lines.append("  events: absent")
        else:
            lines.append(f"  events: detected ({len(self.events):,})")
        return "\n".join(lines)


def _subtract_inclusive(
    a: list[tuple[int, int]],
    b: list[tuple[int, int]],
) -> list[tuple[int, int]]:
    """Interval set difference ``A ∖ B`` on 1-based **inclusive** intervals.

    Returns the sub-intervals of ``A`` not covered by any interval of
    ``B`` (the genomic-coordinate convention used throughout the catalog:
    ``start``/``end`` inclusive). This is the integer-coordinate analogue
    of ``GenomicRanges::setdiff`` used by ggtranscript ``add_utr``.
    """
    if not a:
        return []
    b_sorted = sorted((int(s), int(e)) for s, e in b)
    out: list[tuple[int, int]] = []
    for es, ee in sorted((int(s), int(e)) for s, e in a):
        cur = es
        for cs, ce in b_sorted:
            if ce < cur:
                continue
            if cs > ee:
                break
            if cs > cur:
                out.append((cur, min(cs - 1, ee)))
            cur = max(cur, ce + 1)
            if cur > ee:
                break
        if cur <= ee:
            out.append((cur, ee))
    return out


# Object-dtype columns whose inferred content is one of these are hashable
# directly by ``hash_pandas_object``; anything else object-typed (notably the
# ``events`` junction-*list* columns) must be canonicalized first.
_HASHABLE_OBJECT_KINDS = frozenset({"string", "empty", "boolean"})


def _hash_values(h: "hashlib._Hash", values: "pd.Series | pd.Index") -> None:
    """Feed a column/index's values into ``h`` via a vectorized row hash.

    ``pandas.util.hash_pandas_object`` returns one deterministic uint64
    per row in row order (C-implemented), so ``.tobytes()`` on that
    array is an order-preserving, dtype-aware digest of the whole column
    without a per-element Python loop. The value dtype is folded into the
    header by the callers, and ``hash_pandas_object`` itself hashes
    numeric vs string content differently, so ``999`` (int) and ``999.0``
    (float) never collide.

    Dispatch is explicit, not exception-driven: a column is routed to the
    per-element canonicalizer (``_canon``) only when it is object-dtype
    *and* its inferred content is not directly hashable — i.e. it holds
    lists/tuples or mixed types (the ``events`` ``inclusion_junctions`` /
    ``exclusion_junctions`` columns). Every other column takes the fast
    path. There is deliberately no ``try/except`` around the fast path:
    if ``hash_pandas_object`` ever fails on a column routed here, that is
    a genuine unexpected condition and the error must surface, not be
    silently absorbed into the canonicalized path.
    """
    s = values if isinstance(values, pd.Series) else values.to_series()
    if s.dtype == object and pd.api.types.infer_dtype(
        s, skipna=False
    ) not in _HASHABLE_OBJECT_KINDS:
        s = s.map(_canon)
    codes = pd.util.hash_pandas_object(s, index=False).to_numpy()
    h.update(codes.astype(np.uint64, copy=False).tobytes())


def _hash_index(h: "hashlib._Hash", index: pd.Index) -> None:
    h.update(b"INDEX:name=")
    h.update(str(index.name).encode())
    h.update(b" dtype=")
    h.update(str(index.dtype).encode())
    h.update(b"\n")
    _hash_values(h, index)


def _hash_column(h: "hashlib._Hash", name: str, series: pd.Series) -> None:
    h.update(b"COL:")
    h.update(str(name).encode())
    h.update(b" dtype=")
    h.update(str(series.dtype).encode())
    h.update(b"\n")
    _hash_values(h, series)


def _canon(v) -> str:
    """Canonical string for one object-column element (list-column fallback).

    Distinguishes ``None`` / ``NaN`` / list-or-tuple / plain scalar so
    that, e.g., ``None`` and the string ``"None"`` do not collide. Only
    used for object columns whose elements are not natively hashable by
    ``hash_pandas_object`` (the event junction-list columns).
    """
    if v is None:
        return "\x00N"
    if isinstance(v, float) and v != v:
        return "\x00NAN"
    if isinstance(v, (list, tuple)):
        return "\x00L" + json.dumps(list(v), sort_keys=False, default=str)
    return "\x00S" + str(v)


def merge_catalogs(catalogs: "list[TranscriptCatalog]") -> "TranscriptCatalog":
    """Union structural catalogs by feature id.

    Returns a new catalog whose tables are the union of the inputs', keyed
    by feature id (``gene_id`` / ``tx_id`` / ``junction_id``). A feature id
    shared by more than one input must denote the same **locus**
    (``chrom``/``start``/``end``/``strand`` — plus ``gene_id`` for
    transcripts); annotation and derived columns take the first input's
    value. ``tx2junctions`` is rebuilt over the merged transcript / junction
    axes. Detected ``events`` are dropped (re-run :meth:`detect_events` on
    the result).

    This is the reconciliation step behind :func:`lrdata.concat`. It does
    **not** normalise id conventions: inputs whose ids differ only in
    representation (e.g. Ensembl version suffixes ``ENSMUST…``. vs
    ``ENSMUST….1``) are treated as *disjoint* feature sets — harmonise ids
    upstream first. When the inputs share no transcript id at all a warning
    is emitted, since that usually signals such a mismatch.

    Raises
    ------
    ValueError
        Empty input, or a shared feature id denotes a different locus in
        two inputs.
    """
    cats = list(catalogs)
    if not cats:
        raise ValueError("merge_catalogs: no catalogs to merge.")
    if len(cats) == 1:
        return cats[0].copy()

    genes = _union_indexed(cats, "genes", ("chrom", "start", "end", "strand"))
    transcripts = _union_indexed(
        cats, "transcripts", ("gene_id", "chrom", "start", "end", "strand"),
    )
    junctions = _union_indexed(
        cats, "junctions", ("chrom", "start", "end", "strand"),
    )
    exons = _union_children(cats, "exons")
    cds = _union_children(cats, "cds")
    utr = _union_children(cats, "utr")
    tx2junctions = _rebuild_tx2junctions(
        cats, transcripts.index, junctions.index,
    )
    _warn_if_no_shared_transcripts(cats)
    return TranscriptCatalog(
        genes=genes,
        transcripts=transcripts,
        exons=exons,
        junctions=junctions,
        tx2junctions=tx2junctions,
        cds=cds,
        utr=utr,
    )


def _union_indexed(
    catalogs: "list[TranscriptCatalog]",
    attr: str,
    locus_cols: tuple[str, ...],
) -> pd.DataFrame:
    """Union same-indexed catalog tables; the first input wins per id.

    A feature id shared across inputs must agree on ``locus_cols`` (its
    genomic identity); every other column takes the first input's value.
    """
    combined = pd.concat([getattr(c, attr) for c in catalogs])
    dup = combined[combined.index.duplicated(keep=False)]
    if len(dup):
        cols = [c for c in locus_cols if c in dup.columns]
        sig = dup[cols].astype(str).agg("|".join, axis=1)
        counts = sig.groupby(level=0).nunique()
        bad = counts[counts > 1]
        if len(bad):
            ids = list(bad.index[:3])
            raise ValueError(
                f"merge_catalogs: {attr} id(s) {ids!r} denote different loci "
                f"across inputs (compared on {cols}); the same id must map to "
                f"the same locus. Harmonise the source annotations before "
                f"concatenating."
            )
    return combined[~combined.index.duplicated(keep="first")]


def _union_children(
    catalogs: "list[TranscriptCatalog]", attr: str,
) -> pd.DataFrame | None:
    """Union long-form child tables (exons / cds / utr) by ``tx_id``, first-wins."""
    seen: set = set()
    parts: list[pd.DataFrame] = []
    for c in catalogs:
        df = getattr(c, attr)
        if df is None:
            continue
        fresh = df[~df["tx_id"].isin(seen)]
        if len(fresh):
            parts.append(fresh)
        seen |= set(df["tx_id"])
    if not parts:
        return None
    return pd.concat(parts, ignore_index=True)


def _rebuild_tx2junctions(
    catalogs: "list[TranscriptCatalog]",
    tx_index: pd.Index,
    junc_index: pd.Index,
) -> sp.csr_matrix:
    """Rebuild the tx×junction incidence over the merged axes (first-wins per tx)."""
    tpos = {t: i for i, t in enumerate(tx_index)}
    jpos = {j: i for i, j in enumerate(junc_index)}
    seen: set = set()
    rows: list[np.ndarray] = []
    cols: list[np.ndarray] = []
    for c in catalogs:
        tx_ids = c.transcripts.index
        fresh = np.fromiter(
            (t not in seen for t in tx_ids), dtype=bool, count=len(tx_ids),
        )
        seen.update(tx_ids)
        if not fresh.any():
            continue
        idx = np.flatnonzero(fresh)
        sub = c.tx2junctions.tocsr()[idx].tocoo()
        row_map = np.fromiter(
            (tpos[t] for t in tx_ids[idx]), dtype=np.int64, count=len(idx),
        )
        col_map = np.fromiter(
            (jpos[j] for j in c.junctions.index),
            dtype=np.int64, count=len(c.junctions.index),
        )
        rows.append(row_map[sub.row])
        cols.append(col_map[sub.col])
    r = np.concatenate(rows) if rows else np.empty(0, dtype=np.int64)
    k = np.concatenate(cols) if cols else np.empty(0, dtype=np.int64)
    return sp.csr_matrix(
        (np.ones(len(r), dtype=bool), (r, k)),
        shape=(len(tx_index), len(junc_index)),
    )


def _warn_if_no_shared_transcripts(
    catalogs: "list[TranscriptCatalog]",
) -> None:
    """Warn when inputs share no transcript id (often an id-convention mismatch)."""
    if len(catalogs) < 2:
        return
    sets = [set(c.transcripts.index) for c in catalogs]
    total = sum(len(s) for s in sets)
    if total and len(set().union(*sets)) == total:
        warnings.warn(
            "merge_catalogs: the input catalogs share no transcript ids. If "
            "these are the same annotation, verify the ids use a consistent "
            "convention (e.g. strip Ensembl version suffixes) before "
            "concatenating.",
            stacklevel=2,
        )
