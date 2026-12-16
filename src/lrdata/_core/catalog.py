"""Structural transcript, gene, exon, and junction catalog."""

from __future__ import annotations

import warnings
from collections.abc import Callable, Iterable, Mapping
from pathlib import Path
from typing import Any, Literal

import numpy as np
import pandas as pd
import scipy.sparse as sp

from ._tables import (
    _CDS_SCHEMA,
    _EXON_SCHEMA,
    _TUPLE_COLS,
    _UTR_SCHEMA,
    _empty_df,
    _group_intervals,
    _junction_ids_by_coords,
    _normalize_tuple_cols,
)
from .events import EVENT_TYPES

_LOCUS_COLS: tuple[str, ...] = ("chrom", "start", "end", "strand")
_TX_LOCUS_COLS: tuple[str, ...] = ("gene_id",) + _LOCUS_COLS
_VALID_UTR_SIDES: frozenset[str] = frozenset({"5p", "3p"})


_PANDAS_MAJOR = int(pd.__version__.split(".", 1)[0])


def _col_token(s: pd.Series) -> tuple[Any, ...] | None:
    """Immutable identity token for *s*'s backing buffer, or ``None`` if unsupported."""
    v = s._values
    if isinstance(v, np.ndarray):
        a = v
    elif isinstance(v, pd.arrays.StringArray):
        a = v._ndarray
    elif hasattr(v, "_pa_array"):
        return ("arrow", id(v._pa_array), len(v), s.dtype)
    else:
        return None
    return (a.__array_interface__["data"][0], a.shape, a.strides, a.dtype)


class _RowIndex:
    """Lazy O(result) row-position index for a single DataFrame key column.

    Invalidated explicitly by the owning table's property setter and
    automatically on DataFrame-level writes (``.loc``, ``.iloc``, ``.at``,
    column assignment, and ``inplace`` methods such as ``sort_values``):

    - Under ``copy_on_write=False`` (legacy pandas 2): pandas caches
      ``df[col]`` and clears that cache on DataFrame writes, so checking
      ``s is self._series_ref`` with the buffer token invalidates on
      DataFrame mutations. Mutating a key column through an extracted
      ``Series`` or raw ``ndarray`` (deprecated chained assignment) bypasses
      the DataFrame and is unsupported.
    - Under ``copy_on_write=True`` (pandas 3 default): pinning the zero-copy
      Series view ``self._series_ref`` forces pandas CoW to allocate a fresh
      backing buffer on any DataFrame write to *col* (preventing address
      reuse), so comparing ``_col_token(s)`` invalidates while keeping reads
      cached.
    """

    __slots__ = (
        "_df_ref",
        "_series_ref",
        "_buf_token",
        "_cow",
        "_n",
        "_order",
        "_starts",
        "_slot",
    )

    def __init__(self) -> None:
        self._df_ref: pd.DataFrame | None = None
        self._series_ref: pd.Series | None = None
        self._buf_token: tuple[Any, ...] | None = None
        self._cow: bool = False
        self._n: int = -1
        self._order: np.ndarray = np.empty(0, dtype=np.int32)
        self._starts: np.ndarray = np.zeros(1, dtype=np.int32)
        self._slot: dict[Any, int] = {}

    def invalidate(self) -> None:
        self._df_ref = None
        self._series_ref = None
        self._buf_token = None
        self._n = -1

    def _ensure(self, df: pd.DataFrame, col: str) -> None:
        n = len(df)
        if n == 0:
            if df is self._df_ref and self._n == 0:
                return
            self._df_ref = df
            self._series_ref = None
            self._buf_token = None
            self._n = 0
            self._order = np.empty(0, dtype=np.int32)
            self._starts = np.zeros(1, dtype=np.int32)
            self._slot = {}
            return

        s = df[col]
        tok = _col_token(s)
        cow = _PANDAS_MAJOR >= 3 or getattr(pd.options.mode, "copy_on_write", True) is True
        if (
            df is self._df_ref
            and n == self._n
            and tok is not None
            and tok == self._buf_token
            and cow == self._cow
            and (cow or s is self._series_ref)
        ):
            return

        codes, uniques = pd.factorize(s._values, sort=False)
        valid = codes >= 0
        if not valid.all():
            pos_valid = np.flatnonzero(valid).astype(np.int32)
            codes_v = codes[valid]
            order = pos_valid[np.argsort(codes_v, kind="mergesort")]
        else:
            codes_v = codes
            order = (
                np.arange(n, dtype=np.int32)
                if n <= 1 or (codes[1:] >= codes[:-1]).all()
                else np.argsort(codes, kind="mergesort").astype(np.int32)
            )
        counts = np.bincount(codes_v, minlength=len(uniques))
        starts = np.empty(len(uniques) + 1, dtype=np.int32)
        starts[0] = 0
        np.cumsum(counts, out=starts[1:])
        self._df_ref = df
        self._series_ref = s
        self._buf_token = tok
        self._cow = cow
        self._n = n
        self._order = order
        self._starts = starts
        self._slot = {k: i for i, k in enumerate(uniques)}

    def rows(self, df: pd.DataFrame, col: str, key: str) -> np.ndarray:
        self._ensure(df, col)
        i = self._slot.get(key)
        if i is None:
            return np.empty(0, dtype=np.int32)
        return self._order[self._starts[i] : self._starts[i + 1]]

    def rows_many(self, df: pd.DataFrame, col: str, keys: Iterable[str]) -> np.ndarray:
        self._ensure(df, col)
        slices = []
        for k in keys:
            i = self._slot.get(k)
            if i is not None:
                slices.append(self._order[self._starts[i] : self._starts[i + 1]])
        if not slices:
            return np.empty(0, dtype=np.int32)
        return slices[0] if len(slices) == 1 else np.concatenate(slices)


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
        _validate: bool = True,
    ) -> None:
        self._tx2j_csc: sp.csc_matrix | None = None
        self._exon_idx = _RowIndex()
        self._cds_idx = _RowIndex()
        self._utr_idx = _RowIndex()
        self._tx_gene_idx = _RowIndex()

        if not sp.issparse(tx2junctions):
            raise TypeError(
                "tx2junctions must be a scipy.sparse matrix, got "
                f"{type(tx2junctions).__name__}."
            )
        self._genes = genes
        self._transcripts = transcripts
        self._exons = exons
        self._junctions = _normalize_tuple_cols(junctions, _TUPLE_COLS["junctions"])
        self._tx2junctions = (
            tx2junctions if isinstance(tx2junctions, sp.csr_matrix)
            else sp.csr_matrix(tx2junctions)
        )
        self._cds = cds
        self._utr = utr
        self._events = (
            None if events is None
            else _normalize_tuple_cols(events, _TUPLE_COLS["events"])
        )
        if _validate:
            self._validate()

    @property
    def genes(self) -> pd.DataFrame:
        return self._genes

    @genes.setter
    def genes(self, value: pd.DataFrame) -> None:
        self._check_df("genes", value)
        self._check_unique_index("genes", value)
        self._validate_gene_fk("transcripts", self._transcripts, value.index)
        if self._events is not None and len(self._events):
            self._validate_gene_fk("events", self._events, value.index)
        self._genes = value

    @property
    def transcripts(self) -> pd.DataFrame:
        return self._transcripts

    @transcripts.setter
    def transcripts(self, value: pd.DataFrame) -> None:
        self._check_df("transcripts", value)
        self._check_unique_index("transcripts", value)
        if len(value) != self._tx2junctions.shape[0]:
            raise ValueError(
                f"transcripts length ({len(value)}) does not match "
                f"tx2junctions rows ({self._tx2junctions.shape[0]})."
            )
        if "gene_id" not in value.columns:
            raise ValueError("transcripts must have a 'gene_id' column.")
        self._validate_gene_fk("transcripts", value, self._genes.index)
        self._validate_tx_fk("exons", self._exons, tx_index=value.index)
        self._validate_tx_fk("cds", self._cds, tx_index=value.index)
        self._validate_tx_fk("utr", self._utr, tx_index=value.index)
        self._transcripts = value
        self._tx_gene_idx.invalidate()

    @property
    def exons(self) -> pd.DataFrame:
        return self._exons

    @exons.setter
    def exons(self, value: pd.DataFrame) -> None:
        self._check_df("exons", value)
        self._validate_tx_fk("exons", value)
        self._exons = value
        self._exon_idx.invalidate()

    @property
    def junctions(self) -> pd.DataFrame:
        return self._junctions

    @junctions.setter
    def junctions(self, value: pd.DataFrame) -> None:
        self._check_df("junctions", value)
        self._check_unique_index("junctions", value)
        if len(value) != self._tx2junctions.shape[1]:
            raise ValueError(
                f"junctions length ({len(value)}) does not match "
                f"tx2junctions columns ({self._tx2junctions.shape[1]})."
            )
        self._junctions = _normalize_tuple_cols(value, _TUPLE_COLS["junctions"])

    @property
    def cds(self) -> pd.DataFrame | None:
        return self._cds

    @cds.setter
    def cds(self, value: pd.DataFrame | None) -> None:
        if value is None:
            self._cds = None
            self._cds_idx.invalidate()
            return
        self._check_df("cds", value)
        self._validate_tx_fk("cds", value)
        self._cds = value
        self._cds_idx.invalidate()

    @property
    def utr(self) -> pd.DataFrame | None:
        return self._utr

    @utr.setter
    def utr(self, value: pd.DataFrame | None) -> None:
        if value is None:
            self._utr = None
            self._utr_idx.invalidate()
            return
        self._check_df("utr", value)
        self._validate_tx_fk("utr", value)
        self._validate_utr_sides(value)
        self._utr = value
        self._utr_idx.invalidate()

    @property
    def events(self) -> pd.DataFrame | None:
        return self._events

    @events.setter
    def events(self, value: pd.DataFrame | None) -> None:
        if value is None:
            self._events = None
            return
        self._check_df("events", value)
        self._validate_events(value)
        self._events = _normalize_tuple_cols(value, _TUPLE_COLS["events"])

    @property
    def tx2junctions(self) -> sp.csr_matrix:
        return self._tx2junctions

    @tx2junctions.setter
    def tx2junctions(self, value: sp.spmatrix | sp.sparray) -> None:
        if not sp.issparse(value):
            raise TypeError(
                "tx2junctions must be a scipy.sparse matrix, got "
                f"{type(value).__name__}."
            )
        expected = (len(self._transcripts), len(self._junctions))
        if value.shape != expected:
            raise ValueError(
                f"tx2junctions shape {value.shape} does not match "
                f"(n_transcripts={expected[0]}, n_junctions={expected[1]})."
            )
        if not isinstance(value, sp.csr_matrix):
            value = sp.csr_matrix(value)
        self._tx2junctions = value
        self._tx2j_csc = None

    @staticmethod
    def _check_df(name: str, value: Any) -> None:
        if not isinstance(value, pd.DataFrame):
            raise TypeError(
                f"{name} must be a pandas DataFrame, got {type(value).__name__}."
            )

    @staticmethod
    def _check_unique_index(name: str, df: pd.DataFrame) -> None:
        if not df.index.is_unique:
            dups = list(df.index[df.index.duplicated()].unique()[:3])
            raise ValueError(
                f"{name}.index must be unique (duplicate id(s): {dups!r})."
            )

    @staticmethod
    def _validate_gene_fk(
        tbl_name: str, tbl: pd.DataFrame, gene_index: pd.Index,
    ) -> None:
        if not len(tbl):
            return
        gids = tbl["gene_id"]
        if gids.isna().any() or (gids.astype(str) == "").any():
            raise ValueError(f"{tbl_name}['gene_id'] contains missing or blank gene IDs.")
        uniq_g = pd.Index(pd.unique(gids))
        bad_g = uniq_g[~uniq_g.isin(gene_index)]
        if len(bad_g):
            sample = sorted(bad_g, key=str)[:3]
            raise ValueError(
                f"{len(bad_g)} gene_id(s) in {tbl_name} not present in "
                f"genes table (e.g. {sample!r})."
            )

    def _validate_tx_fk(
        self,
        tbl_name: str,
        tbl: pd.DataFrame | None,
        *,
        tx_index: pd.Index | None = None,
    ) -> None:
        if tbl is None or not len(tbl):
            return
        if "tx_id" not in tbl.columns:
            raise ValueError(f"{tbl_name} must have a 'tx_id' column.")
        tids = tbl["tx_id"]
        if tids.isna().any() or (tids.astype(str) == "").any():
            raise ValueError(f"{tbl_name}['tx_id'] contains missing or blank transcript IDs.")
        ref = self._transcripts.index if tx_index is None else tx_index
        uniq = pd.Index(pd.unique(tids))
        bad = uniq[~uniq.isin(ref)]
        if len(bad):
            sample = sorted(bad, key=str)[:3]
            raise ValueError(
                f"{len(bad)} tx_id(s) in {tbl_name} not present in "
                f"transcripts table (e.g. {sample!r})."
            )

    @staticmethod
    def _validate_utr_sides(utr: pd.DataFrame | None) -> None:
        if utr is not None and len(utr) and "side" in utr.columns:
            sides = set(pd.unique(utr["side"].dropna()))
            invalid = sides - _VALID_UTR_SIDES
            if invalid:
                raise ValueError(
                    f"utr['side'] contains invalid value(s) {sorted(invalid, key=str)!r}; "
                    f"expected '5p' or '3p'."
                )

    def _validate_events(self, events: pd.DataFrame) -> None:
        self._check_unique_index("events", events)
        if not len(events):
            return
        missing_cols = [c for c in ("event_type", "gene_id") if c not in events.columns]
        if missing_cols:
            raise ValueError(
                f"events is missing required column(s) {missing_cols!r}."
            )
        self._validate_gene_fk("events", events, self._genes.index)

    def _validate(self) -> None:
        for name, df in (
            ("genes", self._genes),
            ("transcripts", self._transcripts),
            ("junctions", self._junctions),
        ):
            self._check_df(name, df)
            self._check_unique_index(name, df)
        self._check_df("exons", self._exons)
        if self._cds is not None:
            self._check_df("cds", self._cds)
        if self._utr is not None:
            self._check_df("utr", self._utr)
        if self._events is not None:
            self._check_df("events", self._events)
            self._validate_events(self._events)

        n_tx = len(self._transcripts)
        n_jc = len(self._junctions)
        if self._tx2junctions.shape != (n_tx, n_jc):
            raise ValueError(
                f"tx2junctions shape {self._tx2junctions.shape} does not "
                f"match (n_transcripts={n_tx}, n_junctions={n_jc})."
            )

        if "gene_id" not in self._transcripts.columns:
            raise ValueError("transcripts must have a 'gene_id' column.")
        self._validate_gene_fk("transcripts", self._transcripts, self._genes.index)

        self._validate_tx_fk("exons", self._exons)
        self._validate_tx_fk("cds", self._cds)
        self._validate_tx_fk("utr", self._utr)
        self._validate_utr_sides(self._utr)

    @classmethod
    def from_gtf(cls, path: str | Path) -> "TranscriptCatalog":
        """Build a catalog from a GTF / GFF3 file (gzipped accepted)."""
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
            _validate=False,
        )

    def detect_events(
        self,
        types: Iterable[str] = EVENT_TYPES,
        *,
        min_transcripts_per_gene: int = 2,
        include_transcripts: bool = False,
    ) -> pd.DataFrame:
        """Detect local splicing events (SUPPA2 definitions) and store on :attr:`events`."""
        from .events import detect_events as _detect

        self._events = _detect(
            self.transcripts,
            self.exons,
            self.junctions,
            types=types,
            min_transcripts_per_gene=min_transcripts_per_gene,
            include_transcripts=include_transcripts,
        )
        return self._events

    def build_splice_graph(self, gene_id: str, *, include_termini: bool = True):
        """Build one gene's splicing graph and find its ASTALAVISTA bubbles."""
        from .splice_graph import build_splice_graph as _impl

        return _impl(self, gene_id, include_termini=include_termini)

    def get_exons(self, tx_id: str) -> pd.DataFrame:
        """All exons of a given transcript, ordered by ``exon_number``."""
        if tx_id not in self.transcripts.index:
            raise KeyError(f"{tx_id!r} not in transcripts.")
        rows = self._exon_idx.rows(self.exons, "tx_id", tx_id)
        out = self.exons.iloc[rows]
        if "exon_number" in out.columns and len(out) > 1:
            nums = out["exon_number"].to_numpy()
            if (nums[1:] < nums[:-1]).any():
                out = out.sort_values("exon_number")
        return out

    def get_cds(self, tx_id: str) -> pd.DataFrame:
        """CDS regions of a transcript (typed empty DataFrame if absent)."""
        if tx_id not in self.transcripts.index:
            raise KeyError(f"{tx_id!r} not in transcripts.")
        if self._cds is None:
            return _empty_df(_CDS_SCHEMA)
        rows = self._cds_idx.rows(self._cds, "tx_id", tx_id)
        return self._cds.iloc[rows] if len(rows) else _empty_df(_CDS_SCHEMA)

    def get_utr(
        self,
        tx_id: str,
        side: Literal["5p", "3p"] | None = None,
    ) -> pd.DataFrame:
        """UTR regions of a transcript, optionally filtered by ``side``."""
        if tx_id not in self.transcripts.index:
            raise KeyError(f"{tx_id!r} not in transcripts.")
        return self.utrs_of([tx_id], side=side)

    def utrs_of(
        self,
        tx_ids: Iterable[str],
        side: Literal["5p", "3p"] | None = None,
    ) -> pd.DataFrame:
        """UTR rows for several transcripts in one pass (explicit or derived)."""
        if side is not None and side not in _VALID_UTR_SIDES:
            raise ValueError(f"utrs_of: side must be '5p', '3p', or None, got {side!r}.")
        ids = list(dict.fromkeys(tx_ids))
        missing = [t for t in ids if t not in self.transcripts.index]
        if missing:
            raise KeyError(
                f"{len(missing)} tx_id(s) not in transcripts (e.g. {sorted(missing)[:3]!r})."
            )
        if not ids:
            return _empty_df(_UTR_SCHEMA)
        if self._utr is not None:
            rows = self._utr_idx.rows_many(self._utr, "tx_id", ids)
            if not len(rows):
                return _empty_df(_UTR_SCHEMA)
            out = self._utr.iloc[rows]
            if side is not None:
                out = out[out["side"] == side]
            return out if len(out) else _empty_df(_UTR_SCHEMA)
        if self._cds is None or not len(self._cds):
            return _empty_df(_UTR_SCHEMA)

        cds_rows = self._cds_idx.rows_many(self._cds, "tx_id", ids)
        if not len(cds_rows):
            return _empty_df(_UTR_SCHEMA)
        cds_sub = self._cds.iloc[cds_rows]
        coding_ids = list(dict.fromkeys(cds_sub["tx_id"].to_numpy()))
        ex_rows = self._exon_idx.rows_many(self.exons, "tx_id", coding_ids)
        ex_sub = self.exons.iloc[ex_rows]
        ex_groups = _group_intervals(ex_sub)
        cds_groups = _group_intervals(cds_sub)
        has_chrom = "chrom" in self.transcripts.columns

        out_tx: list[str] = []
        out_side: list[str] = []
        out_chrom: list[str] = []
        out_start: list[int] = []
        out_end: list[int] = []

        for tid in coding_ids:
            exon_iv = ex_groups.get(tid)
            cds_iv = cds_groups.get(tid)
            if not exon_iv or not cds_iv:
                continue
            chrom = str(self.transcripts.at[tid, "chrom"]) if has_chrom else ""
            strand = str(self.transcripts.at[tid, "strand"])
            for s, e, u_side in _derive_utr_intervals(tid, exon_iv, cds_iv, strand):
                if side is not None and u_side != side:
                    continue
                out_tx.append(tid)
                out_side.append(u_side)
                out_chrom.append(chrom)
                out_start.append(s)
                out_end.append(e)

        if not out_tx:
            return _empty_df(_UTR_SCHEMA)
        return pd.DataFrame({
            "tx_id": out_tx,
            "side": out_side,
            "chrom": out_chrom,
            "start": np.asarray(out_start, dtype=np.int64),
            "end": np.asarray(out_end, dtype=np.int64),
        })

    def get_junctions(self, tx_id: str) -> list[str]:
        """All junction IDs used by a given transcript (O(degree))."""
        if tx_id not in self.transcripts.index:
            raise KeyError(f"{tx_id!r} not in transcripts.")
        idx = self.transcripts.index.get_loc(tx_id)
        m = self._tx2junctions
        p0, p1 = int(m.indptr[idx]), int(m.indptr[idx + 1])
        cols = m.indices[p0:p1]
        data = m.data[p0:p1]
        if not np.all(data):
            cols = cols[data.astype(bool)]
        return list(self.junctions.index[cols])

    def txs_containing(self, junction_id: str) -> list[str]:
        """All transcript IDs that use a given junction (O(degree) via lazy CSC)."""
        if junction_id not in self.junctions.index:
            raise KeyError(f"{junction_id!r} not in junctions.")
        idx = self.junctions.index.get_loc(junction_id)
        if self._tx2j_csc is None:
            self._tx2j_csc = self._tx2junctions.tocsc()
        csc = self._tx2j_csc
        p0, p1 = int(csc.indptr[idx]), int(csc.indptr[idx + 1])
        rows = csc.indices[p0:p1]
        data = csc.data[p0:p1]
        if not np.all(data):
            rows = rows[data.astype(bool)]
        return list(self.transcripts.index[rows])

    def transcripts_of_gene(self, gene_id: str) -> list[str]:
        """All transcript IDs of a gene, in transcripts-table order."""
        if gene_id not in self.genes.index:
            raise KeyError(f"{gene_id!r} not in genes.")
        rows = self._tx_gene_idx.rows(self.transcripts, "gene_id", gene_id)
        return list(self.transcripts.index[rows])

    def exons_of(self, tx_ids: Iterable[str]) -> pd.DataFrame:
        """Exon rows for several transcripts in one pass, ordered by ``tx_id``, ``exon_number``."""
        ids = list(dict.fromkeys(tx_ids))
        missing = [t for t in ids if t not in self.transcripts.index]
        if missing:
            raise KeyError(
                f"{len(missing)} tx_id(s) not in transcripts (e.g. {sorted(missing)[:3]!r})."
            )
        if not ids:
            return _empty_df(_EXON_SCHEMA)
        rows = self._exon_idx.rows_many(self.exons, "tx_id", ids)
        out = self.exons.iloc[rows]
        sort_cols = [c for c in ("tx_id", "exon_number") if c in out.columns]
        if len(out) > 1 and sort_cols:
            out = out.sort_values(sort_cols, kind="stable")
        return out

    def junction_ids_by_coords(self) -> dict[tuple[str, int, int, str], str]:
        """``(chrom, start, end, strand) -> junction_id`` reverse index."""
        return _junction_ids_by_coords(self.junctions)

    def annotate_genes(self, columns: pd.DataFrame) -> None:
        """Attach annotation columns to :attr:`genes`, aligned by ``gene_id``."""
        self._annotate(self.genes, columns, _LOCUS_COLS, "genes")

    def annotate_transcripts(self, columns: pd.DataFrame) -> None:
        """Attach annotation columns to :attr:`transcripts`, aligned by ``tx_id``."""
        self._annotate(self.transcripts, columns, _TX_LOCUS_COLS, "transcripts")

    def annotate_junctions(self, columns: pd.DataFrame) -> None:
        """Attach annotation columns to :attr:`junctions`, aligned by ``junction_id``."""
        self._annotate(self.junctions, columns, _LOCUS_COLS, "junctions")

    @staticmethod
    def _annotate(
        table: pd.DataFrame,
        columns: pd.DataFrame,
        locus_cols: tuple[str, ...],
        what: str,
    ) -> None:
        if not columns.index.is_unique:
            raise ValueError(f"annotate_{what}: columns.index must be unique.")
        if not columns.columns.is_unique:
            raise ValueError(f"annotate_{what}: column names must be unique.")
        bad = [c for c in columns.columns if c in locus_cols]
        if bad:
            raise ValueError(
                f"annotate_{what}: column(s) {bad!r} define the {what} "
                f"locus and cannot be overwritten through the annotation API."
            )
        unknown = columns.index.difference(table.index)
        if len(unknown):
            raise ValueError(
                f"annotate_{what}: {len(unknown)} id(s) not in {what} "
                f"(e.g. {list(unknown[:3])!r})."
            )
        for col in columns.columns:
            table[col] = columns[col].reindex(table.index)

    def subset(
        self,
        *,
        gene_ids: Iterable[str] | None = None,
        tx_ids: Iterable[str] | None = None,
    ) -> "TranscriptCatalog":
        """Return a relationally consistent sub-catalog.

        Provide ``gene_ids`` and/or ``tx_ids``; retained junctions are derived
        from the retained transcripts. ``events`` are preserved (filtered to
        retained genes) only when subsetting by ``gene_ids`` alone, since
        dropping individual transcripts within a gene invalidates isoform-level
        events (e.g., RI).
        """
        if gene_ids is None and tx_ids is None:
            raise ValueError("subset: pass at least one of gene_ids or tx_ids.")

        tx_mask = np.ones(len(self.transcripts), dtype=bool)
        g_set: set[str] | None = None
        if gene_ids is not None:
            g_list = list(gene_ids)
            missing_g = [g for g in g_list if g not in self.genes.index]
            if missing_g:
                raise KeyError(
                    f"subset: {len(missing_g)} gene_id(s) not in genes (e.g. {sorted(set(missing_g))[:3]!r})."
                )
            g_set = set(g_list)
            tx_mask &= self.transcripts["gene_id"].isin(g_set).to_numpy()
        if tx_ids is not None:
            t_list = list(tx_ids)
            missing_t = [t for t in t_list if t not in self.transcripts.index]
            if missing_t:
                raise KeyError(
                    f"subset: {len(missing_t)} tx_id(s) not in transcripts (e.g. {sorted(set(missing_t))[:3]!r})."
                )
            tx_mask &= self.transcripts.index.isin(set(t_list))

        kept_tx = self.transcripts.loc[tx_mask].copy()
        kept_tx_idx = kept_tx.index

        if g_set is not None and tx_ids is None:
            kept_genes = self.genes.loc[self.genes.index.isin(g_set)].copy()
        else:
            ref_genes = set(kept_tx["gene_id"].to_numpy())
            if g_set is not None:
                ref_genes &= g_set
            kept_genes = self.genes.loc[self.genes.index.isin(ref_genes)].copy()

        sub_tx2j = self._tx2junctions[np.flatnonzero(tx_mask)]
        j_mask = np.asarray(sub_tx2j.getnnz(axis=0)) > 0

        kept_junc = self.junctions.loc[j_mask].copy()
        if len(kept_junc) and "gene_ids_all" in kept_junc.columns:
            g_keep_set = set(kept_genes.index)
            new_all = [
                tuple(g for g in tup if g in g_keep_set)
                for tup in kept_junc["gene_ids_all"].to_numpy()
            ]
            kept_junc["gene_ids_all"] = new_all
            if "gene_id" in kept_junc.columns:
                orig_gid = kept_junc["gene_id"].to_numpy()
                kept_junc["gene_id"] = [
                    t[0] if t else (orig_gid[i] if orig_gid[i] in g_keep_set else "")
                    for i, t in enumerate(new_all)
                ]
        sub_tx2j = sub_tx2j[:, np.flatnonzero(j_mask)].tocsr()
        sub_tx2j.eliminate_zeros()

        kept_exons = self.exons.iloc[
            self._exon_idx.rows_many(self.exons, "tx_id", kept_tx_idx)
        ].reset_index(drop=True)
        kept_cds = (
            None if self._cds is None
            else self._cds.iloc[
                self._cds_idx.rows_many(self._cds, "tx_id", kept_tx_idx)
            ].reset_index(drop=True)
        )
        kept_utr = (
            None if self._utr is None
            else self._utr.iloc[
                self._utr_idx.rows_many(self._utr, "tx_id", kept_tx_idx)
            ].reset_index(drop=True)
        )

        kept_events: pd.DataFrame | None = None
        if self._events is not None and tx_ids is None:
            g_keep = set(kept_genes.index)
            kept_events = self._events[self._events["gene_id"].isin(g_keep)].copy()

        return type(self)(
            genes=kept_genes,
            transcripts=kept_tx,
            exons=kept_exons,
            junctions=kept_junc,
            tx2junctions=sub_tx2j,
            cds=kept_cds,
            utr=kept_utr,
            events=kept_events,
        )

    def rename_ids(
        self,
        *,
        gene_map: Mapping[str, str] | Callable[[str], str] | None = None,
        tx_map: Mapping[str, str] | Callable[[str], str] | None = None,
    ) -> "TranscriptCatalog":
        """Return a new catalog with ``gene_id`` and/or ``tx_id`` remapped consistently
        across every table, foreign key, ``gene_ids_all``, and ``events.index``."""
        g_fn = _make_mapper(gene_map)
        t_fn = _make_mapper(tx_map)

        genes = self.genes.copy()
        transcripts = self.transcripts.copy()
        exons = self.exons.copy()
        junctions = self.junctions.copy()
        cds = None if self._cds is None else self._cds.copy()
        utr = None if self._utr is None else self._utr.copy()
        events = None if self._events is None else self._events.copy()

        if g_fn is not None:
            new_g_idx = pd.Index([g_fn(str(x)) for x in genes.index], name=genes.index.name)
            if not new_g_idx.is_unique:
                dups = list(new_g_idx[new_g_idx.duplicated()].unique()[:3])
                raise ValueError(
                    f"rename_ids: gene_map produces duplicate gene_id(s) (e.g. {dups!r})."
                )
            genes.index = new_g_idx
            transcripts["gene_id"] = _remap_series(transcripts["gene_id"], g_fn)
            if "gene_id" in junctions.columns:
                junctions["gene_id"] = _remap_series(junctions["gene_id"], g_fn)
            if "gene_ids_all" in junctions.columns:
                junctions["gene_ids_all"] = [
                    tuple(dict.fromkeys(g_fn(str(g)) for g in tup))
                    for tup in junctions["gene_ids_all"].to_numpy()
                ]
            if events is not None and len(events):
                if "gene_id" in events.columns:
                    events["gene_id"] = _remap_series(events["gene_id"], g_fn)
                new_e_idx = pd.Index(
                    [
                        f"{g_fn(eid.split(';', 1)[0])};{eid.split(';', 1)[1]}"
                        if ";" in eid else eid
                        for eid in events.index.astype(str)
                    ],
                    name=events.index.name,
                )
                if not new_e_idx.is_unique:
                    dups = list(new_e_idx[new_e_idx.duplicated()].unique()[:3])
                    raise ValueError(
                        f"rename_ids: gene_map produces duplicate event_id(s) (e.g. {dups!r})."
                    )
                events.index = new_e_idx

        if t_fn is not None:
            new_t_idx = pd.Index([t_fn(str(x)) for x in transcripts.index], name=transcripts.index.name)
            if not new_t_idx.is_unique:
                dups = list(new_t_idx[new_t_idx.duplicated()].unique()[:3])
                raise ValueError(
                    f"rename_ids: tx_map produces duplicate tx_id(s) (e.g. {dups!r})."
                )
            transcripts.index = new_t_idx
            exons["tx_id"] = _remap_series(exons["tx_id"], t_fn)
            if cds is not None:
                cds["tx_id"] = _remap_series(cds["tx_id"], t_fn)
            if utr is not None:
                utr["tx_id"] = _remap_series(utr["tx_id"], t_fn)
            if events is not None and len(events):
                for col in ("inclusion_transcripts", "exclusion_transcripts"):
                    if col in events.columns:
                        events[col] = [
                            tuple(sorted({t_fn(str(t)) for t in tup}))
                            for tup in events[col].to_numpy()
                        ]

        return type(self)(
            genes=genes,
            transcripts=transcripts,
            exons=exons,
            junctions=junctions,
            tx2junctions=self._tx2junctions.copy(),
            cds=cds,
            utr=utr,
            events=events,
        )

    def copy(self) -> "TranscriptCatalog":
        """Return an independent deep copy."""
        return type(self)(
            genes=self.genes.copy(deep=True),
            transcripts=self.transcripts.copy(deep=True),
            exons=self.exons.copy(deep=True),
            junctions=self.junctions.copy(deep=True),
            tx2junctions=self._tx2junctions.copy(),
            cds=None if self._cds is None else self._cds.copy(deep=True),
            utr=None if self._utr is None else self._utr.copy(deep=True),
            events=None if self._events is None else self._events.copy(deep=True),
            _validate=False,
        )

    def __repr__(self) -> str:
        lines = [
            "TranscriptCatalog: "
            f"{len(self.genes):,} genes, "
            f"{len(self.transcripts):,} transcripts, "
            f"{len(self.junctions):,} junctions",
        ]
        lines.append(f"  cds: {'present' if self._cds is not None else 'absent'}")
        lines.append(f"  utr: {'present' if self._utr is not None else 'absent'}")
        if self._events is None:
            lines.append("  events: absent")
        else:
            lines.append(f"  events: detected ({len(self._events):,})")
        return "\n".join(lines)


def _make_mapper(
    mapping: Mapping[str, str] | Callable[[str], str] | None,
) -> Callable[[str], str] | None:
    if mapping is None:
        return None
    if callable(mapping):
        return mapping
    if isinstance(mapping, Mapping):
        return lambda x: mapping.get(x, x)
    raise TypeError(
        f"rename_ids expects a Mapping or Callable, got {type(mapping).__name__}."
    )


def _remap_series(s: pd.Series, fn: Callable[[str], str]) -> pd.Series:
    """Remap string IDs in a Series, preserving missing values, index, and name."""
    if not len(s):
        return s.copy()
    cache: dict[str, str] = {}
    out = []
    for x in s.to_numpy():
        if x is None or pd.isna(x):
            out.append(x)
            continue
        k = str(x)
        v = cache.get(k)
        if v is None:
            v = fn(k)
            cache[k] = v
        out.append(v)
    return pd.Series(out, index=s.index, name=s.name, dtype="object")


def _derive_utr_intervals(
    tx_id: str,
    exon_iv: list[tuple[int, int]],
    cds_iv: list[tuple[int, int]],
    strand: str,
) -> list[tuple[int, int, str]]:
    """Derive ``(start, end, side)`` UTR pieces strictly outside ``[cds_min, cds_max]``."""
    if strand not in ("+", "-"):
        raise ValueError(
            f"_derive_utr: transcript {tx_id!r} has strand {strand!r}, not '+' or '-'; "
            f"cannot assign 5p/3p UTR sides."
        )
    leftover = _subtract_inclusive(cds_iv, exon_iv)
    if leftover:
        raise ValueError(
            f"_derive_utr: transcript {tx_id!r} has CDS bases outside "
            f"its exons (e.g. {leftover[0]!r}); the exon/CDS annotation "
            f"is inconsistent."
        )
    utr_iv = _subtract_inclusive(exon_iv, cds_iv)
    if not utr_iv:
        return []
    cds_min = min(s for s, _ in cds_iv)
    cds_max = max(e for _, e in cds_iv)
    out: list[tuple[int, int, str]] = []
    for s, e in utr_iv:
        if e < cds_min:
            side = "3p" if strand == "-" else "5p"
        elif s > cds_max:
            side = "5p" if strand == "-" else "3p"
        else:
            continue
        out.append((s, e, side))
    return out


def _subtract_inclusive(
    a: list[tuple[int, int]],
    b: list[tuple[int, int]],
) -> list[tuple[int, int]]:
    """Interval set difference ``A \\ B`` on 1-based **inclusive** intervals."""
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


def merge_catalogs(catalogs: list[TranscriptCatalog]) -> TranscriptCatalog:
    """Union structural catalogs by feature id.

    - Shared ``genes`` must match on ``(chrom, strand)`` and take the union
      span ``[min(start), max(end)]`` (accommodating sample-specific novel
      isoforms that extend gene boundaries).
    - Shared ``transcripts`` and ``junctions`` must match on locus columns;
      ``junctions["gene_ids_all"]`` takes the order-preserving union.
    - Detected ``events`` are dropped (re-run :meth:`detect_events` on the
      merged catalog).
    """
    cats = list(catalogs)
    if not cats:
        raise ValueError("merge_catalogs: no catalogs to merge.")
    if len(cats) == 1:
        out = cats[0].copy()
        out.events = None
        return out

    genes = _union_genes(cats)
    transcripts = _union_indexed(cats, "transcripts", _TX_LOCUS_COLS)
    junctions = _union_junctions(cats)
    exons = _union_children(cats, "exons", required=True)
    cds = _union_children(cats, "cds", required=False)
    utr = _union_children(cats, "utr", required=False)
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
        events=None,
    )


def _check_locus_agreement(
    first: pd.DataFrame,
    rest: pd.DataFrame,
    cols: list[str],
    what: str,
) -> None:
    """Vectorized column-by-column locus check (zero Python string join)."""
    if not len(rest) or not cols:
        return
    ref = first.loc[rest.index]
    bad_mask = np.zeros(len(rest), dtype=bool)
    for col in cols:
        a = ref[col].to_numpy()
        b = rest[col].to_numpy()
        eq = (a == b) | (pd.isna(a) & pd.isna(b))
        bad_mask |= ~eq
    if bad_mask.any():
        ids = list(pd.unique(rest.index[bad_mask])[:3])
        raise ValueError(
            f"merge_catalogs: {what} id(s) {ids!r} denote different loci "
            f"across inputs (compared on {cols}); the same id must map to "
            f"the same locus. Harmonise the source annotations before "
            f"concatenating."
        )


def _union_genes(catalogs: list[TranscriptCatalog]) -> pd.DataFrame:
    """Union ``genes``: require matching ``(chrom, strand)``, widen ``start``/``end``."""
    combined = pd.concat([c.genes for c in catalogs])
    dup_mask = combined.index.duplicated(keep="first")
    first = combined.loc[~dup_mask].copy()
    if dup_mask.any():
        rest = combined.loc[dup_mask]
        cols = [c for c in ("chrom", "strand") if c in combined.columns]
        _check_locus_agreement(first, rest, cols, "genes")
        if "start" in combined.columns and "end" in combined.columns:
            min_start = combined["start"].groupby(level=0, sort=False).min()
            max_end = combined["end"].groupby(level=0, sort=False).max()
            first["start"] = min_start.reindex(first.index).to_numpy(dtype=np.int64)
            first["end"] = max_end.reindex(first.index).to_numpy(dtype=np.int64)
    return first


def _union_indexed(
    catalogs: list[TranscriptCatalog],
    attr: str,
    locus_cols: tuple[str, ...],
) -> pd.DataFrame:
    """Union same-indexed catalog tables (first-wins); validate locus agreement."""
    combined = pd.concat([getattr(c, attr) for c in catalogs])
    dup_mask = combined.index.duplicated(keep="first")
    first = combined.loc[~dup_mask].copy()
    if dup_mask.any():
        rest = combined.loc[dup_mask]
        cols = [c for c in locus_cols if c in combined.columns]
        _check_locus_agreement(first, rest, cols, attr)
    return first


def _union_junctions(catalogs: list[TranscriptCatalog]) -> pd.DataFrame:
    """Union ``junctions`` with order-preserving union on ``gene_ids_all``."""
    combined = pd.concat([c.junctions for c in catalogs])
    dup_mask = combined.index.duplicated(keep="first")
    first = combined.loc[~dup_mask].copy()
    if dup_mask.any():
        rest = combined.loc[dup_mask]
        cols = [c for c in _LOCUS_COLS if c in combined.columns]
        _check_locus_agreement(first, rest, cols, "junctions")
        if "gene_ids_all" in combined.columns:
            pos_map = first.index.get_indexer(rest.index)
            first_vals = list(first["gene_ids_all"].to_numpy())
            rest_vals = rest["gene_ids_all"].to_numpy()
            changed = False
            for p, rv in zip(pos_map.tolist(), rest_vals):
                fv = first_vals[p]
                if rv != fv:
                    merged = tuple(dict.fromkeys((*fv, *rv)))
                    if merged != fv:
                        first_vals[p] = merged
                        changed = True
            if changed:
                first["gene_ids_all"] = first_vals
    return first


def _union_children(
    catalogs: list[TranscriptCatalog],
    attr: str,
    *,
    required: bool,
) -> pd.DataFrame | None:
    """Union long-form child tables (exons / cds / utr) by first-wins per transcript."""
    seen: set[str] = set()
    parts: list[pd.DataFrame] = []
    for c in catalogs:
        tx_ids = c.transcripts.index
        fresh_tx = tx_ids.difference(seen, sort=False) if seen else tx_ids
        seen.update(tx_ids)
        df = getattr(c, attr)
        if df is None or not len(df) or not len(fresh_tx):
            continue
        if len(fresh_tx) == len(tx_ids):
            parts.append(df)
        else:
            sub = df[df["tx_id"].isin(fresh_tx)]
            if len(sub):
                parts.append(sub)
    if not parts:
        return _empty_df(_EXON_SCHEMA) if required else None
    return pd.concat(parts, ignore_index=True)


def _rebuild_tx2junctions(
    catalogs: list[TranscriptCatalog],
    tx_index: pd.Index,
    junc_index: pd.Index,
) -> sp.csr_matrix:
    """Rebuild the tx x junction incidence over the merged axes (first-wins per tx)."""
    seen: set[str] = set()
    rows: list[np.ndarray] = []
    cols: list[np.ndarray] = []
    for c in catalogs:
        tx_ids = c.transcripts.index
        fresh_mask = ~tx_ids.isin(seen) if seen else np.ones(len(tx_ids), dtype=bool)
        seen.update(tx_ids)
        if not fresh_mask.any():
            continue
        m = c.tx2junctions
        if not m.nnz:
            continue
        if not np.all(m.data):
            m = m.copy()
            m.eliminate_zeros()
            if not m.nnz:
                continue
        coo = m.tocoo()
        r = coo.row
        k = coo.col
        if not fresh_mask.all():
            keep = fresh_mask[r]
            r = r[keep]
            k = k[keep]
        if not len(r):
            continue
        tx_pos = tx_index.get_indexer(tx_ids)
        j_pos = junc_index.get_indexer(c.junctions.index)
        rows.append(tx_pos[r])
        cols.append(j_pos[k])

    if not rows:
        return sp.csr_matrix((len(tx_index), len(junc_index)), dtype=bool)
    all_r = np.concatenate(rows)
    all_c = np.concatenate(cols)
    out = sp.csr_matrix(
        (np.ones(len(all_r), dtype=bool), (all_r, all_c)),
        shape=(len(tx_index), len(junc_index)),
        dtype=bool,
    )
    out.sum_duplicates()
    out.data[:] = True
    return out


def _warn_if_no_shared_transcripts(catalogs: list[TranscriptCatalog]) -> None:
    """Warn if any input shares zero transcript IDs with the earlier ones."""
    seen: set[str] = set(catalogs[0].transcripts.index)
    for i, c in enumerate(catalogs[1:], start=1):
        cur = set(c.transcripts.index)
        if seen and cur and seen.isdisjoint(cur):
            warnings.warn(
                f"merge_catalogs: catalog #{i} and earlier catalog(s) share no "
                f"transcript ids; if they use different id schemes (e.g. GENCODE "
                f"versions vs stripped ids), harmonise them first.",
                UserWarning,
                stacklevel=3,
            )
        seen |= cur
