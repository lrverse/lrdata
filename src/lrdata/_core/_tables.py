"""Canonical catalog table schemas, empty-frame constructors, and shared helpers.

Zero internal ``lrdata`` imports so every core module (``catalog``, ``gtf``,
``events``, ``splice_graph``, ``io``) can share one definition of table
schemas, disk-categorical columns, tuple columns, coordinate lookup, and
interval grouping without circular dependencies.
"""

from __future__ import annotations

from collections.abc import Mapping

import numpy as np
import pandas as pd

_GENE_SCHEMA: dict[str, str] = {
    "chrom": "object",
    "start": "int64",
    "end": "int64",
    "strand": "object",
    "biotype": "object",
    "name": "object",
}

_TX_SCHEMA: dict[str, str] = {
    "gene_id": "object",
    "chrom": "object",
    "start": "int64",
    "end": "int64",
    "strand": "object",
    "biotype": "object",
    "length": "int64",
    "name": "object",
    "support_level": "object",
}

_EXON_SCHEMA: dict[str, str] = {
    "tx_id": "object",
    "exon_number": "int64",
    "chrom": "object",
    "start": "int64",
    "end": "int64",
    "strand": "object",
}

_CDS_SCHEMA: dict[str, str] = {
    "tx_id": "object",
    "chrom": "object",
    "start": "int64",
    "end": "int64",
    "strand": "object",
    "frame": "object",
}

_UTR_SCHEMA: dict[str, str] = {
    "tx_id": "object",
    "side": "object",
    "chrom": "object",
    "start": "int64",
    "end": "int64",
}

_JUNCTION_SCHEMA: dict[str, str] = {
    "chrom": "object",
    "start": "int64",
    "end": "int64",
    "strand": "object",
    "gene_id": "object",
    "gene_ids_all": "object",
    "donor_site": "Int64",
    "acceptor_site": "Int64",
}

_EVENT_SCHEMA: dict[str, str] = {
    "event_type": "object",
    "gene_id": "object",
    "chrom": "object",
    "alt_start": "int64",
    "alt_end": "int64",
    "strand": "object",
    "inclusion_junctions": "object",
    "exclusion_junctions": "object",
}

_EVENT_TX_SCHEMA: dict[str, str] = {
    **_EVENT_SCHEMA,
    "inclusion_transcripts": "object",
    "exclusion_transcripts": "object",
}

_BUBBLE_SCHEMA: dict[str, str] = {
    "source": "int64",
    "sink": "int64",
    "d": "int64",
    "ascode": "object",
    "type": "object",
    "paths": "object",
    "transcripts": "object",
}

#: High-redundancy columns encoded as ``pd.Categorical`` on disk only (HDF5/Zarr)
#: and decoded back to shared interned string arrays on read.
_DISK_CAT_COLS: dict[str, tuple[str, ...]] = {
    "genes": ("chrom", "strand", "biotype"),
    "transcripts": ("gene_id", "chrom", "strand", "biotype", "support_level"),
    "exons": ("tx_id", "chrom", "strand"),
    "cds": ("tx_id", "chrom", "strand", "frame"),
    "utr": ("tx_id", "side", "chrom"),
    "junctions": ("chrom", "strand", "gene_id"),
    "events": ("event_type", "gene_id", "chrom", "strand"),
}

#: Columns holding immutable ``tuple[str, ...]`` sequences.
_TUPLE_COLS: dict[str, tuple[str, ...]] = {
    "junctions": ("gene_ids_all",),
    "events": (
        "inclusion_junctions",
        "exclusion_junctions",
        "inclusion_transcripts",
        "exclusion_transcripts",
    ),
}


def _empty_df(
    schema: Mapping[str, str],
    *,
    index_name: str | None = None,
) -> pd.DataFrame:
    """Build a 0-row DataFrame preserving exact column dtypes."""
    data = {col: pd.Series(dtype=dtype) for col, dtype in schema.items()}
    if index_name is None:
        return pd.DataFrame(data)
    return pd.DataFrame(
        data, index=pd.Index([], dtype="object", name=index_name),
    )


def _normalize_tuple_cols(
    df: pd.DataFrame,
    cols: tuple[str, ...],
    *,
    inplace: bool = False,
) -> pd.DataFrame:
    """Coerce sequence cells (e.g. ``list``) in *cols* to immutable ``tuple[str, ...]``."""
    present = [c for c in cols if c in df.columns]
    if not present or not len(df):
        return df
    out = df
    copied = inplace
    for c in present:
        vals = df[c].to_numpy()
        if all(type(v) is tuple for v in vals):
            continue
        if not copied:
            out = df.copy(deep=False)
            copied = True
        converted = []
        for v in vals:
            if isinstance(v, tuple):
                converted.append(v)
            elif isinstance(v, (list, np.ndarray)):
                converted.append(tuple(v))
            else:
                raise TypeError(
                    f"column {c!r} expects tuple/list values, got {type(v).__name__}."
                )
        out[c] = converted
    return out


def _junction_ids_by_coords(
    junctions: pd.DataFrame,
) -> dict[tuple[str, int, int, str], str]:
    """Build ``(chrom, start, end, strand) -> junction_id`` in one pass."""
    if not len(junctions):
        return {}
    return {
        (str(c), int(s), int(e), str(st)): str(jid)
        for jid, c, s, e, st in zip(
            junctions.index.to_numpy(),
            junctions["chrom"].to_numpy(),
            junctions["start"].to_numpy().tolist(),
            junctions["end"].to_numpy().tolist(),
            junctions["strand"].to_numpy(),
        )
    }


def _group_intervals(
    df: pd.DataFrame,
    *,
    deduplicate: bool = False,
) -> dict[str, list[tuple[int, int]]]:
    """Group ``(start, end)`` 1-based inclusive intervals by ``tx_id`` without pandas groupby."""
    if not len(df):
        return {}
    tx_arr = df["tx_id"].to_numpy()
    starts = df["start"].to_numpy().tolist()
    ends = df["end"].to_numpy().tolist()
    groups: dict[str, list[tuple[int, int]]] = {}
    for tid, s, e in zip(tx_arr, starts, ends):
        lst = groups.get(tid)
        if lst is None:
            groups[tid] = [(int(s), int(e))]
        else:
            lst.append((int(s), int(e)))
    for tid, ivs in groups.items():
        if len(ivs) > 1:
            if deduplicate:
                groups[tid] = sorted(set(ivs))
            else:
                for i in range(len(ivs) - 1):
                    if ivs[i] > ivs[i + 1]:
                        ivs.sort()
                        break
    return groups
