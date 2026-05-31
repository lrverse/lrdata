"""Concatenate :class:`LongData` objects.

Wraps :func:`mudata.concat` and adds two LongData-specific contracts:

- All inputs must agree on catalog presence. When present, catalogs must be
  identical by object identity or equal by fingerprint, and the result carries
  a deep copy of the first catalog.
- ``uns["bams"]`` is handled as a protected ``LongData`` slot, independent of
  generic ``uns_merge`` behavior.
"""

from __future__ import annotations

from collections.abc import Callable, Collection, Mapping
from typing import Any, Literal

import mudata
import pandas as pd

from .longdata import (
    LongData,
    _REQUIRED_BAM_COLUMNS,
    _validate_bams,
)
from .options import _quiet_mudata


def concat(
    ldatas: Collection[LongData] | Mapping[str, LongData],
    *,
    join: Literal["inner", "outer"] = "inner",
    merge: str | Callable | None = None,
    uns_merge: str | Callable | None = None,
    label: str | None = None,
    keys: Collection | None = None,
    index_unique: str | None = None,
    fill_value: Any | None = None,
    pairwise: bool = False,
) -> LongData:
    """Concatenate ``LongData`` objects along the cell axis.

    Mirrors :func:`mudata.concat`, including the default
    ``join="inner"``. See the mudata documentation for the meaning of
    ``join`` / ``merge`` / ``uns_merge`` / ``label`` / ``keys`` /
    ``index_unique`` / ``fill_value`` / ``pairwise``.

    Adds LongData-specific behavior:

    - Catalogs are reconciled by identity-or-fingerprint and a deep
      copy of the shared catalog is attached to the result.
    - ``uns["bams"]`` is merged as a protected slot, independent of
      ``uns_merge``.

    Raises
    ------
    ValueError
        Empty input; mixed catalog presence; catalog structural
        mismatch; conflicting BAM paths for the same
        ``(sample_col, sample_name)`` key.
    """
    if isinstance(ldatas, Mapping):
        if keys is None:
            keys = list(ldatas.keys())
        items = list(ldatas.values())
    else:
        items = list(ldatas)
    if not items:
        raise ValueError(
            "lrdata.concat: cannot concatenate an empty collection."
        )

    result_catalog = _reconcile_catalogs(items)
    bam_tables = [item.uns.get("bams") for item in items]
    removed_bams: list[tuple[LongData, pd.DataFrame | None]] = []

    try:
        for item in items:
            removed_bams.append((item, item.uns.pop("bams", None)))
        with _quiet_mudata():
            merged_md = mudata.concat(
                items,
                join=join,
                merge=merge,
                uns_merge=uns_merge,
                label=label,
                keys=keys,
                index_unique=index_unique,
                fill_value=fill_value,
                pairwise=pairwise,
            )
    finally:
        for item, bams in removed_bams:
            if bams is not None:
                item.uns["bams"] = bams

    result = LongData._from_mudata(merged_md, catalog=result_catalog)
    result.uns.pop("bams", None)

    non_empty = [b for b in bam_tables if b is not None]
    if non_empty:
        merged_bams = _merge_bam_tables(non_empty)
        result.bams = merged_bams

    _validate_bams(result)
    return result


def _reconcile_catalogs(items: list[LongData]):
    """Validate catalog presence + structural equality across inputs.

    Returns a deep copy of the first input's catalog when all inputs
    have one, ``None`` when all inputs lack one. Raises on mixed
    presence or structural mismatch.
    """
    catalogs = [getattr(item, "_catalog", None) for item in items]
    has_cat = [c is not None for c in catalogs]
    n_with = sum(has_cat)
    if 0 < n_with < len(items):
        which = [i for i, h in enumerate(has_cat) if h]
        raise ValueError(
            f"lrdata.concat: catalog presence is mixed: inputs "
            f"{which!r} have a catalog, the rest do not. Pass inputs "
            f"that all carry a catalog or none."
        )
    if n_with == 0:
        return None

    first = catalogs[0]
    first_fp: str | None = None
    for i, other in enumerate(catalogs[1:], start=1):
        if other is first:
            continue
        if first_fp is None:
            first_fp = first.fingerprint()
        if other.fingerprint() != first_fp:
            raise ValueError(
                f"lrdata.concat: input #{i} catalog has a different "
                f"structural fingerprint from input #0. Share a single "
                f"TranscriptCatalog reference across inputs, or rebuild "
                f"from the same source GTF, before concatenating."
            )
    return first.copy()


def _merge_bam_tables(tables: list[pd.DataFrame]) -> pd.DataFrame:
    """Concatenate per-input BAM tables; dedupe identical rows; raise on conflicts.

    A "conflict" is two rows that share ``(sample_col, sample_name)``
    but disagree on ``path``. The user must reconcile inputs (e.g.
    call :meth:`LongData.update_bam_path` on one of them) before
    concatenating.
    """
    all_rows = pd.concat(tables, ignore_index=True)
    grouped = (
        all_rows.groupby(
            ["sample_col", "sample_name"], as_index=False, sort=False,
        )["path"].agg(lambda paths: list(dict.fromkeys(paths)))
    )
    bad = grouped[grouped["path"].apply(len) > 1]
    if not bad.empty:
        sample = bad.head(3).to_dict(orient="records")
        raise ValueError(
            f"lrdata.concat: conflicting BAM paths for the same "
            f"(sample_col, sample_name) key in input tables: "
            f"{sample!r}. Reconcile the inputs (e.g. update_bam_path) "
            f"before concatenating."
        )
    grouped["path"] = grouped["path"].apply(lambda paths: paths[0])
    return grouped[list(_REQUIRED_BAM_COLUMNS)].reset_index(drop=True)
