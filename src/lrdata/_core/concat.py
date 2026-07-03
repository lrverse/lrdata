"""Concatenate :class:`LongData` objects.

Wraps :func:`mudata.concat` and adds two LongData-specific contracts:

- All inputs must agree on catalog presence. When present, the catalogs are
  merged by feature-id union (:func:`lrdata.merge_catalogs`) and the result
  carries the merged catalog; a shared feature id that denotes a different
  locus is a hard error. Id-convention harmonisation is the caller's job.
- ``uns["bams"]`` is handled as a protected ``LongData`` slot, independent of
  generic ``uns_merge`` behavior.
"""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Callable, Collection, Mapping
from typing import Any, Literal

import mudata
import pandas as pd

from .catalog import merge_catalogs
from .longdata import (
    LongData,
    _combine_bams,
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

    - Catalogs are reconciled by feature-id union (a single shared catalog
      object is a fast path); the result carries the merged catalog.
    - ``uns["bams"]`` is merged as a protected slot, independent of
      ``uns_merge``.

    Raises
    ------
    ValueError
        Empty input; inputs with different modality sets; feature ids
        shared across modalities within an input (non-unique ``var``);
        mixed catalog presence; a catalog feature id that denotes a
        different locus across inputs; conflicting BAM paths for the same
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
    _check_concat_compatible(items)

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

    merged_bams = _combine_bams(bam_tables)
    if merged_bams is not None:
        result.bams = merged_bams

    _validate_bams(result)
    return result


def _check_concat_compatible(items: list[LongData]) -> None:
    """Fail loud on inputs that ``mudata.concat`` would silently mishandle.

    Two structural checks, both turning a silent-wrong / cryptic outcome
    into an actionable error:

    - **Modality sets must match.** A modality present in only some inputs
      is silently dropped by ``mudata.concat``, leaving a result that
      violates LongData's shared-cell invariant.
    - **Feature ids must be globally unique within each input.** When two
      modalities share a namespace (e.g. long-read ``gene`` and short-read
      ``gene_sr`` both keyed by Ensembl gene ids), the merged ``var`` axis
      is non-unique and ``mudata.concat`` dies with a cryptic
      ``InvalidIndexError``. The caller must qualify one modality's
      ``var_names`` (e.g. prefix) upstream.
    """
    ref = set(items[0].mod)
    for i, it in enumerate(items[1:], start=1):
        cur = set(it.mod)
        if cur != ref:
            raise ValueError(
                f"lrdata.concat: input #{i} has modality set {sorted(cur)!r}, "
                f"differing from input #0 {sorted(ref)!r} (only in #0: "
                f"{sorted(ref - cur)!r}; only in #{i}: {sorted(cur - ref)!r}). "
                f"All inputs must share the same modalities — otherwise a "
                f"modality present in only some inputs is silently dropped and "
                f"the result violates LongData's shared-cell invariant."
            )
    for i, it in enumerate(items):
        if it.var_names.is_unique:
            continue
        mods_by_id: dict[str, set] = defaultdict(set)
        for mname, ad in it.mod.items():
            for v in ad.var_names:
                mods_by_id[v].add(mname)
        shared = {v: ms for v, ms in mods_by_id.items() if len(ms) > 1}
        if shared:
            v0, ms0 = next(iter(shared.items()))
            raise ValueError(
                f"lrdata.concat: input #{i} shares {len(shared)} feature id(s) "
                f"across modalities (e.g. {v0!r} in {sorted(ms0)!r}). "
                f"LongData.concat needs globally-unique feature ids across "
                f"modalities — qualify one modality's var_names (e.g. prefix) "
                f"before concatenating."
            )
        dups = list(it.var_names[it.var_names.duplicated()].unique()[:3])
        raise ValueError(
            f"lrdata.concat: input #{i} has duplicate feature id(s) within a "
            f"modality (e.g. {dups!r}); each modality's var_names must be unique."
        )


def _reconcile_catalogs(items: list[LongData]):
    """Reconcile input catalogs into the one carried by the merged result.

    Returns ``None`` when no input has a catalog, a deep copy when all
    inputs share the same catalog object (fast path), else the feature-id
    union via :func:`merge_catalogs`. Raises on mixed presence, or on a
    feature id that denotes a different locus across inputs.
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
    present = [c for c in catalogs if c is not None]
    if not present:
        return None
    if all(c is present[0] for c in present):
        return present[0].copy()
    return merge_catalogs(present)
