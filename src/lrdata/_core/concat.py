"""Concatenate :class:`LongData` objects along the cell axis.

Built on public :func:`anndata.concat` (per modality + a zero-copy global
shell) and :meth:`LongData._from_parts`, avoiding ``mudata.concat``'s
input mutation, ``obsm``/``obsp`` reindexing hazards, alphabetical modality
reordering, and double ``update()``.
"""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Callable, Collection, Mapping
from typing import Any, Literal

import pandas as pd
from anndata import AnnData
from anndata import concat as ad_concat

from .catalog import merge_catalogs
from .longdata import (
    LongData,
    _assert_modalities_aligned,
    _build_var_maps,
    _check_bams_table,
    _combine_bams,
)


def concat(
    ldatas: Collection[LongData] | Mapping[str, LongData],
    *,
    join: Literal["inner", "outer"] = "outer",
    merge: str | Callable | None = None,
    uns_merge: str | Callable | None = None,
    label: str | None = "sample_name",
    keys: Collection | None = None,
    index_unique: str | None = "-",
    fill_value: Any | None = None,
    pairwise: bool = False,
) -> LongData:
    """Concatenate ``LongData`` objects along the cell axis.

    Uses ``join="outer"``, ``label="sample_name"``, and ``index_unique="-"``
    by default so per-sample catalogs and modalities unite cleanly and BAM
    provenance resolves unambiguously through ``obs[label]``.

    Modalities sharing a feature namespace (e.g. long-read ``gene`` and
    short-read ``gene_sr``) concatenate directly when ``merge=None`` and
    global ``varm``/``varp`` are empty; global ``var``/``varm``/``varp``
    merging requires globally unique ``var_names`` across modalities.
    """
    if isinstance(ldatas, Mapping):
        if keys is not None:
            raise ValueError(
                "lrdata.concat: pass the sample keys either as the mapping's "
                "keys or as keys=, not both."
            )
        keys, items = list(ldatas), list(ldatas.values())
    else:
        items = list(ldatas)
    if not items:
        raise ValueError(
            "lrdata.concat: cannot concatenate an empty collection."
        )

    need_global_var = (merge is not None) or any(
        any(k not in it.mod for k in it.varm) or len(it.varp) > 0
        for it in items
    )
    _check_concat_compatible(items, require_global_unique_var=need_global_var)
    merged_bams = _combine_bams([item.uns.get("bams") for item in items])
    keys = _resolve_sample_keys(items, label, keys)
    result_catalog = _reconcile_catalogs(items)

    mod_order = list(items[0].mod.keys())
    modalities: dict[str, AnnData] = {
        m: ad_concat(
            [it.mod[m] for it in items],
            axis=0,
            join=join,
            merge=merge,
            uns_merge=uns_merge,
            label=label,
            keys=keys,
            index_unique=index_unique,
            fill_value=fill_value,
            pairwise=pairwise,
        )
        for m in mod_order
    }

    shells: list[AnnData] = []
    for it in items:
        obs_df = it.obs.copy() if it.is_view else it.obs
        user_obsm = {k: v for k, v in it.obsm.items() if k not in it.mod}
        user_obsp = dict(it.obsp)
        user_uns = {k: v for k, v in it._uns.items() if k != "bams"}
        if need_global_var:
            var_df = it.var.copy() if it.is_view else it.var
            user_varm = {k: v for k, v in it.varm.items() if k not in it.mod}
            user_varp = dict(it.varp)
        else:
            var_df = pd.DataFrame(index=pd.Index([], dtype="object"))
            user_varm = {}
            user_varp = {}
        shells.append(
            AnnData(
                obs=obs_df,
                var=var_df,
                obsm=user_obsm,
                varm=user_varm,
                obsp=user_obsp,
                varp=user_varp,
                uns=user_uns,
            )
        )

    merged_shell = ad_concat(
        shells,
        axis=0,
        join=join,
        merge=merge,
        uns_merge=uns_merge,
        label=label,
        keys=keys,
        index_unique=index_unique,
        fill_value=fill_value,
        pairwise=pairwise,
    )

    target_var_names, varmap, _ = _build_var_maps(modalities)
    if need_global_var:
        pos = merged_shell.var_names.get_indexer(target_var_names)
        if (pos < 0).any():
            raise ValueError(
                "lrdata.concat: merged global var axis is inconsistent with "
                "concatenated modalities."
            )
        merged_shell = merged_shell[:, pos].copy()
        global_var = merged_shell.var
        global_varm = dict(merged_shell.varm)
        global_varp = dict(merged_shell.varp)
    else:
        global_var = pd.DataFrame(index=target_var_names)
        global_varm = {}
        global_varp = {}

    uns = dict(merged_shell.uns)
    uns.pop("bams", None)
    if merged_bams is not None:
        _check_bams_table(merged_bams, obs_columns=merged_shell.obs.columns)
        uns["bams"] = merged_bams

    return LongData._from_parts(
        modalities,
        obs=merged_shell.obs,
        var=global_var,
        obsm=dict(merged_shell.obsm),
        varm=global_varm,
        obsp=dict(merged_shell.obsp),
        varp=global_varp,
        varmap=varmap,
        uns=uns,
        catalog=result_catalog,
    )


def _resolve_sample_keys(
    items: list[LongData], label: str | None, keys: Collection | None,
) -> list[str] | None:
    """Return one sample key per input, or ``None`` for anndata's integer keys."""
    if keys is not None:
        keys = [str(k) for k in keys]
        if len(keys) != len(items):
            raise ValueError(
                f"lrdata.concat: len(keys)={len(keys)} does not match the "
                f"number of inputs ({len(items)})."
            )
    if label is None:
        return keys

    found: list[str | None] = []
    for i, it in enumerate(items):
        if label not in it.obs.columns:
            found.append(None)
            continue
        col = it.obs[label]
        if len(col) == 0:
            found.append(None)
            continue
        if col.isna().any():
            n_na = int(col.isna().sum())
            non_na = sorted(set(col.dropna().astype(str)))
            if non_na:
                raise ValueError(
                    f"lrdata.concat: input #{i} has {len(non_na) + 1} distinct "
                    f"obs[{label!r}] values (including {n_na} missing); every cell "
                    f"of an input must carry the one sample it comes from."
                )
            raise ValueError(
                f"lrdata.concat: input #{i} has missing (NA) values in "
                f"obs[{label!r}]; tag every cell or pass label=None."
            )
        values = set(col.astype(str))
        if len(values) != 1:
            raise ValueError(
                f"lrdata.concat: input #{i} has {len(values)} distinct "
                f"obs[{label!r}] values {sorted(values)[:3]!r}; every cell "
                f"of an input must carry the one sample it comes from."
            )
        found.append(values.pop())

    if keys is None:
        keys = [str(i) if f is None else f for i, f in enumerate(found)]
        if len(set(keys)) != len(keys):
            raise ValueError(
                f"lrdata.concat: inferred sample keys {keys!r} are not "
                f"distinct; to stack several containers of one sample pass "
                f"label=None (obs[{label!r}] is then kept as is)."
            )
        return keys
    for i, (f, key) in enumerate(zip(found, keys)):
        if f is not None and f != key:
            raise ValueError(
                f"lrdata.concat: input #{i} has obs[{label!r}] = {f!r}, "
                f"which does not match keys[{i}]={key!r}; the sample label "
                f"must agree with uns['bams']."
            )
    return keys


def _check_concat_compatible(
    items: list[LongData],
    *,
    require_global_unique_var: bool,
) -> None:
    """Validate structural preconditions before concatenating."""
    for i, it in enumerate(items):
        if not isinstance(it, LongData):
            raise TypeError(
                f"lrdata.concat: input #{i} must be LongData, got {type(it).__name__}."
            )
        if it.axis != 0:
            raise ValueError(
                f"lrdata.concat: input #{i} has axis={it.axis!r}; LongData requires axis=0."
            )
        _assert_modalities_aligned(
            it.mod, global_obs=it.obs_names,
            context=f"lrdata.concat: input #{i}",
        )

    ref = set(items[0].mod)
    if not ref:
        raise ValueError(
            "lrdata.concat: cannot concatenate containers with no modalities."
        )
    for i, it in enumerate(items[1:], start=1):
        cur = set(it.mod)
        if cur != ref:
            raise ValueError(
                f"lrdata.concat: input #{i} has modality set {sorted(cur)!r}, "
                f"differing from input #0 {sorted(ref)!r} (only in #0: "
                f"{sorted(ref - cur)!r}; only in #{i}: {sorted(cur - ref)!r}). "
                f"All inputs must share the same modalities."
            )

    for i, it in enumerate(items):
        for mname, ad in it.mod.items():
            if not ad.var_names.is_unique:
                dups = list(ad.var_names[ad.var_names.duplicated()].unique()[:3])
                raise ValueError(
                    f"lrdata.concat: input #{i} has duplicate feature id(s) within "
                    f"modality {mname!r} (e.g. {dups!r}); each modality's var_names "
                    f"must be unique."
                )
        if require_global_unique_var and not it.var_names.is_unique:
            mods_by_id: dict[str, set[str]] = defaultdict(set)
            for mname, ad in it.mod.items():
                for v in ad.var_names:
                    mods_by_id[v].add(mname)
            shared = {v: ms for v, ms in mods_by_id.items() if len(ms) > 1}
            if shared:
                v0, ms0 = next(iter(shared.items()))
                raise ValueError(
                    f"lrdata.concat: input #{i} shares {len(shared)} feature id(s) "
                    f"across modalities (e.g. {v0!r} in {sorted(ms0)!r}). "
                    f"Merging global var/varm/varp requires globally-unique feature "
                    f"ids across modalities — pass merge=None or qualify one "
                    f"modality's var_names."
                )


def _reconcile_catalogs(items: list[LongData]):
    """Reconcile input catalogs into the one carried by the merged result."""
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
