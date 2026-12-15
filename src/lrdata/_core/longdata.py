"""The :class:`LongData` container.

A :class:`mudata.MuData` subclass (``axis == 0``) that adds three
data-structure features long-read transcriptomics needs:

1. Shared cell-axis enforcement across modalities and global ``obs``.
2. A first-class :class:`TranscriptCatalog` slot (outside ``uns``).
3. Optional cell-to-BAM provenance via ``obs[sample_col]`` and
   ``uns["bams"]``.

Everything else belongs to scLR: analysis, plotting, BAM reading,
normalization, and statistical tests. This class never reads a BAM file.
"""

from __future__ import annotations

import os
from collections.abc import Iterable, Mapping
from copy import deepcopy
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import scipy.sparse as sp
from anndata import AnnData
from anndata._core.aligned_mapping import AxisArrays, PairwiseArrays
from mudata import MuData
from mudata._core.mudata import ModalityMapAxisArrays, ModDict

from ._tables import _TUPLE_COLS
from .catalog import TranscriptCatalog
from .options import _quiet_mudata

_REQUIRED_BAM_COLUMNS: tuple[str, ...] = ("sample_col", "sample_name", "path")

_CATALOG_TABLE_FOR_MOD: dict[str, str] = {
    "gene": "genes",
    "gene_sr": "genes",
    "transcript": "transcripts",
    "junction": "junctions",
    "event": "events",
}


def _check_unique_obs(idx: pd.Index, *, label: str) -> None:
    if not idx.is_unique:
        dups = list(idx[idx.duplicated()].unique()[:3])
        raise ValueError(
            f"{label}: obs_names contains duplicate barcode(s) (e.g. {dups!r}); "
            f"LongData requires unique cell barcodes."
        )


def _check_same_cell_set(
    cur: pd.Index,
    ref: pd.Index,
    *,
    cur_name: str,
    ref_name: str,
    context: str,
    hint: str = "",
) -> None:
    """Validate that *cur* and *ref* have unique barcodes forming the same set."""
    _check_unique_obs(ref, label=f"{context}: modality {ref_name!r}")
    _check_unique_obs(cur, label=f"{context}: modality {cur_name!r}")
    if len(cur) == len(ref) and cur.equals(ref):
        return
    only_ref = ref.difference(cur)
    only_cur = cur.difference(ref)
    if len(only_ref) or len(only_cur):
        sample_ref = sorted(only_ref, key=str)[:3]
        sample_cur = sorted(only_cur, key=str)[:3]
        raise ValueError(
            f"{context}: modality {cur_name!r} obs_names disagree with "
            f"{ref_name!r} — {len(only_ref)} only in {ref_name} "
            f"(e.g. {sample_ref!r}), {len(only_cur)} only in {cur_name} "
            f"(e.g. {sample_cur!r}). LongData requires shared cells "
            f"across modalities.{hint}"
        )


def _reorder_to_ref(ad: AnnData, ref: pd.Index) -> AnnData:
    if ad.obs_names.equals(ref):
        return ad
    pos = ad.obs_names.get_indexer(ref)
    return ad[pos].copy()


def _assert_modalities_aligned(
    mod: Mapping[str, AnnData],
    *,
    global_obs: pd.Index | None = None,
    context: str,
    hint: str = "",
) -> None:
    """Raise unless every modality (and optionally global ``obs``) carries the
    same unique cells in the same order."""
    items = [(k, v) for k, v in mod.items() if isinstance(v, AnnData)]
    if not items:
        return
    ref_name, ref_ad = items[0]
    ref = ref_ad.obs_names
    _check_unique_obs(ref, label=f"{context}: modality {ref_name!r}")
    for name, ad in items[1:]:
        if ad.obs_names.equals(ref):
            continue
        _check_same_cell_set(
            ad.obs_names, ref,
            cur_name=name, ref_name=ref_name, context=context, hint=hint,
        )
        first = int(np.flatnonzero(ad.obs_names.to_numpy() != ref.to_numpy())[0])
        raise ValueError(
            f"{context}: modality {name!r} holds the same cells as "
            f"{ref_name!r} but in a different order (first difference at "
            f"row {first}: {ref[first]!r} vs {ad.obs_names[first]!r}). "
            f"LongData pairs cells across modalities by position, so the "
            f"order has to match.{hint}"
        )
    if global_obs is not None and not global_obs.equals(ref):
        _check_same_cell_set(
            global_obs, ref,
            cur_name="obs", ref_name=ref_name, context=context, hint=hint,
        )
        first = int(np.flatnonzero(global_obs.to_numpy() != ref.to_numpy())[0])
        raise ValueError(
            f"{context}: global obs_names holds the same cells as "
            f"{ref_name!r} but in a different order (first difference at "
            f"row {first}: {ref[first]!r} vs {global_obs[first]!r}).{hint}"
        )


def _slice_axis_map(val: Any, pos: np.ndarray, new_index: pd.Index) -> Any:
    """Dtype-preserving row slice for ``obsm`` / ``varm`` entries."""
    if isinstance(val, pd.DataFrame):
        out = val.iloc[pos].copy()
        out.index = new_index
        return out
    if sp.issparse(val):
        return val.tocsr()[pos, :].copy()
    if isinstance(val, np.ndarray):
        return val[pos].copy()
    return val[pos]


def _classify_index_transition(
    old_idx: pd.Index, new_idx: pd.Index,
) -> tuple[str, np.ndarray | None]:
    """Classify how *new_idx* relates to *old_idx*: same, subset, rename, or incompatible."""
    if old_idx.equals(new_idx):
        return "same", None
    pos = old_idx.get_indexer(new_idx) if old_idx.is_unique else None
    if pos is not None and (pos >= 0).all():
        return "subset", pos
    if len(new_idx) == len(old_idx) and (pos is None or (pos == -1).all()):
        return "rename", None
    return "incompatible", None


def _slice_pairwise_map(val: Any, pos: np.ndarray) -> Any:
    """O(nnz) 1D CSR slice for sparse ``obsp`` / ``varp``, dense ``np.ix_`` otherwise."""
    if sp.issparse(val):
        return val.tocsr()[pos, :][:, pos].copy()
    if isinstance(val, np.ndarray):
        return val[np.ix_(pos, pos)].copy()
    return val[pos, :][:, pos]


def _copy_mapping_value(val: Any) -> Any:
    if isinstance(val, pd.DataFrame):
        return val.copy()
    if sp.issparse(val):
        return val.copy()
    if isinstance(val, np.ndarray):
        return val.copy()
    return deepcopy(val)


def _build_obs_maps(
    mod: Mapping[str, AnnData], n_obs: int,
) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray]]:
    idx = np.arange(1, n_obs + 1, dtype=np.uint32)
    mask = np.ones((n_obs, 1), dtype=bool)
    obsmap = {m: idx.copy() for m in mod}
    obsm_masks = {m: mask.copy() for m in mod}
    return obsmap, obsm_masks


def _build_var_maps(
    mod: Mapping[str, AnnData],
) -> tuple[pd.Index, dict[str, np.ndarray], dict[str, np.ndarray]]:
    total = sum(ad.n_vars for ad in mod.values())
    if not mod:
        return pd.Index([], dtype="object"), {}, {}
    var_names = pd.Index(
        np.concatenate([ad.var_names.to_numpy() for ad in mod.values()])
        if total else np.empty(0, dtype=object)
    )
    varmap: dict[str, np.ndarray] = {}
    varm_masks: dict[str, np.ndarray] = {}
    offset = 0
    for m, ad in mod.items():
        nv = ad.n_vars
        vm = np.zeros(total, dtype=np.uint32)
        mask = np.zeros((total, 1), dtype=bool)
        if nv:
            vm[offset:offset + nv] = np.arange(1, nv + 1, dtype=np.uint32)
            mask[offset:offset + nv, 0] = True
        varmap[m] = vm
        varm_masks[m] = mask
        offset += nv
    return var_names, varmap, varm_masks


def _is_accessor(index: Any) -> bool:
    mod = type(index).__module__
    return mod.startswith(("anndata.acc", "mudata.acc"))


class AlignedModDict(ModDict):
    """Modality mapping that enforces ``LongData`` shared-cell invariants.

    Every mutating operation validates type & cell alignment against existing
    modalities, reorders incoming modalities when only the order differs,
    rolls back cleanly if ``owner.update()`` fails, and refreshes global
    indices once under ``pull_on_update=False``.
    """

    def __init__(self, owner: "LongData") -> None:
        super().__init__()
        object.__setattr__(self, "_owner", owner)

    def _get_owner(self) -> "LongData":
        return object.__getattribute__(self, "_owner")

    def _guard_view(self) -> "LongData":
        owner = self._get_owner()
        if owner.is_view:
            raise ValueError(
                "Cannot modify modalities on a LongData view; call .copy() first."
            )
        return owner

    def _commit(self, owner: "LongData", snapshot: dict[str, AnnData]) -> None:
        try:
            owner.update()
        except Exception:
            dict.clear(self)
            dict.update(self, snapshot)
            raise

    def _prepare_value(
        self,
        key: str,
        value: Any,
        existing: Mapping[str, AnnData],
    ) -> AnnData:
        if not isinstance(value, AnnData):
            raise TypeError(
                f"LongData modality value must be AnnData, got "
                f"{type(value).__name__}."
            )
        if existing:
            ref_name, ref_ad = next(iter(existing.items()))
            _check_same_cell_set(
                value.obs_names, ref_ad.obs_names,
                cur_name=key, ref_name=ref_name,
                context=f"cannot assign modality {key!r}",
                hint=" Fix upstream barcodes before assignment.",
            )
            value = _reorder_to_ref(value, ref_ad.obs_names)
        else:
            _check_unique_obs(value.obs_names, label=f"modality {key!r}")
        return value

    def __setitem__(self, key: str, value: Any) -> None:
        owner = self._guard_view()
        existing = {k: v for k, v in dict.items(self) if k != key}
        if existing:
            _assert_modalities_aligned(
                existing,
                context=f"cannot assign modality {key!r}",
                hint=" Repair the container before assigning into it.",
            )
        value = self._prepare_value(key, value, existing)
        snapshot = dict(dict.items(self))
        dict.__setitem__(self, key, value)
        self._commit(owner, snapshot)

    def __delitem__(self, key: str) -> None:
        owner = self._guard_view()
        snapshot = dict(dict.items(self))
        dict.__delitem__(self, key)
        self._commit(owner, snapshot)

    def pop(self, key: str, *default: Any) -> Any:
        owner = self._guard_view()
        if not dict.__contains__(self, key):
            if default:
                return default[0]
            raise KeyError(key)
        snapshot = dict(dict.items(self))
        old_val = dict.pop(self, key)
        self._commit(owner, snapshot)
        return old_val

    def popitem(self) -> tuple[str, AnnData]:
        owner = self._guard_view()
        snapshot = dict(dict.items(self))
        item = dict.popitem(self)
        self._commit(owner, snapshot)
        return item

    def clear(self) -> None:
        owner = self._guard_view()
        if not len(self):
            return
        snapshot = dict(dict.items(self))
        dict.clear(self)
        self._commit(owner, snapshot)

    def update(self, other: Any = (), /, **kwargs: Any) -> None:
        owner = self._guard_view()
        incoming: dict[str, Any] = {}
        if isinstance(other, Mapping):
            incoming.update(other)
        else:
            for k, v in other:
                incoming[k] = v
        incoming.update(kwargs)
        if not incoming:
            return
        remaining = {k: v for k, v in dict.items(self) if k not in incoming}
        if remaining:
            _assert_modalities_aligned(
                remaining,
                context="cannot update modalities",
                hint=" Repair the container before updating it.",
            )
        prepared: dict[str, AnnData] = {}
        ref_pool: dict[str, AnnData] = dict(remaining)
        for k, v in incoming.items():
            ad = self._prepare_value(k, v, ref_pool)
            prepared[k] = ad
            ref_pool[k] = ad
        snapshot = dict(dict.items(self))
        dict.update(self, prepared)
        self._commit(owner, snapshot)

    def setdefault(self, key: str, default: Any = None) -> AnnData:
        if dict.__contains__(self, key):
            return dict.__getitem__(self, key)
        self[key] = default
        return dict.__getitem__(self, key)

    def __ior__(self, other: Mapping[str, Any]) -> "AlignedModDict":
        self.update(other)
        return self


class LongData(MuData):
    """``MuData`` subclass (``axis == 0``) for long-read single-cell transcriptomics.

    Parameters
    ----------
    data
        ``Mapping[str, AnnData]`` to construct from a modality dict,
        ``MuData`` / ``LongData`` to promote / view, or ``None`` for
        an empty container.
    catalog
        Optional :class:`TranscriptCatalog`. Stored on a top-level
        ``_catalog`` slot, not inside ``uns``. When promoting a
        ``MuData`` / ``LongData``, the source's catalog is preserved
        unless this argument overrides it.
    bam_path
        Optional BAM file path. When provided, populates
        ``obs[sample_col]`` for every cell with ``sample_name`` and
        adds a row to ``uns["bams"]``.
    sample_name
        Sample identifier for BAM provenance. Defaults to the BAM
        basename without its final extension when ``bam_path`` is
        provided.
    sample_col
        Column name on ``obs`` and on ``uns["bams"]`` for the
        sample-name mapping. Default ``"sample_name"``.
    as_view
        Internal: ``True`` only from :meth:`__getitem__` to construct
        sliced views.
    index
        Internal: slice index passed through to ``MuData._init_as_view``.
    """

    def __init__(
        self,
        data: Mapping[str, AnnData] | MuData | None = None,
        *,
        catalog: TranscriptCatalog | None = None,
        bam_path: str | os.PathLike[str] | None = None,
        sample_name: str | None = None,
        sample_col: str = "sample_name",
        as_view: bool = False,
        index=None,
        **kwargs,
    ) -> None:
        if as_view:
            if data is None:
                raise ValueError("as_view=True requires a parent LongData.")
            with _quiet_mudata():
                super().__init__(data, as_view=True, index=index)
            aligned_view_mod = AlignedModDict(self)
            dict.update(aligned_view_mod, self._mod)
            self._mod = aligned_view_mod
            self._catalog = getattr(data, "_catalog", None)
            return

        axis = kwargs.pop("axis", 0)
        if axis != 0:
            raise ValueError(
                f"LongData requires axis=0 (shared cells across modalities), got axis={axis!r}."
            )

        src_catalog: TranscriptCatalog | None = None

        if isinstance(data, MuData):
            if kwargs:
                raise TypeError(
                    f"Unexpected keyword argument(s) when promoting MuData: {sorted(kwargs)!r}."
                )
            src_axis = getattr(data, "_axis", 0)
            if src_axis != 0:
                raise ValueError(
                    f"cannot promote MuData to LongData: expected axis=0, got axis={src_axis!r}."
                )
            self._validate_shared_cells(data.mod, global_obs=data.obs_names)
            src_catalog = getattr(data, "_catalog", None)
            mods = {
                k: (v.copy() if v.is_view else v)
                for k, v in data.mod.items()
            }
            self._init_parts(
                mods,
                obs=data.obs.copy(),
                var=data.var.copy(),
                obsm={k: v for k, v in data.obsm.items() if k not in mods},
                varm={k: v for k, v in data.varm.items() if k not in mods},
                obsp=dict(data.obsp),
                varp=dict(data.varp),
                obsmap=None,
                varmap=dict(data.varmap) if len(data.varmap) == len(mods) else None,
                uns=dict(data._uns),
            )
        elif isinstance(data, Mapping):
            if kwargs:
                raise TypeError(f"Unexpected keyword argument(s): {sorted(kwargs)!r}.")
            aligned = self._align_cells_in_dict(dict(data))
            ref_obs = (
                next(iter(aligned.values())).obs_names.copy()
                if aligned else pd.Index([], dtype="object")
            )
            var_names, varmap, _ = _build_var_maps(aligned)
            self._init_parts(
                aligned,
                obs=pd.DataFrame(index=ref_obs),
                var=pd.DataFrame(index=var_names),
                varmap=varmap,
            )
        elif data is None:
            if kwargs:
                raise TypeError(f"Unexpected keyword argument(s): {sorted(kwargs)!r}.")
            self._init_parts(
                {},
                obs=pd.DataFrame(index=pd.Index([], dtype="object")),
                var=pd.DataFrame(index=pd.Index([], dtype="object")),
            )
        else:
            raise TypeError(
                f"LongData expects a modality Mapping, MuData, or None; "
                f"got {type(data).__name__}."
            )

        self._catalog = None
        effective_catalog = catalog if catalog is not None else src_catalog
        if effective_catalog is not None:
            self.catalog = effective_catalog

        if "bams" in self.uns:
            _validate_bams(self)

        if sample_name is None and bam_path is None:
            return

        if self.n_obs == 0:
            raise ValueError(
                "Cannot annotate BAM provenance on an empty LongData "
                "(passed sample_name or bam_path with no cells)."
            )

        if sample_name is None:
            sample_name = Path(os.fspath(bam_path)).stem

        self._assign_sample(
            sample_col=sample_col,
            sample_name=sample_name,
            cells=None,
            overwrite=False,
        )
        if bam_path is not None:
            self.uns["bams"] = _combine_bams(
                [self.uns.get("bams"),
                 _bam_row(sample_col, sample_name, os.fspath(bam_path))]
            )

        _validate_bams(self)

    def _init_parts(
        self,
        mod: Mapping[str, AnnData],
        *,
        obs: pd.DataFrame,
        var: pd.DataFrame,
        obsm: Mapping[str, Any] | None = None,
        varm: Mapping[str, Any] | None = None,
        obsp: Mapping[str, Any] | None = None,
        varp: Mapping[str, Any] | None = None,
        obsmap: Mapping[str, np.ndarray] | None = None,
        varmap: Mapping[str, np.ndarray] | None = None,
        uns: Mapping[str, Any] | None = None,
    ) -> None:
        """Assemble all ``MuData`` / ``LongData`` slots directly with zero ``update()``."""
        self._init_common()
        self._axis = 0
        aligned_mod = AlignedModDict(self)
        dict.update(aligned_mod, mod)
        self._mod = aligned_mod
        self._obs = obs
        self._var = var

        n_obs = len(obs)
        default_obsmap, obsm_masks = _build_obs_maps(self._mod, n_obs)
        obsmap_store = dict(obsmap) if obsmap is not None else default_obsmap

        if varmap is not None:
            varmap_store = dict(varmap)
            varm_masks = {m: (np.asarray(mp) > 0).reshape(-1, 1) for m, mp in varmap_store.items()}
        else:
            _, varmap_store, varm_masks = _build_var_maps(self._mod)

        obsm_store = dict(obsm) if obsm is not None else {}
        obsm_store.update(obsm_masks)
        varm_store = dict(varm) if varm is not None else {}
        varm_store.update(varm_masks)

        self._obsm = AxisArrays(self, axis=0, store=obsm_store)
        self._obsp = PairwiseArrays(self, axis=0, store=dict(obsp) if obsp is not None else {})
        self._obsmap = ModalityMapAxisArrays(self, axis=0, store=obsmap_store)

        self._varm = AxisArrays(self, axis=1, store=varm_store)
        self._varp = PairwiseArrays(self, axis=1, store=dict(varp) if varp is not None else {})
        self._varmap = ModalityMapAxisArrays(self, axis=1, store=varmap_store)

        self._uns = dict(uns) if uns is not None else {}

    @classmethod
    def _from_parts(
        cls,
        mod: Mapping[str, AnnData],
        *,
        obs: pd.DataFrame,
        var: pd.DataFrame,
        obsm: Mapping[str, Any] | None = None,
        varm: Mapping[str, Any] | None = None,
        obsp: Mapping[str, Any] | None = None,
        varp: Mapping[str, Any] | None = None,
        obsmap: Mapping[str, np.ndarray] | None = None,
        varmap: Mapping[str, np.ndarray] | None = None,
        uns: Mapping[str, Any] | None = None,
        catalog: TranscriptCatalog | None = None,
    ) -> "LongData":
        """Fast internal factory for ``copy``, ``subset_obs``, ``concat``, and IO."""
        self = cls.__new__(cls)
        self._init_parts(
            mod,
            obs=obs,
            var=var,
            obsm=obsm,
            varm=varm,
            obsp=obsp,
            varp=varp,
            obsmap=obsmap,
            varmap=varmap,
            uns=uns,
        )
        self._catalog = None
        if catalog is not None:
            self.catalog = catalog
        return self

    def _init_as_actual(self, data: MuData) -> None:
        super()._init_as_actual(data)
        aligned_mod = AlignedModDict(self)
        dict.update(aligned_mod, data.mod)
        self._mod = aligned_mod
        self._catalog = getattr(data, "_catalog", None)

    @staticmethod
    def _align_cells_in_dict(
        mod: dict[str, AnnData],
    ) -> dict[str, AnnData]:
        """Validate unique shared cell sets and reorder per the first modality."""
        if not mod:
            return mod
        items = list(mod.items())
        for name, ad in items:
            if not isinstance(ad, AnnData):
                raise TypeError(
                    f"LongData modality {name!r} must be AnnData, got "
                    f"{type(ad).__name__}."
                )

        sizes = [(name, ad.n_obs) for name, ad in items]
        n_empty = sum(1 for _, n in sizes if n == 0)
        if 0 < n_empty < len(sizes):
            offenders = [name for name, n in sizes if n == 0]
            non_empty = [(name, n) for name, n in sizes if n > 0]
            raise ValueError(
                f"Modalities {offenders!r} are empty while others have "
                f"cells (e.g. {non_empty[0][0]!r}: {non_empty[0][1]} cells). "
                f"Every modality in LongData must contain the same cells."
            )
        ref_name, ref_ad = items[0]
        ref = ref_ad.obs_names
        _check_unique_obs(ref, label=f"modality {ref_name!r}")
        if len(ref) == 0:
            return mod
        for name, ad in items[1:]:
            if ad.obs_names.equals(ref):
                continue
            _check_same_cell_set(
                ad.obs_names, ref,
                cur_name=name, ref_name=ref_name,
                context="cannot construct LongData",
                hint=" Fix upstream barcodes before constructing LongData.",
            )
            mod[name] = _reorder_to_ref(ad, ref)
        return mod

    @staticmethod
    def _validate_shared_cells(
        mod: Mapping[str, AnnData],
        *,
        global_obs: pd.Index | None = None,
    ) -> None:
        """Verify a source ``MuData`` satisfies the shared-cell order invariant."""
        _assert_modalities_aligned(
            mod,
            global_obs=global_obs,
            context="cannot promote MuData to LongData",
            hint=(
                " Reindex the source modalities (and global obs) to a common "
                "cell order first, e.g. mdata.mod[k] = mdata.mod[k][ref_names].copy()."
            ),
        )

    def _reset_obs_empty(self) -> None:
        self._obs = pd.DataFrame(index=pd.Index([], dtype="object"))
        self._obsm = AxisArrays(self, axis=0, store={})
        self._obsp = PairwiseArrays(self, axis=0, store={})
        self._obsmap = ModalityMapAxisArrays(self, axis=0, store={})

    def _reset_var_empty(self) -> None:
        self._var = pd.DataFrame(index=pd.Index([], dtype="object"))
        self._varm = AxisArrays(self, axis=1, store={})
        self._varp = PairwiseArrays(self, axis=1, store={})
        self._varmap = ModalityMapAxisArrays(self, axis=1, store={})

    def _update_obs(self, *, check_aligned: bool) -> None:
        mod = dict(self._mod)
        if not mod:
            if self.n_obs > 0 or len(self._obsmap):
                self._reset_obs_empty()
            return

        if check_aligned:
            _assert_modalities_aligned(
                mod,
                context="LongData modalities are out of alignment",
                hint=(
                    " A modality was mutated in place without going through "
                    "ldata.mod[...] = ...; re-assign or call align_to() to repair."
                ),
            )

        new_idx = next(iter(mod.values())).obs_names
        old_idx = self._obs.index
        prev_mods = set(self._obsmap.keys())
        cur_mods = set(mod.keys())
        stale_mods = prev_mods - cur_mods
        obsmap, obsm_masks = _build_obs_maps(mod, len(new_idx))

        if len(old_idx) == 0:
            self._obs = pd.DataFrame(index=new_idx.copy())
            self._obsm = AxisArrays(self, axis=0, store=dict(obsm_masks))
            self._obsp = PairwiseArrays(self, axis=0, store={})
            self._obsmap = ModalityMapAxisArrays(self, axis=0, store=obsmap)
            return

        mode, pos = _classify_index_transition(old_idx, new_idx)
        if mode == "incompatible":
            raise NotImplementedError(
                "obs_names seem to have been renamed and filtered at the same time. "
                "There is no way to restore the order. Re-create the container from "
                "its modalities: LongData(ldata.mod)."
            )
        if mode == "same":
            for k in stale_mods:
                self._obsm.pop(k, None)
            self._obsmap.clear()
            self._obsmap.update(obsmap)
            for m, mask in obsm_masks.items():
                self._obsm[m] = mask
            return

        user_obsm = {
            k: v for k, v in self._obsm.items()
            if k not in cur_mods and k not in prev_mods
        }
        user_obsp = dict(self._obsp)

        if mode == "subset":
            assert pos is not None
            new_obs = self._obs.iloc[pos].copy()
            new_obsm = {k: _slice_axis_map(v, pos, new_idx) for k, v in user_obsm.items()}
            new_obsp = {k: _slice_pairwise_map(v, pos) for k, v in user_obsp.items()}
        else:
            # Pure barcode rename (same count, no positional match): keep rows positionally.
            new_obs = self._obs.copy()
            new_obs.index = new_idx.copy()
            new_obsm = {}
            for k, v in user_obsm.items():
                if isinstance(v, pd.DataFrame):
                    df_copy = v.copy()
                    df_copy.index = new_idx.copy()
                    new_obsm[k] = df_copy
                else:
                    new_obsm[k] = v
            new_obsp = user_obsp

        new_obsm.update(obsm_masks)
        self._obs = new_obs
        self._obsm = AxisArrays(self, axis=0, store=new_obsm)
        self._obsp = PairwiseArrays(self, axis=0, store=new_obsp)
        self._obsmap = ModalityMapAxisArrays(self, axis=0, store=obsmap)

    def update_obs(self) -> None:
        """Refresh global ``obs`` / ``obsm`` / ``obsp`` / ``obsmap`` atomically under
        the shared-cell invariant (immune to ``MuData._update_attr`` bugs)."""
        self._update_obs(check_aligned=True)

    def update_var(self) -> None:
        """Refresh global ``var`` / ``varm`` / ``varp`` / ``varmap`` atomically under
        ``pull_on_update=False``."""
        if not self._mod:
            if self.n_vars > 0 or len(self._varmap):
                self._reset_var_empty()
            return

        old_var_names = self._var.index.copy()
        prev_mods = set(self._varmap.keys())
        cur_mods = set(self._mod.keys())
        protected = prev_mods | cur_mods

        user_varm_keys = [k for k in self._varm.keys() if k not in protected]
        user_varp_keys = list(self._varp.keys())

        # Validate global varm/varp alignment BEFORE mutating any state so a
        # rejected modality addition leaves global var/varm/varp intact.
        mode = "none"
        pos: np.ndarray | None = None
        if user_varm_keys or user_varp_keys:
            candidate_var_names = pd.Index(
                np.concatenate([ad.var_names.to_numpy() for ad in self._mod.values()])
            )
            mode, pos = _classify_index_transition(old_var_names, candidate_var_names)
            if mode == "incompatible":
                keys = sorted(user_varm_keys + user_varp_keys)
                raise ValueError(
                    f"update_var: cannot align global varm/varp ({keys!r}) when "
                    f"adding or expanding variables ({len(old_var_names)} -> "
                    f"{len(candidate_var_names)} vars); clear global varm/varp "
                    f"first or recompute them after updating modalities."
                )

        saved_varm = {k: self._varm.pop(k) for k in user_varm_keys}
        saved_varp = {k: self._varp.pop(k) for k in user_varp_keys}
        for k in prev_mods - cur_mods:
            self._varm.pop(k, None)

        with _quiet_mudata():
            super().update_var()

        if mode == "none":
            return

        new_var_names = self._var.index
        if mode == "same":
            for k, v in saved_varm.items():
                self._varm[k] = v
            for k, v in saved_varp.items():
                self._varp[k] = v
        elif mode == "subset":
            assert pos is not None
            for k, v in saved_varm.items():
                self._varm[k] = _slice_axis_map(v, pos, new_var_names)
            for k, v in saved_varp.items():
                self._varp[k] = _slice_pairwise_map(v, pos)
        elif mode == "rename":
            for k, v in saved_varm.items():
                if isinstance(v, pd.DataFrame):
                    df_copy = v.copy()
                    df_copy.index = new_var_names.copy()
                    self._varm[k] = df_copy
                else:
                    self._varm[k] = v
            for k, v in saved_varp.items():
                self._varp[k] = v

    def update(self) -> None:
        """Validate shared-cell alignment first, then refresh global indices atomically."""
        mod = getattr(self, "_mod", None)
        if not mod:
            self._reset_obs_empty()
            self._reset_var_empty()
            return
        if isinstance(mod, AlignedModDict):
            _assert_modalities_aligned(
                dict(mod),
                context="LongData modalities are out of alignment",
                hint=(
                    " A modality was mutated in place without going through "
                    "ldata.mod[...] = ...; re-assign or call align_to() to repair."
                ),
            )
        # Pre-check obs transition BEFORE mutating global var state so a
        # rejected update leaves both obs and var untouched.
        if len(self._obs.index):
            new_obs_idx = next(iter(mod.values())).obs_names
            if _classify_index_transition(self._obs.index, new_obs_idx)[0] == "incompatible":
                raise NotImplementedError(
                    "obs_names seem to have been renamed and filtered at the same time. "
                    "There is no way to restore the order. Re-create the container from "
                    "its modalities: LongData(ldata.mod)."
                )
        self.update_var()
        self._update_obs(check_aligned=False)

    def _set_names(self, attr: str, axis: int, names) -> None:
        if attr == "obs":
            if isinstance(names, pd.Index):
                if not isinstance(names.name, (str, type(None))):
                    raise ValueError(
                        f"LongData expects .obs.index.name to be a string or None, "
                        f"got {type(names.name).__name__!r}."
                    )
                new_idx = names
            else:
                new_idx = pd.Index(names)
            _check_unique_obs(new_idx, label="obs_names")
            if len(new_idx) != self.n_obs:
                raise ValueError(
                    f"The length of provided obs_names ({len(new_idx)}) does not "
                    f"match n_obs ({self.n_obs})."
                )
            if self.is_view:
                self._init_as_actual(self.copy())
            self._obs.index = new_idx
            for ad in self._mod.values():
                ad.obs_names = new_idx.copy()
            for k, v in list(self._obsm.items()):
                if isinstance(v, pd.DataFrame):
                    v.index = new_idx
            return

        with _quiet_mudata():
            super()._set_names(attr, axis, names)

    @property
    def catalog(self) -> TranscriptCatalog | None:
        """The :class:`TranscriptCatalog`, or ``None`` if unset."""
        return self._catalog

    @catalog.setter
    def catalog(self, value: TranscriptCatalog | None) -> None:
        if value is None:
            self._catalog = None
            return
        if not isinstance(value, TranscriptCatalog):
            raise TypeError(
                f"catalog must be a TranscriptCatalog instance or None, "
                f"got {type(value).__name__}."
            )
        self._catalog = value

    @property
    def bams(self) -> pd.DataFrame | None:
        """The BAM-provenance table from ``uns["bams"]`` (reference, not copy)."""
        return self.uns.get("bams")

    @bams.setter
    def bams(self, value: pd.DataFrame | None) -> None:
        if value is None:
            self.uns.pop("bams", None)
            return
        _check_bams_table(value, obs_columns=self.obs.columns)
        self.uns["bams"] = value

    def add_bam(
        self,
        path: str | os.PathLike[str],
        *,
        sample_name: str,
        sample_col: str = "sample_name",
        cells: Iterable[str] | None = None,
        overwrite: bool = False,
    ) -> None:
        """Register a BAM file and tag cells with its ``sample_name``."""
        path_str = os.fspath(path)
        new_bams = _combine_bams(
            [self.uns.get("bams"), _bam_row(sample_col, sample_name, path_str)]
        )
        self._assign_sample(
            sample_col=sample_col,
            sample_name=sample_name,
            cells=cells,
            overwrite=overwrite,
        )
        self.uns["bams"] = new_bams
        _validate_bams(self)

    def update_bam_path(
        self,
        sample_name: str,
        path: str | os.PathLike[str],
        *,
        sample_col: str = "sample_name",
    ) -> None:
        """Rewrite the ``path`` for an existing ``(sample_col, sample_name)``."""
        if sample_col not in self.obs.columns:
            raise ValueError(
                f"update_bam_path: obs has no column {sample_col!r}. "
                f"Use add_bam(...) for the first registration."
            )
        bams = self.uns.get("bams")
        if bams is None:
            raise ValueError(
                "update_bam_path: uns['bams'] is empty. Use add_bam(...) "
                "for the first registration."
            )
        _check_bams_table(bams, obs_columns=self.obs.columns)
        mask = (bams["sample_col"] == sample_col) & (
            bams["sample_name"] == sample_name
        )
        n_matches = int(mask.sum())
        if n_matches == 0:
            raise ValueError(
                f"update_bam_path: uns['bams'] has no row for "
                f"(sample_col={sample_col!r}, sample_name={sample_name!r}). "
                f"Use add_bam(...) for the first registration."
            )
        if n_matches > 1:
            raise ValueError(
                f"update_bam_path: uns['bams'] has {n_matches} rows for "
                f"(sample_col={sample_col!r}, sample_name={sample_name!r}); "
                f"the (sample_col, sample_name) key must be unique."
            )
        updated = bams.copy()
        updated.loc[mask, "path"] = os.fspath(path)
        self.uns["bams"] = updated
        _validate_bams(self)

    def __getitem__(self, index):
        if isinstance(index, str):
            return self._mod[index]
        if _is_accessor(index):
            return super().__getitem__(index)
        return type(self)(self, as_view=True, index=index)

    def require(self, name: str) -> AnnData:
        """Return modality *name*, or raise ``ValueError`` listing present ones."""
        if name not in self._mod:
            raise ValueError(
                f"modality {name!r} not present in this LongData "
                f"(have: {sorted(self._mod.keys())})."
            )
        return self._mod[name]

    def subset_obs(self, index) -> "LongData":
        """Return a new :class:`LongData` holding only the selected cells.

        Modalities and global annotations are copied; the catalog is carried by
        reference and ``uns`` keeps its full tables.
        """
        if isinstance(index, str):
            raise TypeError(
                "subset_obs selects cells; a modality name goes to "
                "ldata[name]."
            )
        if isinstance(index, tuple):
            raise TypeError(
                "subset_obs selects cells only (1D obs index); use "
                "ldata[obs_idx, var_idx].copy() for 2D slicing."
            )
        view = self[index, :]
        out = view._copy(copy_catalog=False)
        out._catalog = self._catalog
        return out

    def align_to(self, reference: str) -> None:
        """Reorder every modality and global ``obs``/``obsm``/``obsp`` to
        ``mod[reference]``'s cell order."""
        ref_ad = self.require(reference)
        ref = ref_ad.obs_names
        _check_unique_obs(ref, label=f"align_to: reference modality {reference!r}")
        for name, ad in dict.items(self._mod):
            if ad.obs_names.equals(ref):
                continue
            _check_same_cell_set(
                ad.obs_names, ref,
                cur_name=name, ref_name=reference,
                context="align_to",
                hint=" Repair barcodes upstream first.",
            )
        for name, ad in list(dict.items(self._mod)):
            if not ad.obs_names.equals(ref):
                dict.__setitem__(self._mod, name, _reorder_to_ref(ad, ref))
        self.update()

    def mirror_catalog_columns(
        self,
        modality: str,
        columns: Iterable[str],
        *,
        table: str | None = None,
    ) -> None:
        """Copy catalog annotation columns onto a modality's ``var``."""
        if isinstance(columns, str):
            raise TypeError(
                "mirror_catalog_columns: columns must be an iterable of column "
                f"names, not a single str {columns!r} (pass [{columns!r}])."
            )
        table_name = table if table is not None else _CATALOG_TABLE_FOR_MOD.get(modality)
        if table_name is None:
            raise ValueError(
                f"mirror_catalog_columns: no catalog table backs modality "
                f"{modality!r} (have: {sorted(_CATALOG_TABLE_FOR_MOD)}; "
                f"pass table=... to override)."
            )
        if self._catalog is None:
            raise ValueError(
                "mirror_catalog_columns: this LongData has no catalog."
            )
        ad = self.require(modality)
        tbl = getattr(self._catalog, table_name, None)
        if tbl is None:
            raise ValueError(
                f"mirror_catalog_columns: catalog.{table_name} is absent."
            )
        cols = list(columns)
        missing = [c for c in cols if c not in tbl.columns]
        if missing:
            raise ValueError(
                f"mirror_catalog_columns: column(s) {missing!r} not in "
                f"catalog.{table_name}."
            )
        seq_cols = set(_TUPLE_COLS.get(table_name, ()))
        bad_seq = [c for c in cols if c in seq_cols]
        if bad_seq:
            raise ValueError(
                f"mirror_catalog_columns: sequence-valued column(s) {bad_seq!r} "
                f"stay on catalog.{table_name} (AnnData.var cannot serialize "
                f"sequence objects)."
            )
        for col in cols:
            ad.var[col] = tbl[col].reindex(ad.var_names)

    def _copy(self, *, copy_catalog: bool = True) -> "LongData":
        """Direct single-pass deep copy in memory (0 ``MuData.update()`` calls)."""
        mods = {k: v.copy() for k, v in self._mod.items()}
        obs_df = pd.DataFrame(self.obs.copy()) if self.is_view else self.obs.copy()
        var_df = pd.DataFrame(self.var.copy()) if self.is_view else self.var.copy()
        obsm = {
            k: _copy_mapping_value(v)
            for k, v in self.obsm.items()
            if k not in mods
        }
        varm = {
            k: _copy_mapping_value(v)
            for k, v in self.varm.items()
            if k not in mods
        }
        obsp = {k: _copy_mapping_value(v) for k, v in self.obsp.items()}
        varp = {k: _copy_mapping_value(v) for k, v in self.varp.items()}
        obsmap = {k: np.array(v, copy=True) for k, v in self.obsmap.items()}
        varmap = {k: np.array(v, copy=True) for k, v in self.varmap.items()}
        uns = deepcopy(self._uns)
        cat = None
        if copy_catalog and self._catalog is not None:
            cat = self._catalog.copy()
        return type(self)._from_parts(
            mods,
            obs=obs_df,
            var=var_df,
            obsm=obsm,
            varm=varm,
            obsp=obsp,
            varp=varp,
            obsmap=obsmap,
            varmap=varmap,
            uns=uns,
            catalog=cat,
        )

    def copy(self, *, copy_catalog: bool = True) -> "LongData":
        """Return an independent deep copy."""
        return self._copy(copy_catalog=copy_catalog)

    def write_h5lr(
        self,
        filename: str | os.PathLike[str],
        **kwargs: Any,
    ) -> None:
        """Write this :class:`LongData` to an ``.h5lr`` file."""
        from .io import write_h5lr

        write_h5lr(filename, self, **kwargs)

    write = write_h5lr

    def write_zarr(
        self,
        store: Any,
        **kwargs: Any,
    ) -> None:
        """Write this :class:`LongData` to a Zarr store."""
        from .io import write_zarr

        write_zarr(store, self, **kwargs)

    def write_h5mu(self, filename: str | os.PathLike[str] | None = None, **kwargs: Any) -> None:
        """Disabled on :class:`LongData` to prevent silently dropping ``catalog``."""
        raise TypeError(
            "LongData cannot be written via write_h5mu (which would drop "
            "ldata.catalog and write encoding-type='mudata'); use "
            "ldata.write_h5lr(...) or lrdata.write_h5lr(...) instead."
        )

    def __repr__(self) -> str:
        prefix = "View of " if self.is_view else ""
        lines = [
            f"{prefix}LongData object with n_obs x n_vars = {self.n_obs} x "
            f"{self.n_vars}",
        ]
        mod_keys = set(self._mod.keys())
        for attr in ("obs", "var", "uns", "obsm", "varm", "obsp", "varp"):
            obj = getattr(self, attr, None)
            if obj is None:
                continue
            keys = (
                list(obj.columns) if isinstance(obj, pd.DataFrame)
                else [k for k in obj.keys() if not (attr in ("obsm", "varm") and k in mod_keys)]
            )
            if keys:
                lines.append(f"  {attr}: {', '.join(repr(k) for k in keys)}")
        lines.append(
            f"  {len(self._mod)} modalit"
            f"{'y' if len(self._mod) == 1 else 'ies'}"
        )
        if self._mod:
            name_pad = max(len(name) for name in self._mod) + 1
            for name, ad in self._mod.items():
                lines.append(
                    f"    {name + ':':<{name_pad + 1}} "
                    f"{ad.n_obs} x {ad.n_vars}"
                )
        if self._catalog is not None:
            cat = self._catalog
            lines.append(
                f"  catalog: present ({len(cat.genes):,} genes, "
                f"{len(cat.transcripts):,} transcripts, "
                f"{len(cat.junctions):,} junctions)"
            )
        else:
            lines.append("  catalog: absent")
        if "bams" in self.uns and isinstance(self.uns["bams"], pd.DataFrame):
            lines.append(
                f"  bams: {len(self.uns['bams'])} row"
                f"{'' if len(self.uns['bams']) == 1 else 's'}"
            )
        return "\n".join(lines)

    def _assign_sample(
        self,
        *,
        sample_col: str,
        sample_name: str,
        cells: Iterable[str] | None,
        overwrite: bool,
    ) -> None:
        """Tag cells with ``sample_name`` in ``obs[sample_col]``."""
        if isinstance(cells, str):
            raise TypeError(
                f"add_bam: cells must be an iterable of obs_names, not a single str {cells!r}."
            )
        targets = self.obs.index if cells is None else pd.Index(list(cells))
        if cells is not None:
            missing = targets.difference(self.obs.index)
            if len(missing):
                raise ValueError(
                    f"add_bam: {len(missing)} cell(s) not in obs.index "
                    f"(e.g. {list(missing[:3])!r})."
                )
        if sample_col not in self.obs.columns:
            self.obs[sample_col] = pd.Series(
                [pd.NA] * self.n_obs, index=self.obs.index, dtype="object",
            )
        existing = self.obs.loc[targets, sample_col]
        conflict = existing.notna() & (existing.astype(object) != sample_name)
        if conflict.any() and not overwrite:
            bad = list(existing[conflict].index[:3])
            raise ValueError(
                f"obs[{sample_col!r}] already tags {int(conflict.sum())} "
                f"cell(s) with a value other than {sample_name!r} "
                f"(e.g. {bad!r}); pass overwrite=True (or clear "
                f"obs[{sample_col!r}]) to override."
            )
        col = self.obs[sample_col]
        if isinstance(col.dtype, pd.CategoricalDtype) and sample_name not in col.cat.categories:
            self.obs[sample_col] = col.cat.add_categories([sample_name])
        self.obs.loc[targets, sample_col] = sample_name


def _bam_row(sample_col: str, sample_name: str, path: str) -> pd.DataFrame:
    """One canonical ``uns["bams"]`` row as a 1-row DataFrame."""
    return pd.DataFrame(
        [{"sample_col": sample_col, "sample_name": sample_name, "path": path}],
        columns=list(_REQUIRED_BAM_COLUMNS),
    )


def _combine_bams(
    tables: list[pd.DataFrame | None],
) -> pd.DataFrame | None:
    """Combine BAM tables, enforcing ``(sample_col, sample_name) -> one path``."""
    present = [t for t in tables if t is not None and len(t)]
    if not present:
        return None
    all_rows = pd.concat(present, ignore_index=True)
    if all_rows[list(_REQUIRED_BAM_COLUMNS)].isna().any().any():
        raise ValueError(
            "bams contains missing (NA/None) values in required columns "
            f"{list(_REQUIRED_BAM_COLUMNS)!r}."
        )
    for col in _REQUIRED_BAM_COLUMNS:
        if (all_rows[col].astype(str).str.strip() == "").any():
            raise ValueError(
                f"bams contains blank/empty value(s) in required column {col!r}."
            )
    grouped = all_rows.groupby(
        ["sample_col", "sample_name"], as_index=False, sort=False, dropna=False,
    )["path"].agg(lambda paths: list(dict.fromkeys(paths)))
    bad = grouped[grouped["path"].apply(len) > 1]
    if not bad.empty:
        conflicts = [
            {"sample_col": r["sample_col"], "sample_name": r["sample_name"],
             "paths": r["path"]}
            for r in bad.head(3).to_dict(orient="records")
        ]
        raise ValueError(
            f"conflicting BAM paths: {len(bad)} (sample_col, sample_name) "
            f"key(s) map to more than one path; a key must map to exactly "
            f"one path (e.g. {conflicts!r}). Reconcile them (e.g. "
            f"update_bam_path) before combining."
        )
    grouped["path"] = grouped["path"].apply(lambda paths: paths[0])
    return grouped[list(_REQUIRED_BAM_COLUMNS)].reset_index(drop=True)


def _check_bams_table(bams, *, obs_columns) -> None:
    """Validate a candidate BAM table against the named ``obs`` columns."""
    if not isinstance(bams, pd.DataFrame):
        raise TypeError(
            f"bams must be a pandas DataFrame, got {type(bams).__name__}."
        )
    missing_cols = [c for c in _REQUIRED_BAM_COLUMNS if c not in bams.columns]
    if missing_cols:
        raise ValueError(
            f"bams is missing required column(s) {missing_cols!r}. "
            f"Required: {list(_REQUIRED_BAM_COLUMNS)!r}."
        )
    if bams[list(_REQUIRED_BAM_COLUMNS)].isna().any().any():
        raise ValueError(
            "bams contains missing (NA/None) values in required columns "
            f"{list(_REQUIRED_BAM_COLUMNS)!r}."
        )
    for col in _REQUIRED_BAM_COLUMNS:
        if (bams[col].astype(str).str.strip() == "").any():
            raise ValueError(
                f"bams contains blank/empty value(s) in required column {col!r}."
            )
    keys = bams[["sample_col", "sample_name"]]
    dup_mask = keys.duplicated(keep=False)
    if dup_mask.any():
        sample = bams.loc[dup_mask, ["sample_col", "sample_name"]].head(3)
        raise ValueError(
            f"bams has duplicate (sample_col, sample_name) keys "
            f"(e.g. {sample.to_dict(orient='records')!r}); the pair "
            f"must be unique."
        )
    named_cols = set(bams["sample_col"].unique())
    obs_set = set(obs_columns)
    missing_on_obs = sorted(named_cols - obs_set)
    if missing_on_obs:
        raise ValueError(
            f"bams references sample_col(s) {missing_on_obs!r} absent "
            f"from obs (obs has {sorted(obs_set)!r})."
        )


def _validate_bams(ldata: "LongData") -> None:
    """Validate ``ldata.uns["bams"]`` (no-op if absent)."""
    bams = ldata.uns.get("bams")
    if bams is None:
        return
    _check_bams_table(bams, obs_columns=ldata.obs.columns)
