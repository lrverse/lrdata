"""Native ``.h5lr`` and Zarr I/O for :class:`LongData` and :class:`TranscriptCatalog`.

The MuData layer follows the ``.h5mu`` layout (each modality keeps
``encoding-type="anndata"``) and adds a top-level ``/catalog`` group when
``ldata.catalog`` is present. Root attributes carry ``encoding-type="lrdata"``,
``encoding-version="0.1.0"``, ``encoder="lrdata"``, and ``encoder-version``.

High-redundancy catalog columns are dictionary-encoded as ``pd.Categorical`` on
disk and decoded back to shared interned-string arrays on read, combining small
file size and fast I/O with plain string semantics in memory.
"""

from __future__ import annotations

import inspect
import json
import os
import warnings
from collections.abc import Mapping, MutableMapping
from pathlib import Path
from typing import Any

import anndata
import h5py
import numpy as np
import pandas as pd
import scipy.sparse as sp
import zarr
from anndata import AnnData
from anndata.io import read_elem, write_elem
from mudata import MuData

from .._version import __version__
from ._tables import _DISK_CAT_COLS, _TUPLE_COLS
from .catalog import TranscriptCatalog
from .longdata import LongData, _assert_modalities_aligned, _validate_bams

_ENCODING_VERSION = "0.1.0"
_ANNDATA_ENCODING_VERSION = "0.1.0"
_MUDATA_KEYS: frozenset[str] = frozenset({
    "obs", "var", "obsm", "varm", "obsp", "varp", "uns", "obsmap", "varmap", "mod",
})


def _attr_str(value: Any) -> str | None:
    if value is None:
        return None
    if isinstance(value, bytes):
        return value.decode()
    return str(value)


def _check_root_encoding(group: Any, *, source: str) -> None:
    enc = _attr_str(group.attrs.get("encoding-type"))
    if enc != "lrdata":
        raise ValueError(
            f"{source}: expected encoding-type 'lrdata', got {enc!r}. "
            f"Use the matching mudata reader for plain MuData stores."
        )


def _write_lrdata(
    group: h5py.Group | zarr.Group,
    ldata: LongData,
    **kwargs: Any,
) -> None:
    """Write a :class:`LongData` into an open h5py/zarr group."""
    _write_mudata_layer(group, ldata, **kwargs)
    if ldata._catalog is not None:
        _write_catalog(group.require_group("catalog"), ldata._catalog, **kwargs)
    group.attrs["encoding-type"] = "lrdata"
    group.attrs["encoding-version"] = _ENCODING_VERSION
    group.attrs["encoder"] = "lrdata"
    group.attrs["encoder-version"] = __version__


def _read_lrdata(
    group: h5py.Group | zarr.Group,
    *,
    source: str,
    read_catalog: bool = True,
) -> LongData:
    """Read a :class:`LongData` directly via :meth:`LongData._from_parts`."""
    _check_root_encoding(group, source=source)
    d = _read_mudata_layer(group)
    catalog = (
        _read_catalog(group["catalog"])
        if read_catalog and "catalog" in group
        else None
    )

    axis = d.get("axis", 0)
    if axis != 0:
        raise ValueError(f"{source}: LongData requires axis=0, got axis={axis!r}.")

    mods: dict[str, AnnData] = d.get("mod", {})
    obs = d.get("obs")
    var = d.get("var")
    if obs is None:
        ref = next(iter(mods.values())).obs_names.copy() if mods else pd.Index([], dtype="object")
        obs = pd.DataFrame(index=ref)
    if var is None:
        var_idx = (
            pd.Index(np.concatenate([ad.var_names.to_numpy() for ad in mods.values()]))
            if mods else pd.Index([], dtype="object")
        )
        var = pd.DataFrame(index=var_idx)

    _assert_modalities_aligned(
        mods,
        global_obs=obs.index if mods else None,
        context=source,
    )

    obsm_raw = d.get("obsm") or {}
    varm_raw = d.get("varm") or {}
    mod_keys = set(mods.keys())
    varmap_raw = d.get("varmap")

    obsm = {k: v for k, v in obsm_raw.items() if k not in mod_keys}
    varm = {k: v for k, v in varm_raw.items() if k not in mod_keys}
    varmap = (
        {m: varmap_raw[m] for m in mods}
        if varmap_raw is not None and set(varmap_raw.keys()) == mod_keys
        else None
    )

    ldata = LongData._from_parts(
        mods,
        obs=obs,
        var=var,
        obsm=obsm,
        varm=varm,
        obsp=d.get("obsp"),
        varp=d.get("varp"),
        obsmap=None,
        varmap=varmap,
        uns=d.get("uns"),
        catalog=catalog,
    )
    _validate_bams(ldata)
    return ldata


def write_h5lr(
    filename: str | os.PathLike[str],
    ldata: LongData,
    **kwargs: Any,
) -> None:
    """Write a :class:`LongData` to ``.h5lr`` (non-mutating on in-memory objects)."""
    with anndata.settings.override(allow_write_nullable_strings=True):
        with h5py.File(Path(filename), "w") as f:
            _write_lrdata(f, ldata, **kwargs)


def read_h5lr(
    filename: str | os.PathLike[str],
    *,
    read_catalog: bool = True,
) -> LongData:
    """Read a ``.h5lr`` file written by :func:`write_h5lr`.

    Parameters
    ----------
    filename
        Path to a native ``.h5lr`` file.
    read_catalog
        Whether to load ``/catalog`` when present (default ``True``). Pass
        ``False`` for fast matrix/metadata inspection without reading catalog
        tables.
    """
    filepath = Path(filename)
    if not filepath.exists():
        raise FileNotFoundError(f"read_h5lr: {filepath}")
    with h5py.File(filepath, "r") as f:
        return _read_lrdata(f, source="read_h5lr", read_catalog=read_catalog)


def _default_zarr_format() -> int:
    with warnings.catch_warnings():
        warnings.filterwarnings(
            "ignore", message="This setting will be removed", category=DeprecationWarning,
        )
        return int(getattr(anndata.settings, "zarr_write_format", 3))


def write_zarr(
    store: str | os.PathLike[str] | MutableMapping | Any,
    ldata: LongData,
    *,
    consolidate_metadata: bool = True,
    **kwargs: Any,
) -> None:
    """Write a :class:`LongData` to a Zarr store (path, ``Store``, or ``MutableMapping``)."""
    target = os.fspath(store) if isinstance(store, os.PathLike) else store
    zarr_format = kwargs.pop("zarr_format", _default_zarr_format())
    open_kwargs: dict[str, Any] = {"mode": "w"}
    if "zarr_format" in inspect.signature(zarr.open_group).parameters:
        open_kwargs["zarr_format"] = zarr_format

    with anndata.settings.override(allow_write_nullable_strings=True):
        f = zarr.open_group(target, **open_kwargs)
        _write_lrdata(f, ldata, **kwargs)
        if consolidate_metadata:
            with warnings.catch_warnings():
                warnings.filterwarnings(
                    "ignore",
                    message=r".*[Cc]onsolidated metadata.*",
                    category=UserWarning,
                )
                zarr.consolidate_metadata(f.store)


def read_zarr(
    store: str | os.PathLike[str] | MutableMapping | zarr.Group | Any,
    *,
    read_catalog: bool = True,
) -> LongData:
    """Read a Zarr store written by :func:`write_zarr`."""
    if isinstance(store, zarr.Group):
        f = store
    else:
        target = os.fspath(store) if isinstance(store, os.PathLike) else store
        f = zarr.open_group(target, mode="r")
    return _read_lrdata(f, source="read_zarr", read_catalog=read_catalog)


def read_catalog(
    store: str | os.PathLike[str] | h5py.Group | zarr.Group | MutableMapping | Any,
) -> TranscriptCatalog | None:
    """Read only ``/catalog`` from an ``.h5lr`` file or Zarr store without loading matrices."""
    if isinstance(store, (h5py.Group, zarr.Group)):
        _check_root_encoding(store, source="read_catalog")
        return _read_catalog(store["catalog"]) if "catalog" in store else None

    if isinstance(store, (str, os.PathLike)):
        path = Path(store)
        if not path.exists():
            raise FileNotFoundError(f"read_catalog: {path}")
        if path.is_dir():
            f = zarr.open_group(str(path), mode="r")
            _check_root_encoding(f, source="read_catalog")
            return _read_catalog(f["catalog"]) if "catalog" in f else None
        with h5py.File(path, "r") as f:
            _check_root_encoding(f, source="read_catalog")
            return _read_catalog(f["catalog"]) if "catalog" in f else None

    f = zarr.open_group(store, mode="r")
    _check_root_encoding(f, source="read_catalog")
    return _read_catalog(f["catalog"]) if "catalog" in f else None


def _write_modality(
    mod_group: h5py.Group | zarr.Group,
    mod: str,
    adata: AnnData,
    *,
    dataset_kwargs: Mapping[str, Any],
) -> None:
    """Write one ``AnnData`` modality without mutating the caller's ``obs``/``var``."""
    group = mod_group.require_group(mod)

    if adata.X is not None:
        write_elem(group, "X", adata.X, dataset_kwargs=dataset_kwargs)

    if adata.raw is not None:
        rawgrp = group.require_group("raw")
        rawgrp.attrs["encoding-type"] = "anndata"
        rawgrp.attrs["encoding-version"] = _ANNDATA_ENCODING_VERSION
        if adata.raw.X is not None:
            write_elem(rawgrp, "X", adata.raw.X, dataset_kwargs=dataset_kwargs)
        raw_var = adata.raw.var.copy()
        adata.strings_to_categoricals(raw_var)
        write_elem(rawgrp, "var", raw_var, dataset_kwargs=dataset_kwargs)
        write_elem(rawgrp, "varm", dict(adata.raw.varm), dataset_kwargs=dataset_kwargs)

    obs_out = adata.obs.copy()
    adata.strings_to_categoricals(obs_out)
    var_out = adata.var.copy()
    adata.strings_to_categoricals(var_out)
    write_elem(group, "obs", obs_out, dataset_kwargs=dataset_kwargs)
    write_elem(group, "var", var_out, dataset_kwargs=dataset_kwargs)
    write_elem(group, "obsm", dict(adata.obsm), dataset_kwargs=dataset_kwargs)
    write_elem(group, "varm", dict(adata.varm), dataset_kwargs=dataset_kwargs)
    write_elem(group, "obsp", dict(adata.obsp), dataset_kwargs=dataset_kwargs)
    write_elem(group, "varp", dict(adata.varp), dataset_kwargs=dataset_kwargs)
    write_elem(
        group,
        "layers",
        {k: v for k, v in adata.layers.items() if k is not None},
        dataset_kwargs=dataset_kwargs,
    )
    write_elem(group, "uns", dict(adata.uns), dataset_kwargs=dataset_kwargs)

    group.attrs["encoding-type"] = "anndata"
    group.attrs["encoding-version"] = _ANNDATA_ENCODING_VERSION
    group.attrs["encoder"] = "lrdata"
    group.attrs["encoder-version"] = __version__


def _write_mudata_layer(
    f: h5py.Group | zarr.Group,
    mdata: MuData,
    **kwargs: Any,
) -> None:
    """Write the MuData-compatible layer without mutating caller DataFrames."""
    dataset_kwargs = kwargs
    obs_out = mdata.obs.copy()
    mdata.strings_to_categoricals(obs_out)
    var_out = mdata.var.copy()
    mdata.strings_to_categoricals(var_out)
    write_elem(f, "obs", obs_out, dataset_kwargs=dataset_kwargs)
    write_elem(f, "var", var_out, dataset_kwargs=dataset_kwargs)
    write_elem(f, "obsm", dict(mdata.obsm), dataset_kwargs=dataset_kwargs)
    write_elem(f, "varm", dict(mdata.varm), dataset_kwargs=dataset_kwargs)
    write_elem(f, "obsp", dict(mdata.obsp), dataset_kwargs=dataset_kwargs)
    write_elem(f, "varp", dict(mdata.varp), dataset_kwargs=dataset_kwargs)
    write_elem(f, "uns", dict(mdata.uns), dataset_kwargs=dataset_kwargs)
    write_elem(f, "obsmap", dict(mdata.obsmap), dataset_kwargs=dataset_kwargs)
    write_elem(f, "varmap", dict(mdata.varmap), dataset_kwargs=dataset_kwargs)

    f.attrs["axis"] = mdata.axis

    mod = f.require_group("mod")
    for k, adata in mdata.mod.items():
        _write_modality(mod, k, adata, dataset_kwargs=dataset_kwargs)
    mod.attrs["mod-order"] = list(mdata.mod.keys())


def _read_mudata_layer(f: h5py.Group | zarr.Group) -> dict[str, Any]:
    """Read allowlisted MuData slots; preserve modalities missing from ``mod-order``."""
    d: dict[str, Any] = {}
    for k in f.keys():
        if k not in _MUDATA_KEYS:
            continue
        if k == "mod":
            gmods = f[k]
            mods: dict[str, AnnData] = {m: read_elem(gmods[m]) for m in gmods.keys()}
            mod_order = gmods.attrs.get("mod-order")
            if mod_order is not None:
                order_list = [_attr_str(x) for x in mod_order]
                ordered = [m for m in order_list if m in mods]
                ordered.extend(m for m in mods if m not in ordered)
                mods = {name: mods[name] for name in ordered}
            d["mod"] = mods
        else:
            d[k] = read_elem(f[k])
    if "axis" in f.attrs:
        d["axis"] = int(f.attrs["axis"])
    return d


def _encode_catalog_table(df: pd.DataFrame, name: str) -> pd.DataFrame:
    """Prepare a catalog table for disk: Categorical dictionary encoding + JSON tuples."""
    cat_cols = [c for c in _DISK_CAT_COLS.get(name, ()) if c in df.columns]
    tuple_cols = [c for c in _TUPLE_COLS.get(name, ()) if c in df.columns]
    if not cat_cols and not tuple_cols:
        return df

    out = df.copy(deep=False)
    n = len(out)
    if n > 0:
        for col in cat_cols:
            s = out[col]
            if not isinstance(s.dtype, pd.CategoricalDtype):
                raw = s.astype(object) if isinstance(s.dtype, pd.StringDtype) else s
                out[col] = pd.Categorical(raw)

    for col in tuple_cols:
        if n == 0:
            out[col] = pd.Series([], index=out.index, dtype="object")
            continue
        cache: dict[tuple[str, ...], str] = {}
        encoded: list[str] = []
        for v in out[col].to_numpy():
            key = v if isinstance(v, tuple) else tuple(v)
            s = cache.get(key)
            if s is None:
                s = json.dumps(list(key))
                cache[key] = s
            encoded.append(s)
        cat = pd.Categorical(encoded)
        out[col] = cat if len(cat.categories) < int(0.8 * n) else encoded
    return out


def _decode_tuple_cell(v: Any) -> tuple[str, ...]:
    if isinstance(v, tuple):
        return v
    if isinstance(v, (list, np.ndarray)):
        return tuple(v)
    if v is None or v is pd.NA or (isinstance(v, float) and np.isnan(v)):
        return ()
    if isinstance(v, str):
        if not v:
            return ()
        parsed = json.loads(v)
        if not isinstance(parsed, list):
            raise ValueError(f"Expected JSON list for catalog tuple cell, got {v!r}.")
        return tuple(parsed)
    raise TypeError(
        f"Cannot decode catalog tuple cell of type {type(v).__name__!r}."
    )


def _decode_catalog_table(df: pd.DataFrame, name: str) -> pd.DataFrame:
    """Decode disk Categorical columns back to shared-string arrays & parse JSON tuples."""
    n = len(df)
    for col in _DISK_CAT_COLS.get(name, ()):
        if col not in df.columns:
            continue
        s = df[col]
        if isinstance(s.dtype, pd.CategoricalDtype):
            if n == 0:
                df[col] = pd.Series([], index=df.index, dtype="object")
            else:
                cats = s.cat.categories.to_numpy(dtype=object)
                codes = s.cat.codes.to_numpy()
                if (codes >= 0).all():
                    df[col] = cats[codes]
                else:
                    vals = np.empty(n, dtype=object)
                    ok = codes >= 0
                    vals[ok] = cats[codes[ok]]
                    vals[~ok] = None
                    df[col] = vals

    if n > 0:
        for col in _TUPLE_COLS.get(name, ()):
            if col not in df.columns:
                continue
            s = df[col]
            if isinstance(s.dtype, pd.CategoricalDtype):
                decoded_cats = [_decode_tuple_cell(c) for c in s.cat.categories]
                codes = s.cat.codes.to_numpy().tolist()
                df[col] = [decoded_cats[c] if c >= 0 else () for c in codes]
            else:
                df[col] = [_decode_tuple_cell(v) for v in s.to_numpy()]
    return df


def _write_catalog(
    group: h5py.Group | zarr.Group,
    catalog: TranscriptCatalog,
    **kwargs: Any,
) -> None:
    """Serialize a :class:`TranscriptCatalog` under ``group``."""
    group.attrs["encoding-type"] = "lrdata-catalog"
    group.attrs["encoding-version"] = _ENCODING_VERSION

    dataset_kwargs = kwargs
    for name in ("genes", "transcripts", "exons", "junctions"):
        write_elem(
            group, name,
            _encode_catalog_table(getattr(catalog, name), name),
            dataset_kwargs=dataset_kwargs,
        )
    for name in ("cds", "utr", "events"):
        tbl = getattr(catalog, name)
        if tbl is not None:
            write_elem(
                group, name,
                _encode_catalog_table(tbl, name),
                dataset_kwargs=dataset_kwargs,
            )
    write_elem(
        group, "tx2junctions", catalog.tx2junctions,
        dataset_kwargs=dataset_kwargs,
    )


def _read_catalog(group: h5py.Group | zarr.Group) -> TranscriptCatalog:
    enc = _attr_str(group.attrs.get("encoding-type"))
    if enc != "lrdata-catalog":
        raise ValueError(
            f"read_catalog: expected encoding-type 'lrdata-catalog', got {enc!r}."
        )
    genes = _decode_catalog_table(read_elem(group["genes"]), "genes")
    transcripts = _decode_catalog_table(read_elem(group["transcripts"]), "transcripts")
    exons = _decode_catalog_table(read_elem(group["exons"]), "exons")
    junctions = _decode_catalog_table(read_elem(group["junctions"]), "junctions")
    tx2junctions = sp.csr_matrix(read_elem(group["tx2junctions"]))
    cds = _decode_catalog_table(read_elem(group["cds"]), "cds") if "cds" in group else None
    utr = _decode_catalog_table(read_elem(group["utr"]), "utr") if "utr" in group else None
    events = (
        _decode_catalog_table(read_elem(group["events"]), "events")
        if "events" in group
        else None
    )
    return TranscriptCatalog(
        genes=genes,
        transcripts=transcripts,
        exons=exons,
        junctions=junctions,
        tx2junctions=tx2junctions,
        cds=cds,
        utr=utr,
        events=events,
    )
