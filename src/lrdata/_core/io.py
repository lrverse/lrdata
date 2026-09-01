"""Native ``.h5lr`` and Zarr IO for :class:`LongData`.

The MuData layer follows the ``.h5mu`` layout and adds a top-level catalog
group when ``ldata.catalog`` is present. BAM provenance remains an ordinary
``/uns/bams`` DataFrame.
"""

from __future__ import annotations

import json
import os
from contextlib import contextmanager
from pathlib import Path
from typing import Any

import anndata
import h5py
import pandas as pd
import zarr
from anndata.io import read_elem, write_elem
from mudata import MuData

from .catalog import TranscriptCatalog
from .longdata import LongData, _validate_bams
from .options import _quiet_mudata

_LIST_COLS: dict[str, tuple[str, ...]] = {
    "events": ("inclusion_junctions", "exclusion_junctions"),
    "junctions": ("gene_ids_all",),
}


@contextmanager
def _allow_nullable_strings():
    """Temporarily allow ``anndata.io.write_elem`` to serialize nullable strings.

    ``anndata`` 0.12 rejects ``pd.StringDtype`` columns during writing
    by default. Catalogs / BAM tables that pass through scLR readers
    may carry such dtypes; the lrdata IO layer toggles the setting
    locally so users never have to flip it themselves.
    """
    old = anndata.settings.allow_write_nullable_strings
    anndata.settings.allow_write_nullable_strings = True
    try:
        yield
    finally:
        anndata.settings.allow_write_nullable_strings = old


def _write_lrdata(group, ldata: LongData, **kwargs: Any) -> None:
    """Write a :class:`LongData` into an open h5py/zarr ``group``.

    The single content core shared by :func:`write_h5lr` and
    :func:`write_zarr`, which differ only in how they open the backing
    store. Callers must already be inside :func:`_allow_nullable_strings`.
    """
    _write_mudata_layer(group, ldata, **kwargs)
    if ldata._catalog is not None:
        _write_catalog(group.require_group("catalog"), ldata._catalog, **kwargs)
    group.attrs["encoding-type"] = "lrdata"
    group.attrs["encoder"] = "lrdata"


def _read_lrdata(group, *, source: str) -> LongData:
    """Read a :class:`LongData` from an open h5py/zarr ``group``.

    The single content core shared by :func:`read_h5lr` and
    :func:`read_zarr`, which differ only in how they open the backing
    store. ``source`` names the calling function for error messages.

    Raises
    ------
    ValueError
        Root ``encoding-type`` is not ``"lrdata"``.
    """
    enc = _attr_str(group.attrs.get("encoding-type"))
    if enc != "lrdata":
        raise ValueError(
            f"{source}: expected encoding-type 'lrdata', got {enc!r}. "
            f"Use the matching mudata reader for plain MuData stores."
        )
    d = _read_mudata_layer(group)
    catalog = _read_catalog(group["catalog"]) if "catalog" in group else None
    with _quiet_mudata():
        mu = MuData._init_from_dict_(**d)
    ldata = LongData(mu, catalog=catalog)
    _validate_bams(ldata)
    return ldata


def write_h5lr(
    filename: str | os.PathLike[str],
    ldata: LongData,
    **kwargs: Any,
) -> None:
    """Write a :class:`LongData` to ``.h5lr``.

    Parameters
    ----------
    filename
        Destination path.
    ldata
        The :class:`LongData` to serialize.
    **kwargs
        Forwarded to :func:`anndata.io.write_elem` as
        ``dataset_kwargs`` (chunking, compression, etc.).
    """
    filename = os.fspath(filename)
    with _allow_nullable_strings(), h5py.File(filename, "w") as f:
        _write_lrdata(f, ldata, **kwargs)


def read_h5lr(filename: str | os.PathLike[str]) -> LongData:
    """Read a ``.h5lr`` file written by :func:`write_h5lr`.

    Parameters
    ----------
    filename
        Path to a native ``.h5lr`` file.

    Returns
    -------
    LongData
        The deserialized object.

    Raises
    ------
    FileNotFoundError
        ``filename`` does not exist.
    ValueError
        Root ``encoding-type`` is not ``"lrdata"``.
    """
    filename = os.fspath(filename)
    if not Path(filename).exists():
        raise FileNotFoundError(f"read_h5lr: {filename}")
    with h5py.File(filename, "r") as f:
        return _read_lrdata(f, source="read_h5lr")


def write_zarr(
    store: str | os.PathLike[str],
    ldata: LongData,
    **kwargs: Any,
) -> None:
    """Write a :class:`LongData` to a Zarr store.

    Parameters
    ----------
    store
        Destination store path.
    ldata
        The :class:`LongData` to serialize.
    **kwargs
        Forwarded to :func:`anndata.io.write_elem` as
        ``dataset_kwargs``.
    """
    if isinstance(store, Path):
        store = str(store)
    with _allow_nullable_strings():
        f = zarr.open(store, mode="w")
        _write_lrdata(f, ldata, **kwargs)


def read_zarr(store: str | os.PathLike[str]) -> LongData:
    """Read a Zarr store written by :func:`write_zarr`.

    Parameters
    ----------
    store
        Path to a native ``lrdata`` Zarr store.

    Returns
    -------
    LongData
        The deserialized object.

    Raises
    ------
    ValueError
        Root ``encoding-type`` is not ``"lrdata"``.
    """
    if isinstance(store, Path):
        store = str(store)
    f = zarr.open(store, mode="r")
    return _read_lrdata(f, source="read_zarr")


def _attr_str(value) -> str | None:
    if value is None:
        return None
    if isinstance(value, bytes):
        return value.decode()
    return str(value)


def _write_mudata_layer(f, mdata: MuData, **kwargs: Any) -> None:
    """Mirror ``mudata._core.io._write_h5mu`` content layout.

    We do not set the root ``encoding-type`` here — the caller writes
    ``"lrdata"`` after this returns. Modality groups still get
    ``encoding-type="anndata"`` so they are readable by plain
    :func:`anndata.io.read_elem`.
    """
    dataset_kwargs = kwargs
    write_elem(
        f, "obs",
        mdata.strings_to_categoricals(mdata.obs.copy()),
        dataset_kwargs=dataset_kwargs,
    )
    write_elem(
        f, "var",
        mdata.strings_to_categoricals(mdata.var.copy()),
        dataset_kwargs=dataset_kwargs,
    )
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
        adata.strings_to_categoricals()
        write_elem(mod, k, adata, dataset_kwargs=dataset_kwargs)

    mod.attrs["mod-order"] = list(mdata.mod.keys())


def _read_mudata_layer(f) -> dict[str, Any]:
    """Read the MuData layer into a dict suitable for ``MuData._init_from_dict_``."""
    d: dict[str, Any] = {}
    for k in f.keys():
        if k == "catalog":
            continue
        if k == "mod":
            mods: dict[str, Any] = {}
            gmods = f[k]
            for m in gmods.keys():
                mods[m] = read_elem(gmods[m])
            mod_order = gmods.attrs.get("mod-order")
            if mod_order is not None:
                mod_order = [_attr_str(x) for x in mod_order]
                if all(m in mods for m in mod_order):
                    mods = {name: mods[name] for name in mod_order}
            d["mod"] = mods
        else:
            d[k] = read_elem(f[k])
    if "axis" in f.attrs:
        d["axis"] = int(f.attrs["axis"])
    return d


def _write_catalog(group, catalog: TranscriptCatalog, **kwargs: Any) -> None:
    """Serialize a :class:`TranscriptCatalog` under ``group``.

    Layout::

        group/
        ├── attrs:
        │   └── encoding-type = "lrdata-catalog"
        ├── genes / transcripts / exons / junctions   (required)
        ├── cds / utr / events                        (optional)
        └── tx2junctions                              (sparse CSR)
    """
    group.attrs["encoding-type"] = "lrdata-catalog"

    dataset_kwargs = kwargs
    write_elem(group, "genes", catalog.genes, dataset_kwargs=dataset_kwargs)
    write_elem(
        group, "transcripts", catalog.transcripts, dataset_kwargs=dataset_kwargs,
    )
    write_elem(group, "exons", catalog.exons, dataset_kwargs=dataset_kwargs)
    write_elem(
        group, "junctions",
        _encode_list_cols(catalog.junctions, _LIST_COLS["junctions"]),
        dataset_kwargs=dataset_kwargs,
    )
    if catalog.cds is not None:
        write_elem(group, "cds", catalog.cds, dataset_kwargs=dataset_kwargs)
    if catalog.utr is not None:
        write_elem(group, "utr", catalog.utr, dataset_kwargs=dataset_kwargs)
    if catalog.events is not None:
        write_elem(
            group, "events",
            _encode_list_cols(catalog.events, _LIST_COLS["events"]),
            dataset_kwargs=dataset_kwargs,
        )
    write_elem(
        group, "tx2junctions", catalog.tx2junctions,
        dataset_kwargs=dataset_kwargs,
    )


def _encode_list_cols(df: pd.DataFrame, cols: tuple[str, ...]) -> pd.DataFrame:
    """JSON-encode list-valued columns so ``anndata.io`` can write them.

    The catalog holds Python lists in ``events.inclusion_junctions`` /
    ``exclusion_junctions`` and ``junctions.gene_ids_all`` — anndata's
    vlen-string writer can't convert them. Cells are normalised through
    :func:`_decode_list_cell` first, so a legacy value already in memory
    is written correctly rather than corrupted.
    """
    out = df.copy()
    for col in cols:
        if col in out.columns:
            out[col] = out[col].map(lambda v: json.dumps(_decode_list_cell(v)))
    return out


def _decode_list_cols(df: pd.DataFrame, cols: tuple[str, ...]) -> pd.DataFrame:
    """Reverse of :func:`_encode_list_cols`.

    Also migrates stores written before ``gene_ids_all`` became
    list-valued: a legacy pipe-joined string decodes to its token list.
    """
    out = df.copy()
    for col in cols:
        if col in out.columns:
            out[col] = out[col].map(_decode_list_cell)
    return out


def _decode_list_cell(v) -> list:
    if isinstance(v, list):
        return v
    if isinstance(v, str) and v.startswith("["):
        return json.loads(v)
    if isinstance(v, str) and v:
        return v.split("|")
    return []


def _read_catalog(group) -> TranscriptCatalog:
    genes = read_elem(group["genes"])
    transcripts = read_elem(group["transcripts"])
    exons = read_elem(group["exons"])
    junctions = _decode_list_cols(
        read_elem(group["junctions"]), _LIST_COLS["junctions"],
    )
    tx2junctions = read_elem(group["tx2junctions"])
    cds = read_elem(group["cds"]) if "cds" in group else None
    utr = read_elem(group["utr"]) if "utr" in group else None
    events = (
        _decode_list_cols(read_elem(group["events"]), _LIST_COLS["events"])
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
