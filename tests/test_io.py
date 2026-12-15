"""Tests for ``lrdata._core.io``: ``.h5lr``, Zarr v2/v3, disk Categorical encoding, and ``read_catalog``."""

from __future__ import annotations

import anndata
import h5py
import mudata
import numpy as np
import pandas as pd
import pytest
import scipy.sparse as sp
import zarr
from anndata import AnnData

import lrdata
from lrdata import LongData, read_catalog, read_h5lr, read_zarr, write_h5lr, write_zarr
from lrdata._core.io import _decode_tuple_cell

_BACKENDS = {"h5lr": (write_h5lr, read_h5lr), "zarr": (write_zarr, read_zarr)}


@pytest.fixture(params=sorted(_BACKENDS))
def store(request, tmp_path):
    """``(write, read, path)`` for one backend."""
    write, read = _BACKENDS[request.param]
    return write, read, tmp_path / f"ldata.{request.param}"


def _round_trip(store, ldata):
    write, read, path = store
    write(path, ldata)
    return read(path)


def _rich_ldata(cell_names, minimal_catalog):
    cat = minimal_catalog.copy()
    cat.cds = pd.DataFrame({"tx_id": ["tx1"], "chrom": "chr1", "start": [150], "end": [800], "strand": "+", "frame": "0"})
    cat.utr = pd.DataFrame({"tx_id": ["tx1"], "side": "5p", "chrom": "chr1", "start": [100], "end": [149]})
    cat.detect_events(include_transcripts=True)
    n = len(cell_names)
    tx = AnnData(
        X=sp.csr_matrix(np.arange(2 * n, dtype=float).reshape(n, 2)),
        obs=pd.DataFrame({"cell_tag": [f"t{i}" for i in range(n)]}, index=cell_names),
        var=pd.DataFrame({"tx_note": ["a", "b"]}, index=["tx1", "tx2"]),
    )
    tx.layers["counts"] = tx.X.copy()
    gene = AnnData(X=np.arange(1.0, n + 1).reshape(n, 1), obs=pd.DataFrame(index=cell_names), var=pd.DataFrame(index=["gene1"]))
    gene.obsm["spatial"] = np.arange(2 * n, dtype=float).reshape(n, 2)
    gene.raw = gene.copy()
    ldata = LongData({"transcript": tx, "gene": gene}, catalog=cat, bam_path="/data/A.bam")
    ldata.obsm["int_emb"] = np.arange(2 * n, dtype=np.int64).reshape(n, 2)
    ldata.obsm["meta_df"] = pd.DataFrame({"cnt": np.arange(n, dtype=np.int64)}, index=cell_names)
    ldata.obsp["knn"] = sp.diags(np.arange(1.0, n + 1), format="csr")
    ldata.uns["note"] = {"k": 1}
    return ldata


def test_round_trip_preserves_types_raw_and_does_not_mutate(store, cell_names, minimal_catalog, assert_catalogs_equal):
    ldata = _rich_ldata(cell_names, minimal_catalog)
    before_obs_dtype = ldata["transcript"].obs["cell_tag"].dtype
    before_var_dtype = ldata["transcript"].var["tx_note"].dtype

    back = _round_trip(store, ldata)

    # Writing must not mutate caller modality obs/var dtypes in place.
    assert ldata["transcript"].obs["cell_tag"].dtype == before_obs_dtype
    assert ldata["transcript"].var["tx_note"].dtype == before_var_dtype

    assert list(back.mod) == ["transcript", "gene"]
    np.testing.assert_array_equal(back["transcript"].X.toarray(), ldata["transcript"].X.toarray())
    np.testing.assert_array_equal(back["transcript"].layers["counts"].toarray(), ldata["transcript"].X.toarray())
    np.testing.assert_array_equal(back["gene"].obsm["spatial"], ldata["gene"].obsm["spatial"])
    np.testing.assert_array_equal(back["gene"].raw.X, ldata["gene"].raw.X)
    assert back.obsm["int_emb"].dtype == np.int64
    assert back.obsm["meta_df"]["cnt"].dtype == np.int64
    assert sp.issparse(back.obsp["knn"])
    np.testing.assert_array_equal(back.obsp["knn"].diagonal(), np.arange(1.0, len(cell_names) + 1))
    assert list(back.obs_names) == cell_names
    assert back.uns["note"]["k"] == 1
    pd.testing.assert_frame_equal(back.bams, ldata.bams)
    assert (back.obs["sample_name"] == "A").all()
    assert_catalogs_equal(back.catalog, ldata.catalog)
    # In-memory catalog columns remain plain strings after disk Categorical decode.
    assert not isinstance(back.catalog.exons["tx_id"].dtype, pd.CategoricalDtype)
    assert not isinstance(back.catalog.transcripts["gene_id"].dtype, pd.CategoricalDtype)


def test_disk_categorical_encoding_attrs_and_read_catalog(store, cell_names, minimal_catalog, assert_catalogs_equal):
    write, read, path = store
    ldata = _rich_ldata(cell_names, minimal_catalog)
    write(path, ldata)

    if path.suffix == ".h5lr":
        with h5py.File(path, "r") as f:
            assert f.attrs["encoding-type"] == "lrdata"
            assert f.attrs["encoding-version"] == "0.1.0"
            assert f.attrs["encoder"] == "lrdata"
            assert f.attrs["encoder-version"] == lrdata.__version__
            assert f["catalog"].attrs["encoding-type"] == "lrdata-catalog"
            assert f["catalog/exons/tx_id"].attrs["encoding-type"] == "categorical"
            assert f["catalog/junctions/gene_ids_all"].attrs["encoding-type"] == "categorical"
    else:
        g = zarr.open_group(str(path), mode="r")
        assert g.attrs["encoding-type"] == "lrdata"
        assert g.attrs["encoding-version"] == "0.1.0"
        assert g.attrs["encoder-version"] == lrdata.__version__
        assert g["catalog"].attrs["encoding-type"] == "lrdata-catalog"
        assert g["catalog"]["exons"]["tx_id"].attrs["encoding-type"] == "categorical"

    cat_only = read_catalog(path)
    assert_catalogs_equal(cat_only, ldata.catalog)

    no_cat = read(path, read_catalog=False)
    assert no_cat.catalog is None
    assert no_cat.n_obs == len(cell_names)


def test_zarr_v2_v3_memory_store_and_open_group(tmp_path, cell_names, minimal_catalog, assert_catalogs_equal):
    ldata = _rich_ldata(cell_names, minimal_catalog)
    for fmt in (2, 3):
        p = tmp_path / f"v{fmt}.zarr"
        write_zarr(p, ldata, zarr_format=fmt)
        back = read_zarr(p)
        assert_catalogs_equal(back.catalog, ldata.catalog)
        g = zarr.open_group(str(p), mode="r")
        assert_catalogs_equal(read_zarr(g).catalog, ldata.catalog)
        assert_catalogs_equal(read_catalog(g), ldata.catalog)

    mem = zarr.storage.MemoryStore()
    write_zarr(mem, ldata)
    back_mem = read_zarr(mem)
    assert_catalogs_equal(back_mem.catalog, ldata.catalog)
    assert_catalogs_equal(read_catalog(mem), ldata.catalog)


def test_h5lr_extra_group_partial_mod_order_and_catalog_attr_check(tmp_path, gene_adata, transcript_adata, minimal_catalog):
    ldata = LongData({"gene": gene_adata, "transcript": transcript_adata}, catalog=minimal_catalog)
    path = tmp_path / "edge.h5lr"
    write_h5lr(path, ldata)

    with h5py.File(path, "r+") as f:
        f.create_group("extra_custom_group")
        f["mod"].attrs["mod-order"] = ["transcript"]  # omits "gene" -> must still be kept

    back = read_h5lr(path)
    assert list(back.mod) == ["transcript", "gene"]

    with h5py.File(path, "r+") as f:
        del f["catalog"].attrs["encoding-type"]
    with pytest.raises(ValueError, match="expected encoding-type 'lrdata-catalog'"):
        read_catalog(path)


def test_use_sparse_array_on_read_keeps_csr_matrix(tmp_path, cell_names, minimal_catalog):
    ldata = _rich_ldata(cell_names, minimal_catalog)
    path = tmp_path / "sparr.h5lr"
    write_h5lr(path, ldata)
    with anndata.settings.override(use_sparse_array_on_read=True):
        back = read_h5lr(path)
    assert isinstance(back.catalog.tx2junctions, sp.csr_matrix)
    assert back.catalog.get_junctions("tx1") == ["chr1:201-399:+", "chr1:501-699:+"]


def test_catalog_without_junctions_keeps_their_columns(store, gene_catalog, cell_names):
    cat = gene_catalog({"t1": [(100, 800)], "t2": [(900, 950)]})
    gene = AnnData(X=np.ones((len(cell_names), 1)), obs=pd.DataFrame(index=cell_names),
                   var=pd.DataFrame(index=["G"]))
    back = _round_trip(store, LongData({"gene": gene}, catalog=cat))
    assert list(back.catalog.junctions.columns) == list(cat.junctions.columns)
    assert back.catalog.tx2junctions.shape == (2, 0)


def test_plain_mudata_store_is_rejected(store, gene_adata):
    write, read, path = store
    ctx = (
        mudata.settings.override(pull_on_update=False)
        if hasattr(mudata, "settings")
        else mudata.set_options(pull_on_update=False)
    )
    with ctx:
        mdata = mudata.MuData({"gene": gene_adata})
        getattr(mdata, "write_h5mu" if path.suffix == ".h5lr" else "write_zarr")(path)
    with pytest.raises(ValueError, match="expected encoding-type 'lrdata'"):
        read(path)


def test_bams_are_validated_on_read(store, gene_adata):
    ldata = LongData({"gene": gene_adata}, bam_path="/A.bam")
    ldata.bams.loc[0, "sample_col"] = "ghost"  # live reference bypasses setter
    with pytest.raises(ValueError, match=r"sample_col\(s\) \['ghost'\] absent from obs"):
        _round_trip(store, ldata)


def test_nullable_strings_are_written_without_changing_the_setting(store, gene_adata):
    ldata = LongData({"gene": gene_adata})
    ldata.obs["label"] = pd.array(["L1", "L2", None, "L1", None, "L3"], dtype="string")
    before = anndata.settings.allow_write_nullable_strings
    back = _round_trip(store, ldata)
    assert anndata.settings.allow_write_nullable_strings == before
    assert back.obs["label"].astype(object).where(back.obs["label"].notna(), None).tolist() == [
        "L1", "L2", None, "L1", None, "L3",
    ]


def test_missing_file_raises(tmp_path):
    with pytest.raises(FileNotFoundError):
        read_h5lr(tmp_path / "nonexistent.h5lr")
    with pytest.raises(FileNotFoundError):
        read_catalog(tmp_path / "nonexistent.h5lr")


def test_tuple_cells_decode_from_canonical_forms():
    assert _decode_tuple_cell(("a", "b")) == ("a", "b")
    assert _decode_tuple_cell(["a", "b"]) == ("a", "b")
    assert _decode_tuple_cell('["a", "b"]') == ("a", "b")
    assert _decode_tuple_cell("[]") == ()
    assert _decode_tuple_cell("") == ()
    assert _decode_tuple_cell(pd.NA) == ()
    assert _decode_tuple_cell(float("nan")) == ()
    with pytest.raises(ValueError, match="Expected JSON list"):
        _decode_tuple_cell('{"a": 1}')
