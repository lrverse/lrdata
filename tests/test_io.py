"""Tests for ``lrdata._core.io``: ``.h5lr`` and Zarr serialization."""

from __future__ import annotations

import anndata
import mudata
import numpy as np
import pandas as pd
import pytest
import scipy.sparse as sp
from anndata import AnnData

from lrdata import LongData, read_h5lr, read_zarr, write_h5lr, write_zarr
from lrdata._core.io import _decode_list_cell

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


def test_round_trip(store, cell_names, minimal_catalog, assert_catalogs_equal):
    cat = minimal_catalog
    cat.cds = pd.DataFrame({"tx_id": ["tx1"], "chrom": "chr1", "start": [150], "end": [800], "strand": "+", "frame": "0"})
    cat.utr = pd.DataFrame({"tx_id": ["tx1"], "side": "5p", "chrom": "chr1", "start": [100], "end": [149]})
    cat.detect_events()
    n = len(cell_names)
    tx = AnnData(
        X=sp.csr_matrix(np.arange(2 * n, dtype=float).reshape(n, 2)),
        obs=pd.DataFrame(index=cell_names), var=pd.DataFrame(index=["tx1", "tx2"]),
    )
    tx.layers["counts"] = tx.X.copy()
    gene = AnnData(X=np.ones((n, 1)), obs=pd.DataFrame(index=cell_names), var=pd.DataFrame(index=["gene1"]))
    gene.obsm["spatial"] = np.arange(2 * n, dtype=float).reshape(n, 2)
    ldata = LongData({"transcript": tx, "gene": gene}, catalog=cat, bam_path="/data/A.bam")
    ldata.uns["note"] = {"k": 1}

    back = _round_trip(store, ldata)

    assert list(back.mod) == ["transcript", "gene"]
    np.testing.assert_array_equal(back["transcript"].X.toarray(), tx.X.toarray())
    np.testing.assert_array_equal(back["transcript"].layers["counts"].toarray(), tx.X.toarray())
    np.testing.assert_array_equal(back["gene"].obsm["spatial"], gene.obsm["spatial"])
    assert list(back.obs_names) == cell_names
    assert back.uns["note"]["k"] == 1
    pd.testing.assert_frame_equal(back.bams, ldata.bams)
    assert (back.obs["sample_name"] == "A").all()
    assert_catalogs_equal(back.catalog, cat)


def test_catalog_without_junctions_keeps_their_columns(store, gene_catalog, cell_names):
    cat = gene_catalog({"t1": [(100, 800)], "t2": [(900, 950)]})
    gene = AnnData(X=np.ones((len(cell_names), 1)), obs=pd.DataFrame(index=cell_names),
                   var=pd.DataFrame(index=["G"]))
    back = _round_trip(store, LongData({"gene": gene}, catalog=cat))
    assert list(back.catalog.junctions.columns) == list(cat.junctions.columns)
    assert back.catalog.tx2junctions.shape == (2, 0)


def test_plain_mudata_store_is_rejected(store, gene_adata):
    write, read, path = store
    with mudata.set_options(pull_on_update=False):
        mdata = mudata.MuData({"gene": gene_adata})
        getattr(mdata, "write_h5mu" if path.suffix == ".h5lr" else "write_zarr")(path)
    with pytest.raises(ValueError, match="expected encoding-type 'lrdata'"):
        read(path)


def test_bams_are_validated_on_read(store, gene_adata):
    ldata = LongData({"gene": gene_adata}, bam_path="/A.bam")
    ldata.bams.loc[0, "sample_col"] = "ghost"  # the live reference bypasses validation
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


def test_list_cells_decode_from_every_stored_form():
    # Stores written before gene_ids_all became list-valued hold pipe-joined strings.
    assert _decode_list_cell(["a", "b"]) == ["a", "b"]
    assert _decode_list_cell('["a", "b"]') == ["a", "b"]
    assert _decode_list_cell("a|b") == ["a", "b"]
    assert _decode_list_cell("a") == ["a"]
    assert _decode_list_cell("") == []
    assert _decode_list_cell(float("nan")) == []
