"""Tests for ``.h5lr`` / ``.zarr`` round-trip."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
import scipy.sparse as sp
from anndata import AnnData

from lrdata import LongData, read_h5lr, read_zarr, write_h5lr, write_zarr


class TestH5LR:
    def test_round_trip(self, gene_adata, tmp_path):
        ldata = LongData({"gene": gene_adata}, bam_path="/A.bam")
        p = tmp_path / "test.h5lr"
        write_h5lr(p, ldata)
        ldata2 = read_h5lr(p)
        assert ldata2.n_obs == ldata.n_obs
        assert list(ldata2.obs["sample_name"]) == list(ldata.obs["sample_name"])
        assert list(ldata2.bams["path"]) == ["/A.bam"]

    def test_round_trip_with_catalog(
        self, gene_adata, minimal_catalog, tmp_path, assert_catalogs_equal,
    ):
        ldata = LongData({"gene": gene_adata}, catalog=minimal_catalog)
        p = tmp_path / "test.h5lr"
        write_h5lr(p, ldata)
        ldata2 = read_h5lr(p)
        assert ldata2.catalog is not None
        assert_catalogs_equal(ldata2.catalog, minimal_catalog)

    def test_round_trip_with_events(
        self, gene_adata, minimal_catalog, tmp_path,
    ):
        minimal_catalog.detect_events(types=["SE"])
        ldata = LongData({"gene": gene_adata}, catalog=minimal_catalog)
        p = tmp_path / "test.h5lr"
        write_h5lr(p, ldata)
        ldata2 = read_h5lr(p)
        assert ldata2.catalog.events is not None
        assert len(ldata2.catalog.events) == len(minimal_catalog.events)

    def test_nullable_string_columns(self, gene_adata, tmp_path):
        """Verify that IO scopes anndata's nullable-string setting."""
        ldata = LongData({"gene": gene_adata}, bam_path="/A.bam")
        # Add a nullable-string column to obs.
        ldata.obs["nullable_label"] = pd.array(
            ["L1", "L2", None, "L1", None, "L3"], dtype="string",
        )
        p = tmp_path / "test.h5lr"
        write_h5lr(p, ldata)  # must not raise
        ldata2 = read_h5lr(p)
        # Round-trip preserves the column (the exact dtype is not
        # critical — we accept either ``string`` or ``object``).
        assert "nullable_label" in ldata2.obs.columns

    def test_unknown_encoding_type_raises(self, gene_adata, tmp_path):
        import h5py
        ldata = LongData({"gene": gene_adata})
        p = tmp_path / "test.h5lr"
        write_h5lr(p, ldata)
        # Corrupt the encoding-type attribute.
        with h5py.File(p, "r+") as f:
            f.attrs["encoding-type"] = "MuData"
        with pytest.raises(ValueError, match="encoding-type"):
            read_h5lr(p)

    def test_missing_file_raises(self, tmp_path):
        with pytest.raises(FileNotFoundError):
            read_h5lr(tmp_path / "nonexistent.h5lr")

    def test_backed_kwarg_raises_type_error(self, gene_adata, tmp_path):
        ldata = LongData({"gene": gene_adata})
        p = tmp_path / "test.h5lr"
        write_h5lr(p, ldata)
        with pytest.raises(TypeError):
            read_h5lr(p, backed="r")  # backed= not a parameter

    def test_bams_validation_runs_after_read(
        self, gene_adata, tmp_path,
    ):
        ldata = LongData({"gene": gene_adata}, bam_path="/A.bam")
        p = tmp_path / "test.h5lr"
        write_h5lr(p, ldata)
        # If validation is broken, this would re-raise on read.
        ldata2 = read_h5lr(p)
        assert ldata2.bams is not None


class TestZarr:
    def test_round_trip(self, gene_adata, tmp_path):
        ldata = LongData({"gene": gene_adata}, bam_path="/A.bam")
        p = tmp_path / "test.zarr"
        write_zarr(p, ldata)
        ldata2 = read_zarr(p)
        assert ldata2.n_obs == ldata.n_obs
        assert list(ldata2.bams["path"]) == ["/A.bam"]

    def test_round_trip_with_catalog(
        self, gene_adata, minimal_catalog, tmp_path, assert_catalogs_equal,
    ):
        ldata = LongData({"gene": gene_adata}, catalog=minimal_catalog)
        p = tmp_path / "test.zarr"
        write_zarr(p, ldata)
        assert_catalogs_equal(read_zarr(p).catalog, minimal_catalog)


class TestListColumnCodec:
    def test_legacy_and_current_cells_decode(self):
        from lrdata._core.io import _decode_list_cell

        assert _decode_list_cell(["a", "b"]) == ["a", "b"]
        assert _decode_list_cell('["a", "b"]') == ["a", "b"]
        assert _decode_list_cell("a|b") == ["a", "b"]
        assert _decode_list_cell("a") == ["a"]
        assert _decode_list_cell("") == []
        assert _decode_list_cell(float("nan")) == []
