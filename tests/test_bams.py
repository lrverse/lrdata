"""Tests for BAM provenance construction, mutation, and validation."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
import scipy.sparse as sp
from anndata import AnnData

from lrdata import LongData


class TestConstructorBAMPath:
    def test_sample_name_only(self, gene_adata):
        ldata = LongData({"gene": gene_adata}, sample_name="A")
        assert "sample_name" in ldata.obs.columns
        assert list(ldata.obs["sample_name"].unique()) == ["A"]
        assert ldata.bams is None  # no path → no uns["bams"] row

    def test_bam_path_only_infers_name(self, gene_adata):
        ldata = LongData({"gene": gene_adata}, bam_path="/data/sample_A.bam")
        assert list(ldata.obs["sample_name"].unique()) == ["sample_A"]
        assert ldata.bams is not None
        assert list(ldata.bams["path"]) == ["/data/sample_A.bam"]
        assert list(ldata.bams["sample_name"]) == ["sample_A"]

    def test_bam_path_with_explicit_name(self, gene_adata):
        ldata = LongData(
            {"gene": gene_adata},
            bam_path="/data/whatever.bam",
            sample_name="X",
        )
        assert list(ldata.obs["sample_name"].unique()) == ["X"]
        assert list(ldata.bams["sample_name"]) == ["X"]

    def test_bam_kwargs_on_empty_raises(self):
        with pytest.raises(ValueError, match="empty"):
            LongData(sample_name="A")
        with pytest.raises(ValueError, match="empty"):
            LongData(bam_path="/a.bam")

    def test_compound_suffix_strip_is_single_pass(self, gene_adata):
        ldata = LongData({"gene": gene_adata}, bam_path="/a.sorted.bam")
        assert list(ldata.obs["sample_name"].unique()) == ["a.sorted"]


class TestBamsProperty:
    def test_setter_validates(self, gene_adata):
        ldata = LongData({"gene": gene_adata}, bam_path="/a.bam")
        bad = pd.DataFrame({
            "sample_col": ["sample_name"],
            "sample_name": ["x"],
            # missing 'path' column
        })
        # Bad table should be rejected and state preserved.
        original = ldata.bams.copy()
        with pytest.raises(ValueError, match="path"):
            ldata.bams = bad
        # original untouched
        pd.testing.assert_frame_equal(ldata.bams, original)

    def test_setter_none_clears(self, gene_adata):
        ldata = LongData({"gene": gene_adata}, bam_path="/a.bam")
        ldata.bams = None
        assert ldata.bams is None

    def test_setter_allows_rows_not_in_obs(self, gene_adata):
        # bams may legitimately contain rows for samples not present
        # in the current obs (e.g. concat that kept full provenance).
        ldata = LongData({"gene": gene_adata})
        ldata.obs["sample_name"] = "A"
        table = pd.DataFrame({
            "sample_col": ["sample_name", "sample_name"],
            "sample_name": ["A", "B"],  # B is not in obs
            "path": ["/A.bam", "/B.bam"],
        })
        ldata.bams = table  # must not raise

    def test_setter_rejects_unknown_sample_col(self, gene_adata):
        ldata = LongData({"gene": gene_adata})
        bad = pd.DataFrame({
            "sample_col": ["nonexistent"],
            "sample_name": ["A"],
            "path": ["/A.bam"],
        })
        with pytest.raises(ValueError, match="absent"):
            ldata.bams = bad

    def test_setter_rejects_duplicate_keys(self, gene_adata):
        ldata = LongData({"gene": gene_adata})
        ldata.obs["sample_name"] = "A"
        bad = pd.DataFrame({
            "sample_col": ["sample_name", "sample_name"],
            "sample_name": ["A", "A"],
            "path": ["/A.bam", "/A2.bam"],
        })
        with pytest.raises(ValueError, match="duplicate"):
            ldata.bams = bad

    def test_view_keeps_full_bam_table(self, gene_adata):
        ldata = LongData({"gene": gene_adata}, bam_path="/a.bam")
        view = ldata[:3, :]
        assert view.bams is not None
        assert len(view.bams) == 1


class TestAddBam:
    def test_create_new_sample_col(self, gene_adata):
        ldata = LongData({"gene": gene_adata})
        ldata.add_bam("/A.bam", sample_name="A")
        assert list(ldata.obs["sample_name"].unique()) == ["A"]
        assert len(ldata.bams) == 1

    def test_assign_only_specific_cells(self, gene_adata, cell_names):
        ldata = LongData({"gene": gene_adata})
        ldata.add_bam("/A.bam", sample_name="A", cells=cell_names[:2])
        # Only first two cells tagged
        col = ldata.obs["sample_name"]
        assert col[cell_names[0]] == "A"
        assert col[cell_names[1]] == "A"
        assert pd.isna(col[cell_names[2]])

    def test_overwrite_required(self, gene_adata, cell_names):
        ldata = LongData({"gene": gene_adata})
        ldata.obs["sample_name"] = ["X"] * len(cell_names)
        with pytest.raises(ValueError, match="overwrite=True"):
            ldata.add_bam("/A.bam", sample_name="A", cells=cell_names[:1])
        ldata.add_bam(
            "/A.bam", sample_name="A", cells=cell_names[:1], overwrite=True,
        )
        assert ldata.obs["sample_name"].iloc[0] == "A"

    def test_idempotent_same_path(self, gene_adata):
        ldata = LongData({"gene": gene_adata}, bam_path="/A.bam")
        before = ldata.bams.copy()
        ldata.add_bam("/A.bam", sample_name="A")
        pd.testing.assert_frame_equal(ldata.bams, before)

    def test_conflicting_path_raises(self, gene_adata):
        ldata = LongData({"gene": gene_adata}, bam_path="/A.bam")
        with pytest.raises(ValueError, match="update_bam_path"):
            ldata.add_bam("/A_other.bam", sample_name="A")

    def test_missing_cells_raises(self, gene_adata):
        ldata = LongData({"gene": gene_adata})
        with pytest.raises(ValueError, match="not in obs.index"):
            ldata.add_bam("/A.bam", sample_name="A", cells=["bogus"])

    def test_empty_cells_registers_row_only(self, gene_adata):
        # cells=[] registers the bams row without tagging any cell; the
        # sample_col column is still ensured so the row validates.
        ldata = LongData({"gene": gene_adata})
        ldata.add_bam("/A.bam", sample_name="A", cells=[])
        assert list(ldata.bams["sample_name"]) == ["A"]
        assert "sample_name" in ldata.obs.columns
        assert ldata.obs["sample_name"].isna().all()

    def test_cells_none_tags_all_when_column_exists(self, gene_adata, cell_names):
        # cells=None means "all cells" regardless of whether the column
        # already exists — no hidden-state-dependent passive mode.
        ldata = LongData({"gene": gene_adata})
        ldata.add_bam("/A.bam", sample_name="A", cells=cell_names[:2])
        assert ldata.obs["sample_name"].isna().sum() == len(cell_names) - 2
        ldata.add_bam("/A.bam", sample_name="A")  # same path, cells=None
        assert list(ldata.obs["sample_name"].unique()) == ["A"]
        assert len(ldata.bams) == 1  # still one row

    def test_add_bam_atomic_on_cell_error(self, gene_adata):
        # a rejected add_bam (bogus cells) must leave uns["bams"] untouched.
        ldata = LongData({"gene": gene_adata})
        with pytest.raises(ValueError, match="not in obs.index"):
            ldata.add_bam("/A.bam", sample_name="A", cells=["bogus"])
        assert ldata.bams is None  # nothing committed


class TestUpdateBamPath:
    def test_rewrites_path(self, gene_adata):
        ldata = LongData({"gene": gene_adata}, bam_path="/A.bam")
        ldata.update_bam_path("A", "/A_relocated.bam")
        assert list(ldata.bams["path"]) == ["/A_relocated.bam"]
        # obs untouched
        assert list(ldata.obs["sample_name"].unique()) == ["A"]

    def test_missing_sample_col_raises(self, gene_adata):
        ldata = LongData({"gene": gene_adata})
        with pytest.raises(ValueError, match="no column"):
            ldata.update_bam_path("A", "/A.bam")

    def test_updates_path_for_sample_without_cells(self, gene_adata):
        """A bams row may tag no current cell (subsets keep the full
        table); its path must still be repairable."""
        ldata = LongData({"gene": gene_adata}, bam_path="/A.bam")
        ldata.bams.loc[len(ldata.bams)] = ["sample_name", "B", "/B.bam"]
        ldata.update_bam_path("B", "/B2.bam")
        assert "/B2.bam" in list(ldata.bams["path"])
