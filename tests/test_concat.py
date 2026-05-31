"""Tests for ``lrdata.concat`` catalog reconciliation and BAM merge."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
import scipy.sparse as sp
from anndata import AnnData

from lrdata import LongData, concat


def _make(prefix, n=3, *, bam_path=None, sample_name=None, catalog=None):
    obs = [f"{prefix}_c{i}" for i in range(n)]
    gene = AnnData(
        X=sp.csr_matrix(np.ones((n, 2))),
        obs=pd.DataFrame(index=obs),
        var=pd.DataFrame(index=["g0", "g1"]),
    )
    kwargs = {}
    if bam_path is not None:
        kwargs["bam_path"] = bam_path
    if sample_name is not None:
        kwargs["sample_name"] = sample_name
    if catalog is not None:
        kwargs["catalog"] = catalog
    return LongData({"gene": gene}, **kwargs)


class TestBasic:
    def test_concat_two(self, gene_adata):
        a = _make("A", bam_path="/A.bam")
        b = _make("B", bam_path="/B.bam")
        merged = concat([a, b], join="outer")
        assert merged.n_obs == 6
        assert merged.bams is not None
        assert set(merged.bams["sample_name"]) == {"A", "B"}

    def test_concat_empty_collection_raises(self):
        with pytest.raises(ValueError, match="empty"):
            concat([])

    def test_concat_mapping_uses_keys(self):
        a = _make("A", bam_path="/A.bam")
        b = _make("B", bam_path="/B.bam")
        merged = concat({"sA": a, "sB": b}, join="outer", label="batch")
        assert set(merged.obs["batch"]) == {"sA", "sB"}

    def test_preserves_obs_columns(self):
        a = _make("A")
        a.obs["batch"] = "A_batch"
        b = _make("B")
        b.obs["batch"] = "B_batch"
        merged = concat([a, b], join="outer")
        assert "batch" in merged.obs.columns
        assert set(merged.obs["batch"]) == {"A_batch", "B_batch"}


class TestCatalog:
    def test_both_have_catalog_identity(self, minimal_catalog):
        a = _make("A", catalog=minimal_catalog)
        b = _make("B", catalog=minimal_catalog)
        merged = concat([a, b], join="outer")
        assert merged.catalog is not None
        # Result is a copy of the shared catalog
        assert merged.catalog is not minimal_catalog
        assert merged.catalog.fingerprint() == minimal_catalog.fingerprint()

    def test_both_have_catalog_fingerprint_match(self, minimal_catalog):
        a = _make("A", catalog=minimal_catalog)
        b = _make("B", catalog=minimal_catalog.copy())
        merged = concat([a, b], join="outer")
        assert merged.catalog.fingerprint() == minimal_catalog.fingerprint()

    def test_mixed_presence_raises(self, minimal_catalog):
        a = _make("A", catalog=minimal_catalog)
        b = _make("B")
        with pytest.raises(ValueError, match="mixed"):
            concat([a, b], join="outer")

    def test_structural_mismatch_raises(self, minimal_catalog):
        a = _make("A", catalog=minimal_catalog)
        b_cat = minimal_catalog.copy()
        b_cat.transcripts.loc["tx1", "length"] = 999
        b = _make("B", catalog=b_cat)
        with pytest.raises(ValueError, match="fingerprint"):
            concat([a, b], join="outer")

    def test_none_in_all_inputs(self):
        a = _make("A")
        b = _make("B")
        merged = concat([a, b], join="outer")
        assert merged.catalog is None


class TestBAMMerge:
    def test_identical_dedupes(self, gene_adata):
        # Two LongDatas with same sample but disjoint cells.
        a = _make("A", bam_path="/X.bam", sample_name="X")
        b = _make("B", bam_path="/X.bam", sample_name="X")
        merged = concat([a, b], join="outer")
        # Same (sample_col, sample_name, path) → one row.
        assert len(merged.bams) == 1
        assert merged.bams.iloc[0]["path"] == "/X.bam"

    def test_conflicting_paths_raise(self):
        a = _make("A", bam_path="/X.bam", sample_name="X")
        b = _make("B", bam_path="/X_other.bam", sample_name="X")
        with pytest.raises(ValueError, match="conflicting"):
            concat([a, b], join="outer")

    def test_protected_from_uns_merge(self):
        # Even with uns_merge='first', our BAM merge must dominate.
        a = _make("A", bam_path="/A.bam")
        b = _make("B", bam_path="/B.bam")
        merged = concat([a, b], join="outer", uns_merge="first")
        assert set(merged.bams["sample_name"]) == {"A", "B"}

    def test_bams_hidden_from_uns_merge_callable(self):
        a = _make("A", bam_path="/A.bam")
        b = _make("B", bam_path="/B.bam")

        def reject_dataframe(values):
            if any(isinstance(v, pd.DataFrame) for v in values):
                raise AssertionError("uns_merge saw uns['bams']")
            return None

        merged = concat([a, b], join="outer", uns_merge=reject_dataframe)
        assert set(merged.bams["sample_name"]) == {"A", "B"}
        assert a.bams is not None
        assert b.bams is not None

    def test_partial_provenance(self):
        a = _make("A", bam_path="/A.bam")
        b = _make("B")  # no bams
        merged = concat([a, b], join="outer")
        assert merged.bams is not None
        assert list(merged.bams["sample_name"]) == ["A"]

    def test_no_bams_anywhere(self):
        a = _make("A")
        b = _make("B")
        merged = concat([a, b], join="outer")
        assert merged.bams is None
