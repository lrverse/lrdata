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
    def test_both_have_catalog_identity(
        self, minimal_catalog, assert_catalogs_equal,
    ):
        a = _make("A", catalog=minimal_catalog)
        b = _make("B", catalog=minimal_catalog)
        merged = concat([a, b], join="outer")
        assert merged.catalog is not None
        # Result is a copy of the shared catalog
        assert merged.catalog is not minimal_catalog
        assert_catalogs_equal(merged.catalog, minimal_catalog)

    def test_merged_distinct_copies_match(
        self, minimal_catalog, assert_catalogs_equal,
    ):
        a = _make("A", catalog=minimal_catalog)
        b = _make("B", catalog=minimal_catalog.copy())
        merged = concat([a, b], join="outer")
        assert_catalogs_equal(merged.catalog, minimal_catalog)

    def test_mixed_presence_raises(self, minimal_catalog):
        a = _make("A", catalog=minimal_catalog)
        b = _make("B")
        with pytest.raises(ValueError, match="mixed"):
            concat([a, b], join="outer")

    def test_locus_conflict_raises(self, minimal_catalog):
        # A non-locus drift (e.g. length) no longer blocks the merge; a
        # *locus* conflict (same tx_id, different coordinates) does.
        a = _make("A", catalog=minimal_catalog)
        b_cat = minimal_catalog.copy()
        b_cat.transcripts.loc["tx1", "end"] = 999
        b = _make("B", catalog=b_cat)
        with pytest.raises(ValueError, match="different loci"):
            concat([a, b], join="outer")

    def test_non_locus_drift_merges(self, minimal_catalog):
        # Same features, only an annotation column differs -> first wins, merges.
        a = _make("A", catalog=minimal_catalog)
        b_cat = minimal_catalog.copy()
        b_cat.transcripts.loc["tx1", "length"] = 999
        b = _make("B", catalog=b_cat)
        merged = concat([a, b], join="outer")
        assert set(merged.catalog.transcripts.index) == {"tx1", "tx2"}
        assert int(merged.catalog.transcripts.loc["tx1", "length"]) == \
            int(minimal_catalog.transcripts.loc["tx1", "length"])  # first wins

    def test_per_sample_catalogs_merge(self, make_catalog):
        # Two replicates whose catalogs differ by per-sample transcripts.
        a = _make("A", catalog=make_catalog({"tx1": (100, 200), "tx2": (300, 400)}))
        b = _make("B", catalog=make_catalog({"tx1": (100, 200), "tx3": (500, 600)}))
        merged = concat([a, b], join="outer")
        assert set(merged.catalog.transcripts.index) == {"tx1", "tx2", "tx3"}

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


class TestConcatCompatibility:
    @staticmethod
    def _ld(prefix, mods):
        cells = [f"{prefix}_c{i}" for i in range(3)]
        return LongData({
            name: AnnData(
                X=sp.csr_matrix(np.ones((3, len(vn)))),
                obs=pd.DataFrame(index=cells),
                var=pd.DataFrame(index=vn),
            )
            for name, vn in mods.items()
        })

    def test_mismatched_modality_sets_raise(self):
        a = self._ld("A", {"gene": ["g0", "g1"], "transcript": ["t0"]})
        b = self._ld("B", {"gene": ["g0", "g1"]})
        with pytest.raises(ValueError, match="modality set"):
            concat([a, b], join="outer")

    def test_cross_modality_id_collision_raises(self):
        # gene and gene_sr both carry "g0" -> non-unique global var
        a = self._ld("A", {"gene": ["g0", "g1"], "gene_sr": ["g0", "s1"]})
        b = self._ld("B", {"gene": ["g0", "g1"], "gene_sr": ["g0", "s1"]})
        with pytest.raises(ValueError, match="across modalities"):
            concat([a, b], join="outer")

    def test_distinct_namespaces_ok(self):
        a = self._ld("A", {"gene": ["g0", "g1"], "gene_sr": ["sr:g0", "sr:g1"]})
        b = self._ld("B", {"gene": ["g0", "g1"], "gene_sr": ["sr:g0", "sr:g1"]})
        merged = concat([a, b], join="outer")
        assert set(merged.mod) == {"gene", "gene_sr"}
        assert merged.n_obs == 6
