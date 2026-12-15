"""Tests for ``lrdata._core.concat``: stacking ``LongData`` along cells."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
import scipy.sparse as sp
from anndata import AnnData

from lrdata import LongData, concat


def _make(prefix, var_names=("g0", "g1"), *, dense=False, **kwargs):
    """Three cells ``<prefix>_c0..2`` with a ``gene`` modality of ones."""
    obs = pd.DataFrame(index=[f"{prefix}_c{i}" for i in range(3)])
    X = np.ones((3, len(var_names)))
    gene = AnnData(X=X if dense else sp.csr_matrix(X), obs=obs, var=pd.DataFrame(index=list(var_names)))
    return LongData({"gene": gene}, **kwargs)


def _make_mods(prefix, mods):
    cells = pd.DataFrame(index=[f"{prefix}_c{i}" for i in range(3)])
    return LongData({
        name: AnnData(X=sp.csr_matrix(np.ones((3, len(vn)))), obs=cells.copy(), var=pd.DataFrame(index=vn))
        for name, vn in mods.items()
    })


class TestInputs:
    def test_empty_collection_raises(self):
        with pytest.raises(ValueError, match="empty"):
            concat([])

    def test_single_element_input_returns_copy(self, minimal_catalog):
        a = _make("A", catalog=minimal_catalog, bam_path="/A.bam")
        out = concat([a])
        assert out is not a
        assert out.catalog is not minimal_catalog
        assert list(out.obs_names) == [f"A_c{i}-A" for i in range(3)]

    def test_mapping_and_keys_both_raise(self):
        with pytest.raises(ValueError, match="not both"):
            concat({"A": _make("A"), "B": _make("B")}, keys=["A", "B"])

    def test_mismatched_modality_sets_raise(self):
        a = _make_mods("A", {"gene": ["g0", "g1"], "transcript": ["t0"]})
        b = _make_mods("B", {"gene": ["g0", "g1"]})
        with pytest.raises(ValueError, match=r"modality set \['gene'\].*only in #0: \['transcript'\]"):
            concat([a, b])

    def test_modality_order_is_preserved(self):
        mods = {"transcript": ["t0"], "gene": ["g0", "g1"]}
        merged = concat([_make_mods("A", mods), _make_mods("B", mods)])
        assert list(merged.mod) == ["transcript", "gene"]

    def test_cross_modality_shared_var_names_allowed_with_default_merge(self):
        # Real paired long-read + short-read datasets share gene IDs across gene & gene_sr.
        mods = {"gene": ["g0", "g1"], "gene_sr": ["g0", "s1"]}
        merged = concat([_make_mods("A", mods), _make_mods("B", mods)])
        assert list(merged.mod) == ["gene", "gene_sr"]
        assert list(merged["gene"].var_names) == ["g0", "g1"]
        assert list(merged["gene_sr"].var_names) == ["g0", "s1"]
        assert merged.n_obs == 6

    def test_cross_modality_shared_var_names_rejected_when_merging_global_var(self):
        mods = {"gene": ["g0", "g1"], "gene_sr": ["g0", "s1"]}
        a, b = _make_mods("A", mods), _make_mods("B", mods)
        with pytest.raises(ValueError, match="shares 1 feature id"):
            concat([a, b], merge="first")
        a.varm["emb"] = np.ones((a.n_vars, 2))
        b.varm["emb"] = np.ones((b.n_vars, 2))
        with pytest.raises(ValueError, match="shares 1 feature id"):
            concat([a, b])

    @pytest.mark.filterwarnings("ignore:Variable names are not unique")
    def test_within_modality_duplicate_feature_ids_raise(self):
        mods = {"gene": ["g0", "g0"], "gene_sr": ["s0", "s1"]}
        with pytest.raises(ValueError, match="duplicate feature id.*within modality 'gene'"):
            concat([_make_mods("A", mods), _make_mods("B", mods)])

    def test_qualified_namespaces_concatenate(self):
        mods = {"gene": ["g0", "g1"], "gene_sr": ["sr:g0", "sr:g1"]}
        merged = concat([_make_mods("A", mods), _make_mods("B", mods)])
        assert set(merged.mod) == {"gene", "gene_sr"}
        assert merged.n_obs == 6


class TestSampleKeys:
    def test_keys_inferred_from_sample_name(self):
        merged = concat([_make("A", bam_path="/A.bam"), _make("B", bam_path="/B.bam")])
        assert list(merged.obs["sample_name"].astype(str)) == ["A"] * 3 + ["B"] * 3
        assert list(merged.obs_names) == [f"{s}_c{i}-{s}" for s in "AB" for i in range(3)]
        assert set(merged.bams["sample_name"]) == {"A", "B"}

    def test_mapping_keys_are_the_labels(self):
        merged = concat({"sA": _make("A"), "sB": _make("B")}, label="batch")
        assert list(merged.obs["batch"].astype(str)) == ["sA"] * 3 + ["sB"] * 3

    def test_unlabelled_inputs_take_their_position(self):
        merged = concat([_make("A", bam_path="/A.bam"), _make("B")])
        assert list(merged.obs["sample_name"].astype(str)) == ["A"] * 3 + ["1"] * 3
        assert list(merged.bams["sample_name"]) == ["A"]
        merged = concat([_make("A"), _make("B")])
        assert list(merged.obs["sample_name"].astype(str)) == ["0"] * 3 + ["1"] * 3

    def test_all_na_label_column_raises(self):
        a, b = _make("A"), _make("B")
        a.obs["sample_name"] = pd.Series([pd.NA] * 3, index=a.obs_names, dtype="string")
        with pytest.raises(ValueError, match=r"missing \(NA\)"):
            concat([a, b])

    def test_duplicate_inferred_keys_raise(self):
        a = _make("A", bam_path="/X.bam", sample_name="X")
        b = _make("B", bam_path="/X.bam", sample_name="X")
        with pytest.raises(ValueError, match="not distinct"):
            concat([a, b])

    @pytest.mark.parametrize("value", ["A2", np.nan], ids=["second-sample", "untagged"])
    @pytest.mark.parametrize("keys", [None, ["A", "B"]], ids=["inferred", "given"])
    def test_input_with_several_labels_raises(self, value, keys):
        a = _make("A", bam_path="/A.bam")
        a.obs.loc[a.obs_names[0], "sample_name"] = value
        with pytest.raises(ValueError, match="2 distinct obs"):
            concat([a, _make("B", bam_path="/B.bam")], keys=keys)

    def test_given_keys_must_match_the_labels(self):
        a, b = _make("A", bam_path="/A.bam"), _make("B", bam_path="/B.bam")
        with pytest.raises(ValueError, match="does not match the number of inputs"):
            concat([a, b], keys=["A", "B", "C"])
        with pytest.raises(ValueError, match=r"does not match keys\[1\]"):
            concat([a, b], keys=["A", "other"])
        assert set(concat([a, b], keys=["A", "B"]).obs["sample_name"]) == {"A", "B"}

    def test_label_none_leaves_obs_alone(self):
        a, b = _make("A", bam_path="/A.bam"), _make("B", bam_path="/B.bam")
        merged = concat([a, b], label=None, index_unique=None)
        assert list(merged.obs["sample_name"].astype(str)) == ["A"] * 3 + ["B"] * 3
        assert list(merged.obs_names) == list(a.obs_names) + list(b.obs_names)


class TestJoinAndAnnotations:
    def test_outer_join_is_the_default(self):
        merged = concat([_make("A", ["g0", "g1"]), _make("B", ["g1", "g2"])])
        assert list(merged["gene"].var_names) == ["g0", "g1", "g2"]

    def test_absent_features_are_zero_in_sparse_and_nan_in_dense(self):
        X = concat([_make("A", ["g0", "g1"]), _make("B", ["g1", "g2"])])["gene"].X.toarray()
        assert X[0, 2] == 0
        assert X[3, 0] == 0
        X = concat([_make("A", ["g0", "g1"], dense=True), _make("B", ["g1", "g2"], dense=True)])["gene"].X
        assert np.isnan(X[0, 2])
        assert np.isnan(X[3, 0])
        assert X[0, 1] == 1

    def test_obs_int64_obsm_df_obsm_and_pairwise_obsp(self):
        a, b = _make("A"), _make("B")
        a.obs["batch"], b.obs["batch"] = "A_batch", "B_batch"
        a.obsm["int_emb"] = np.arange(6, dtype=np.int64).reshape(3, 2)
        b.obsm["int_emb"] = np.arange(10, 16, dtype=np.int64).reshape(3, 2)
        a.obsm["region_llr"] = pd.DataFrame({"r1": [1.0, 2.0, 3.0]}, index=a.obs_names)
        b.obsm["region_llr"] = pd.DataFrame({"r1": [4.0, 5.0, 6.0], "r2": [7.0, 8.0, 9.0]}, index=b.obs_names)
        a.obsp["knn"] = sp.diags([1.0, 2.0, 3.0], format="csr")
        b.obsp["knn"] = sp.diags([4.0, 5.0, 6.0], format="csr")

        merged = concat([a, b], pairwise=True)
        assert set(merged.obs["batch"]) == {"A_batch", "B_batch"}
        assert merged.obsm["int_emb"].dtype == np.int64
        np.testing.assert_array_equal(merged.obsm["int_emb"][:, 0], [0, 2, 4, 10, 12, 14])
        assert list(merged.obsm["region_llr"].columns) == ["r1", "r2"]
        assert merged.obsm["region_llr"]["r2"].iloc[:3].isna().all()
        assert sp.issparse(merged.obsp["knn"])
        np.testing.assert_array_equal(merged.obsp["knn"].diagonal(), [1.0, 2.0, 3.0, 4.0, 5.0, 6.0])

    def test_global_var_varm_varp_merge(self):
        a = _make_mods("A", {"gene": ["g0", "g1"], "transcript": ["t0"]})
        b = _make_mods("B", {"gene": ["g1", "g2"], "transcript": ["t0", "t1"]})
        a.var["flag"] = [1, 2, 3]
        b.var["flag"] = [2, 4, 3, 5]
        a.varm["emb"] = np.arange(6, dtype=float).reshape(3, 2)
        b.varm["emb"] = np.arange(10, 18, dtype=float).reshape(4, 2)
        a.varp["sim"] = sp.eye(3, format="csr")
        b.varp["sim"] = sp.eye(4, format="csr")

        merged = concat([a, b], merge="first", pairwise=True)
        assert list(merged.var_names) == ["g0", "g1", "g2", "t0", "t1"]
        # Matches anndata.concat(merge="first") semantics, reordered to
        # modality-grouped target_var_names (t0 moves from pos 2 -> pos 3).
        assert merged.var.loc["g0", "flag"] == 1
        assert merged.var.loc["t0", "flag"] == 3
        assert pd.isna(merged.var.loc["g2", "flag"])
        assert merged.varm["emb"].shape == (5, 2)
        np.testing.assert_array_equal(merged.varm["emb"][0], [0.0, 1.0])
        np.testing.assert_array_equal(merged.varm["emb"][3], [4.0, 5.0])
        assert merged.varp["sim"].shape == (5, 5)
        assert merged.varp["sim"][3, 3] == 1.0

    def test_inputs_and_views_are_never_mutated(self):
        a, b = _make("A", bam_path="/A.bam"), _make("B", bam_path="/B.bam")
        v = a[:2]
        assert v.is_view
        assert "gene" in a.obsm and "gene" in a.varm
        merged = concat([v, b])
        assert merged.n_obs == 5
        assert v.is_view
        assert "gene" in a.obsm and "gene" in a.varm
        assert a.bams["path"].tolist() == ["/A.bam"]

    def test_var_annotation_is_restored_from_the_merged_catalog(self, minimal_catalog):
        def sample(prefix, tx_id):
            obs = pd.DataFrame(index=[f"{prefix}_c{i}" for i in range(2)])
            X = sp.csr_matrix(np.ones((2, 1)))
            return LongData({
                "gene": AnnData(X, obs=obs, var=pd.DataFrame(index=["gene1"])),
                "transcript": AnnData(X, obs=obs.copy(), var=pd.DataFrame({"gene_id": ["gene1"]}, index=[tx_id])),
            }, catalog=minimal_catalog)

        merged = concat([sample("A", "tx1"), sample("B", "tx2")])
        tx = merged["transcript"]
        assert list(tx.var_names) == ["tx1", "tx2"]
        assert list(tx.var.columns) == []
        merged.mirror_catalog_columns("transcript", ["gene_id"])
        assert tx.var["gene_id"].tolist() == ["gene1", "gene1"]


class TestCatalog:
    def test_shared_catalog_is_copied(self, minimal_catalog, assert_catalogs_equal):
        merged = concat([_make("A", catalog=minimal_catalog), _make("B", catalog=minimal_catalog)])
        assert merged.catalog is not minimal_catalog
        assert_catalogs_equal(merged.catalog, minimal_catalog)

    def test_equal_catalogs_merge_unchanged(self, minimal_catalog, assert_catalogs_equal):
        merged = concat([_make("A", catalog=minimal_catalog), _make("B", catalog=minimal_catalog.copy())])
        assert_catalogs_equal(merged.catalog, minimal_catalog)

    def test_per_sample_catalogs_are_united(self, make_catalog):
        a = _make("A", catalog=make_catalog({"tx1": (100, 200), "tx2": (300, 400)}))
        b = _make("B", catalog=make_catalog({"tx1": (100, 200), "tx3": (500, 600)}))
        assert list(concat([a, b]).catalog.transcripts.index) == ["tx1", "tx2", "tx3"]

    def test_annotation_drift_takes_the_first_input(self, minimal_catalog):
        b_cat = minimal_catalog.copy()
        b_cat.transcripts.loc["tx1", "length"] = 999
        merged = concat([_make("A", catalog=minimal_catalog), _make("B", catalog=b_cat)])
        assert merged.catalog.transcripts.loc["tx1", "length"] == 303

    def test_locus_conflict_raises(self, minimal_catalog):
        b_cat = minimal_catalog.copy()
        b_cat.transcripts.loc["tx1", "end"] = 999
        with pytest.raises(ValueError, match="different loci"):
            concat([_make("A", catalog=minimal_catalog), _make("B", catalog=b_cat)])

    def test_mixed_presence_raises(self, minimal_catalog):
        with pytest.raises(ValueError, match="mixed"):
            concat([_make("A", catalog=minimal_catalog), _make("B")])

    def test_no_catalog_anywhere(self):
        assert concat([_make("A"), _make("B")]).catalog is None


class TestBams:
    def test_identical_rows_dedupe(self):
        a = _make("A", bam_path="/X.bam", sample_name="X")
        b = _make("B", bam_path="/X.bam", sample_name="X")
        assert concat([a, b], label=None).bams.values.tolist() == [["sample_name", "X", "/X.bam"]]

    def test_conflicting_paths_raise(self):
        a = _make("A", bam_path="/X.bam", sample_name="X")
        b = _make("B", bam_path="/X_other.bam", sample_name="X")
        with pytest.raises(ValueError, match="conflicting"):
            concat([a, b])

    def test_partial_and_absent_provenance(self):
        assert list(concat([_make("A", bam_path="/A.bam"), _make("B")]).bams["sample_name"]) == ["A"]
        assert concat([_make("A"), _make("B")]).bams is None

    @pytest.mark.parametrize("uns_merge", ["first", "reject"])
    def test_bams_are_kept_out_of_uns_merge(self, uns_merge):
        a, b = _make("A", bam_path="/A.bam"), _make("B", bam_path="/B.bam")

        def reject(values):
            if any(isinstance(v, pd.DataFrame) for v in values):
                raise AssertionError("uns_merge saw uns['bams']")

        merged = concat([a, b], uns_merge=reject if uns_merge == "reject" else uns_merge)
        assert set(merged.bams["sample_name"]) == {"A", "B"}
        assert a.bams["path"].tolist() == ["/A.bam"]
        assert b.bams["path"].tolist() == ["/B.bam"]

    def test_failed_merge_leaves_the_inputs_bams(self):
        a, b = _make("A", bam_path="/A.bam"), _make("B", bam_path="/B.bam")
        with pytest.raises(ValueError, match="join"):
            concat([a, b], join="nope")
        assert a.bams["path"].tolist() == ["/A.bam"]
        assert b.bams["path"].tolist() == ["/B.bam"]
