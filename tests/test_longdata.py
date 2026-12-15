"""Tests for ``lrdata._core.longdata``: the ``LongData`` container and its BAM provenance."""

from __future__ import annotations

import mudata
import numpy as np
import pandas as pd
import pytest
import scipy.sparse as sp
from anndata import AnnData

from lrdata import LongData, read_h5lr, read_zarr


def _adata(obs_names, n_vars=2, prefix="v"):
    """Cells × features whose row for the i-th cell holds ``i + 1``, recorded in ``obs['row']``."""
    n = len(obs_names)
    return AnnData(
        X=sp.csr_matrix(np.repeat(np.arange(1.0, n + 1)[:, None], n_vars, axis=1)),
        obs=pd.DataFrame({"row": range(n)}, index=list(obs_names)),
        var=pd.DataFrame(index=[f"{prefix}{j}" for j in range(n_vars)]),
    )


def _by_cell(ad):
    """Each cell's ``(X value, obs['row'])``, keyed by its name."""
    return {name: (x, row) for name, x, row in zip(ad.obs_names, ad.X.toarray()[:, 0], ad.obs["row"])}


def _mudata(mods, **kwargs):
    ctx = (
        mudata.settings.override(pull_on_update=False)
        if hasattr(mudata, "settings")
        else mudata.set_options(pull_on_update=False)
    )
    with ctx:
        return mudata.MuData(mods, **kwargs)


class TestConstruction:
    def test_empty(self):
        ldata = LongData()
        assert (ldata.n_obs, len(ldata.mod)) == (0, 0)
        assert ldata.catalog is None
        assert ldata.bams is None

    def test_mapping_is_reordered_to_the_first_modality(self):
        b = _adata(["c2", "c0", "c1"], prefix="b")
        ldata = LongData({"a": _adata(["c0", "c1", "c2"], prefix="a"), "b": b})
        assert list(ldata.mod) == ["a", "b"]
        assert list(ldata["b"].obs_names) == ["c0", "c1", "c2"]
        assert _by_cell(ldata["b"]) == _by_cell(b)

    @pytest.mark.filterwarnings("ignore:Observation names are not unique")
    @pytest.mark.parametrize(
        "build_mods, error, match",
        [
            (lambda: {"a": _adata(["c0"]), "b": {"not": "anndata"}}, TypeError, "'b' must be AnnData"),
            (lambda: {"a": _adata(["c0", "c1"]), "b": _adata(["c0", "x"])}, ValueError, "disagree"),
            (lambda: {"a": _adata(["c0", "c1"]), "b": _adata([])}, ValueError, r"\['b'\] are empty while others"),
            (lambda: {"a": _adata(["c0", "c0"]), "b": _adata(["c0", "c0"])}, ValueError, "duplicate barcode"),
        ],
        ids=["not-anndata", "cell-sets", "one-empty", "duplicate-obs-names"],
    )
    def test_inconsistent_modalities_raise(self, build_mods, error, match):
        with pytest.raises(error, match=match):
            LongData(build_mods())

    def test_axis_nonzero_and_unknown_kwargs_are_rejected(self, gene_adata):
        with pytest.raises(ValueError, match="axis=0"):
            LongData({"gene": gene_adata}, axis=1)
        with pytest.raises(TypeError, match="Unexpected keyword argument"):
            LongData({"gene": gene_adata}, obs=pd.DataFrame(index=gene_adata.obs_names))

    def test_all_empty_modalities_are_allowed(self):
        assert LongData({"a": _adata([], prefix="a"), "b": _adata([], prefix="b")}).n_obs == 0


class TestPromotion:
    def test_source_annotations_are_kept(self, gene_adata, minimal_catalog, make_catalog):
        src = LongData({"gene": gene_adata}, catalog=minimal_catalog, sample_name="A")
        src.uns["note"] = "kept"
        promoted = LongData(src)
        assert promoted.catalog is minimal_catalog
        assert (promoted.obs["sample_name"] == "A").all()
        assert promoted.uns["note"] == "kept"
        other = make_catalog({"tx1": (100, 200)})
        assert LongData(src, catalog=other).catalog is other

    @pytest.mark.parametrize(
        "b_cells, match",
        [(["x0", "x1"], "obs_names disagree"), (["c1", "c0"], "same cells .* in a different order")],
        ids=["cell-sets", "cell-order"],
    )
    def test_misaligned_mudata_is_rejected(self, b_cells, match):
        mdata = _mudata({"a": _adata(["c0", "c1"], prefix="a"), "b": _adata(b_cells, prefix="b")})
        with pytest.raises(ValueError, match=match):
            LongData(mdata)

    def test_axis_nonzero_mudata_is_rejected(self):
        mdata = _mudata({"a": _adata(["c0", "c1"], prefix="a")}, axis=1)
        with pytest.raises(ValueError, match="axis=0"):
            LongData(mdata)


class TestSharedCellInvariant:
    def test_assignment_reorders_the_incoming_modality(self, cell_names):
        ldata = LongData({"gene": _adata(cell_names, prefix="g")})
        other = _adata(cell_names[::-1], prefix="o")
        ldata.mod["other"] = other
        assert list(ldata["other"].obs_names) == cell_names
        assert _by_cell(ldata["other"]) == _by_cell(other)

    def test_assignment_refreshes_the_global_axes(self, ldata, junction_adata):
        ldata.mod["junction"] = junction_adata
        assert ldata.n_vars == 4 + 5 + 2

    def test_assignment_into_an_empty_container(self, gene_adata):
        ldata = LongData()
        ldata.mod["gene"] = gene_adata
        assert (ldata.n_obs, ldata.n_vars) == (6, 4)

    @pytest.mark.filterwarnings("ignore:Observation names are not unique")
    @pytest.mark.parametrize(
        "build_val, error, match",
        [
            (lambda: {"not": "anndata"}, TypeError, "must be AnnData"),
            (lambda: _adata(["x", "y"]), ValueError, "disagree"),
            (lambda: _adata(["c0", "c0", "c2", "c3", "c4", "c5"]), ValueError, "duplicate barcode"),
        ],
        ids=["not-anndata", "cell-sets", "dup-obs"],
    )
    def test_invalid_assignment_raises(self, ldata, build_val, error, match):
        with pytest.raises(error, match=match):
            ldata.mod["other"] = build_val()

    def test_assignment_into_a_misaligned_container_raises(self, ldata, junction_adata):
        tx = ldata["transcript"]
        dict.__setitem__(ldata.mod, "transcript", tx[tx.obs_names[::-1]].copy())
        with pytest.raises(ValueError, match="Repair the container"):
            ldata.mod["junction"] = junction_adata

    def test_update_detects_an_in_place_reorder(self, ldata):
        ldata["transcript"]._inplace_subset_obs(ldata["transcript"].obs_names[::-1])
        with pytest.raises(ValueError, match="out of alignment"):
            ldata.update()

    def test_assignment_updates_once(self, gene_adata, transcript_adata, monkeypatch):
        ldata = LongData({"gene": gene_adata})
        calls: list[str] = []
        orig_update = LongData.update
        orig_var = LongData.update_var
        orig_obs = LongData._update_obs
        monkeypatch.setattr(LongData, "update", lambda self: calls.append("update") or orig_update(self))
        monkeypatch.setattr(LongData, "update_var", lambda self: calls.append("var") or orig_var(self))
        monkeypatch.setattr(LongData, "_update_obs", lambda self, **kw: calls.append("obs") or orig_obs(self, **kw))
        ldata.mod["transcript"] = transcript_adata
        assert calls == ["update", "var", "obs"]

    def test_aligned_mod_dict_mutations_and_rollback(self, cell_names, gene_adata, transcript_adata, junction_adata):
        ldata = LongData({"gene": gene_adata, "transcript": transcript_adata})
        # del removes stale obsm / obsmap / varm / varmap keys.
        del ldata.mod["transcript"]
        assert list(ldata.mod) == ["gene"]
        assert "transcript" not in ldata.obsm
        assert "transcript" not in ldata.obsmap
        assert "transcript" not in ldata.varm
        assert ldata.n_vars == 4

        # update / |= / setdefault / pop / popitem / clear all maintain invariants.
        ldata.mod.update({"transcript": transcript_adata, "junction": junction_adata})
        assert list(ldata.mod) == ["gene", "transcript", "junction"]
        assert ldata.n_vars == 4 + 5 + 2

        # Rollback on invalid batch update leaves existing modalities untouched.
        with pytest.raises(ValueError, match="disagree"):
            ldata.mod |= {"ok": _adata(cell_names, prefix="ok"), "bad": _adata(["x0"])}
        assert list(ldata.mod) == ["gene", "transcript", "junction"]

        assert ldata.mod.setdefault("gene", junction_adata) is ldata["gene"]
        popped = ldata.mod.pop("junction")
        assert popped.n_vars == 2
        assert "junction" not in ldata.obsm
        k, _ = ldata.mod.popitem()
        assert k == "transcript"
        ldata.mod.clear()
        assert len(ldata.mod) == 0 and ldata.n_vars == 0

    def test_update_var_refuses_to_drop_varm_varp_and_rolls_back_atomically(self, ldata, junction_adata):
        emb = np.arange(ldata.n_vars * 2, dtype=np.int64).reshape(ldata.n_vars, 2)
        g = sp.diags(np.arange(1.0, ldata.n_vars + 1), format="csr")
        ldata.varm["emb"] = emb.copy()
        ldata.varp["g"] = g.copy()

        # Adding a modality while global varm/varp is populated must fail loudly
        # AND roll back AlignedModDict + global var/varm/varp atomically.
        with pytest.raises(ValueError, match="cannot align global varm/varp"):
            ldata.mod["junction"] = junction_adata
        assert list(ldata.mod) == ["gene", "transcript"]
        assert ldata.n_vars == 9
        np.testing.assert_array_equal(ldata.varm["emb"], emb)
        np.testing.assert_array_equal(ldata.varp["g"].diagonal(), g.diagonal())

        # Deleting a modality subsets varm/varp cleanly to remaining vars.
        del ldata.mod["transcript"]
        assert list(ldata.mod) == ["gene"]
        assert ldata.varm["emb"].shape == (4, 2)
        assert ldata.varm["emb"].dtype == np.int64
        np.testing.assert_array_equal(ldata.varm["emb"], emb[:4])
        np.testing.assert_array_equal(ldata.varp["g"].diagonal(), g.diagonal()[:4])

    def test_incompatible_obs_transition_is_atomic_across_mod_obs_and_var(self, gene_adata):
        # Replacing the sole modality with renamed+filtered cells AND new vars
        # must fail before mutating global var, obs, obsm, or mod.
        ldata = LongData({"gene": gene_adata.copy()})
        ldata.obs["tag"] = list(range(ldata.n_obs))
        orig_vars = list(ldata.var_names)
        orig_obs = list(ldata.obs_names)
        bad = _adata(["c0", "renamed_cell"], n_vars=2, prefix="new")
        with pytest.raises(NotImplementedError, match="renamed and filtered"):
            ldata.mod["gene"] = bad
        assert list(ldata.mod["gene"].obs_names) == orig_obs
        assert list(ldata.obs_names) == orig_obs
        assert list(ldata.var_names) == orig_vars
        assert ldata.obs["tag"].tolist() == list(range(len(orig_obs)))
        assert not hasattr(ldata, "_in_update")

    def test_view_mod_mutation_is_blocked(self, ldata, junction_adata):
        view = ldata[:3]
        with pytest.raises(ValueError, match="view"):
            view.mod["junction"] = junction_adata

    def test_align_to_repairs_modalities_and_global_obs(self, cell_names):
        ldata = LongData({"gene": _adata(cell_names, prefix="g"), "tx": _adata(cell_names, prefix="t")})
        ldata.obs["tag"] = list(range(len(cell_names)))
        ldata.obsm["int_emb"] = np.arange(len(cell_names) * 2, dtype=np.int64).reshape(-1, 2)
        ldata.obsp["knn"] = sp.diags(np.arange(1.0, len(cell_names) + 1), format="csr")
        tx = ldata["tx"]
        rev = cell_names[::-1]
        dict.__setitem__(ldata.mod, "tx", tx[rev].copy())
        ldata.align_to("tx")
        assert list(ldata["gene"].obs_names) == rev
        assert list(ldata.obs_names) == rev
        assert ldata.obs["tag"].tolist() == list(range(len(cell_names)))[::-1]
        assert ldata.obsm["int_emb"].dtype == np.int64
        np.testing.assert_array_equal(ldata.obsm["int_emb"][:, 0], np.arange(len(cell_names))[::-1] * 2)
        np.testing.assert_array_equal(ldata.obsp["knn"].diagonal(), np.arange(1.0, len(cell_names) + 1)[::-1])
        assert _by_cell(ldata["tx"]) == _by_cell(tx)

    def test_align_to_rejects_a_different_cell_set(self, ldata):
        ldata["transcript"].obs_names = ["rogue", *ldata["transcript"].obs_names[1:]]
        with pytest.raises(ValueError, match="Repair barcodes"):
            ldata.align_to("gene")


class TestGlobalAnnotationsAndViews:
    def test_int64_obsm_bool_df_and_sparse_obsp_survive_all_ops(self, ldata, junction_adata):
        n = ldata.n_obs
        ldata.obsm["int_mat"] = np.arange(n * 2, dtype=np.int64).reshape(n, 2)
        ldata.obsm["meta_df"] = pd.DataFrame(
            {"cnt": np.arange(n, dtype=np.int64), "flag": [i % 2 == 0 for i in range(n)]},
            index=ldata.obs_names,
        )
        ldata.obsp["csr_g"] = sp.diags(np.arange(1.0, n + 1), format="csr")
        ldata.obsp["csc_g"] = sp.diags(np.arange(10.0, 10 + n), format="csc")

        # 1. copy()
        cp = ldata.copy()
        assert cp.obsm["int_mat"].dtype == np.int64
        assert cp.obsm["meta_df"]["cnt"].dtype == np.int64
        assert cp.obsm["meta_df"]["flag"].dtype == bool
        assert sp.issparse(cp.obsp["csr_g"]) and sp.issparse(cp.obsp["csc_g"])
        np.testing.assert_array_equal(cp.obsp["csr_g"].diagonal(), np.arange(1.0, n + 1))

        # 2. subset_obs() (reordered subset!)
        sub = ldata.subset_obs(["c4", "c1", "c0"])
        assert sub.obsm["int_mat"].dtype == np.int64
        np.testing.assert_array_equal(sub.obsm["int_mat"][:, 0], [8, 2, 0])
        assert sub.obsm["meta_df"]["cnt"].tolist() == [4, 1, 0]
        assert sub.obsm["meta_df"]["flag"].dtype == bool
        np.testing.assert_array_equal(sub.obsp["csr_g"].diagonal(), [5.0, 2.0, 1.0])
        np.testing.assert_array_equal(sub.obsp["csc_g"].diagonal(), [14.0, 11.0, 10.0])

        # 3. mod assignment & update()
        ldata.mod["junction"] = junction_adata
        assert ldata.obsm["int_mat"].dtype == np.int64
        assert ldata.obsm["meta_df"]["flag"].dtype == bool

        # 4. Barcode rename via obs_names setter
        new_names = [f"cell_{i}" for i in range(n)]
        ldata.obs_names = new_names
        assert list(ldata["gene"].obs_names) == new_names
        assert list(ldata["transcript"].obs_names) == new_names
        assert list(ldata.obsm["meta_df"].index) == new_names
        assert ldata.obsm["int_mat"].dtype == np.int64

    @pytest.mark.filterwarnings("ignore:Trying to modify attribute")
    def test_view_materialization_rebinds_owner_and_isolates_catalog(self, gene_adata, minimal_catalog):
        ldata = LongData({"gene": gene_adata}, catalog=minimal_catalog)
        view = ldata[:3]
        assert view.is_view
        view.uns["marker"] = 1
        assert not view.is_view
        assert view._mod._owner is view
        assert view.catalog is not minimal_catalog
        view.catalog.genes.loc["gene1", "name"] = "MUTATED"
        assert ldata.catalog.genes.loc["gene1", "name"] == "G1"


class TestAccess:
    def test_modality_lookup(self, ldata):
        assert ldata["gene"] is ldata.mod["gene"]
        assert ldata.require("gene") is ldata.mod["gene"]
        with pytest.raises(ValueError, match=r"'bogus' not present .* \['gene', 'transcript'\]"):
            ldata.require("bogus")

    def test_slices_are_views_sharing_catalog_and_bams(self, gene_adata, minimal_catalog):
        ldata = LongData({"gene": gene_adata}, catalog=minimal_catalog, bam_path="/a.bam")
        view = ldata[:3, :]
        assert isinstance(view, LongData)
        assert view.is_view
        assert view.n_obs == 3
        assert view.catalog is minimal_catalog
        pd.testing.assert_frame_equal(view.bams, ldata.bams)

    def test_catalog_slot(self, gene_adata, minimal_catalog):
        ldata = LongData({"gene": gene_adata})
        ldata.catalog = minimal_catalog
        assert ldata.catalog is minimal_catalog
        ldata.catalog = None
        assert ldata.catalog is None
        with pytest.raises(TypeError, match="TranscriptCatalog"):
            ldata.catalog = {"genes": "x"}

    def test_copy_deep_copies_the_catalog(self, gene_adata, minimal_catalog, assert_catalogs_equal):
        ldata = LongData({"gene": gene_adata}, catalog=minimal_catalog)
        cp = ldata.copy()
        assert cp.catalog is not minimal_catalog
        assert_catalogs_equal(cp.catalog, minimal_catalog)

    def test_subset_obs_shares_the_catalog_and_keeps_uns(self, gene_adata, minimal_catalog):
        ldata = LongData({"gene": gene_adata}, catalog=minimal_catalog, bam_path="/A.bam")
        ldata.uns["note"] = {"k": 1}
        sub = ldata.subset_obs(np.arange(6) < 2)
        assert not sub.is_view
        assert sub.n_obs == 2
        assert sub.catalog is minimal_catalog
        assert list(sub.bams["path"]) == ["/A.bam"]
        assert sub.uns["note"] == {"k": 1}
        assert ldata.n_obs == 6
        with pytest.raises(TypeError, match="modality name"):
            ldata.subset_obs("gene")

    def test_mirror_catalog_columns_and_table_override(self, cell_names, minimal_catalog):
        tx = _adata(cell_names)
        tx.var_names = ["tx1", "ghost"]
        gsr = _adata(cell_names, n_vars=1)
        gsr.var_names = ["gene1"]
        junc = _adata(cell_names, n_vars=1)
        junc.var_names = ["chr1:201-399:+"]
        ldata = LongData({"transcript": tx, "gene_sr": gsr, "junction": junc}, catalog=minimal_catalog)
        ldata.mirror_catalog_columns("transcript", ["length"])
        col = ldata["transcript"].var["length"]
        assert col.loc["tx1"] == 303
        assert pd.isna(col.loc["ghost"])

        # Explicit table override for custom modality names (e.g. gene_sr).
        ldata.mirror_catalog_columns("gene_sr", ["name"], table="genes")
        assert ldata["gene_sr"].var.loc["gene1", "name"] == "G1"

        # String columns argument rejected (prevents char iteration).
        with pytest.raises(TypeError, match="iterable of column names"):
            ldata.mirror_catalog_columns("transcript", "length")

        # Tuple-valued sequence columns rejected (cannot serialize cleanly in AnnData .var).
        with pytest.raises(ValueError, match="sequence-valued"):
            ldata.mirror_catalog_columns("junction", ["gene_ids_all"])

    @pytest.mark.parametrize(
        "modality, column, with_catalog, match",
        [
            ("apa", "x", True, "no catalog table backs modality 'apa'"),
            ("gene", "name", False, "has no catalog"),
            ("gene", "nope", True, r"\['nope'\] not in catalog.genes"),
        ],
    )
    def test_mirror_catalog_columns_raises(self, ldata, minimal_catalog, modality, column, with_catalog, match):
        ldata.catalog = minimal_catalog if with_catalog else None
        with pytest.raises(ValueError, match=match):
            ldata.mirror_catalog_columns(modality, [column])

    def test_write_methods_and_h5mu_rejection(self, tmp_path, gene_adata, minimal_catalog):
        ldata = LongData({"gene": gene_adata}, catalog=minimal_catalog, bam_path="/a.bam")
        h5_path = tmp_path / "obj.h5lr"
        zarr_path = tmp_path / "obj.zarr"
        ldata.write_h5lr(h5_path)
        assert read_h5lr(h5_path).catalog is not None
        ldata.write(tmp_path / "obj2.h5lr")
        assert read_h5lr(tmp_path / "obj2.h5lr").n_obs == 6
        ldata.write_zarr(zarr_path)
        assert read_zarr(zarr_path).catalog is not None
        with pytest.raises(TypeError, match="write_h5lr"):
            ldata.write_h5mu(tmp_path / "nope.h5mu")

    def test_repr(self, gene_adata, transcript_adata, minimal_catalog):
        text = repr(LongData(
            {"gene": gene_adata, "transcript": transcript_adata}, catalog=minimal_catalog, bam_path="/a.bam",
        ))
        lines = text.splitlines()
        assert lines[0] == "LongData object with n_obs x n_vars = 6 x 9"
        assert "obs: 'sample_name'" in text
        assert "  2 modalities" in lines
        assert any("gene:" in ln and "6 x 4" in ln for ln in lines)
        assert any("transcript:" in ln and "6 x 5" in ln for ln in lines)
        assert any("catalog: present (1 genes, 2 transcripts, 3 junctions)" in ln for ln in lines)
        assert any("bams: 1 row" in ln for ln in lines)


class TestBamProvenance:
    @pytest.mark.parametrize(
        "bam_path, sample_name, tag",
        [
            (None, "A", "A"),
            ("/data/sample_A.bam", None, "sample_A"),
            ("/data/whatever.bam", "X", "X"),
            ("/a.sorted.bam", None, "a.sorted"),
        ],
    )
    def test_construction_tags_every_cell(self, gene_adata, bam_path, sample_name, tag):
        ldata = LongData({"gene": gene_adata}, bam_path=bam_path, sample_name=sample_name)
        assert (ldata.obs["sample_name"] == tag).all()
        if bam_path is None:
            assert ldata.bams is None
        else:
            assert ldata.bams.values.tolist() == [["sample_name", tag, bam_path]]

    @pytest.mark.parametrize("kwargs", [{"sample_name": "A"}, {"bam_path": "/a.bam"}])
    def test_construction_on_an_empty_container_raises(self, kwargs):
        with pytest.raises(ValueError, match="empty LongData"):
            LongData(**kwargs)

    @pytest.mark.parametrize(
        "table, error, match",
        [
            ([["sample_name", "B"]], TypeError, "must be a pandas DataFrame"),
            (pd.DataFrame({"sample_col": ["sample_name"], "sample_name": ["x"]}), ValueError, r"\['path'\]"),
            (pd.DataFrame({"sample_col": ["ghost"], "sample_name": ["A"], "path": ["/A.bam"]}),
             ValueError, "absent from obs"),
            (pd.DataFrame({"sample_col": ["sample_name"] * 2, "sample_name": ["A", "A"], "path": ["/1", "/2"]}),
             ValueError, "duplicate"),
            (pd.DataFrame({"sample_col": ["sample_name"], "sample_name": [None], "path": ["/A.bam"]}),
             ValueError, r"missing \(NA/None\)"),
            (pd.DataFrame({"sample_col": ["sample_name"], "sample_name": ["A"], "path": [""]}),
             ValueError, "blank/empty"),
        ],
        ids=["not-a-frame", "missing-column", "unknown-sample-col", "duplicate-key", "null-name", "empty-path"],
    )
    def test_setter_rejects_invalid_tables(self, gene_adata, table, error, match):
        ldata = LongData({"gene": gene_adata}, bam_path="/A.bam")
        before = ldata.bams.copy()
        with pytest.raises(error, match=match):
            ldata.bams = table
        pd.testing.assert_frame_equal(ldata.bams, before)

    def test_setter_accepts_rows_for_absent_samples_and_none_clears(self, gene_adata):
        ldata = LongData({"gene": gene_adata}, sample_name="A")
        ldata.bams = pd.DataFrame({
            "sample_col": ["sample_name"] * 2, "sample_name": ["A", "B"], "path": ["/A.bam", "/B.bam"],
        })
        assert ldata.bams["sample_name"].tolist() == ["A", "B"]
        ldata.bams = None
        assert ldata.bams is None

    def test_add_bam_tags_cells_including_categorical_obs_and_rejects_str(self, gene_adata, cell_names):
        ldata = LongData({"gene": gene_adata})
        ldata.add_bam("/A.bam", sample_name="A", cells=cell_names[:2])
        assert ldata.obs["sample_name"].tolist()[:2] == ["A", "A"]
        assert ldata.obs["sample_name"].iloc[2:].isna().all()
        # Categorical obs[sample_col] accepts a brand-new sample category cleanly.
        ldata.obs["sample_name"] = ldata.obs["sample_name"].astype("category")
        ldata.add_bam("/B.bam", sample_name="B", cells=cell_names[2:])
        assert ldata.obs["sample_name"].astype(str).tolist() == ["A", "A", "B", "B", "B", "B"]

        with pytest.raises(TypeError, match="iterable of obs_names"):
            ldata.add_bam("/C.bam", sample_name="C", cells="c0")

    def test_add_bam_with_no_cells_registers_the_row_only(self, gene_adata):
        ldata = LongData({"gene": gene_adata})
        ldata.add_bam("/A.bam", sample_name="A", cells=[])
        assert ldata.bams["sample_name"].tolist() == ["A"]
        assert ldata.obs["sample_name"].isna().all()

    def test_add_bam_overwrites_only_when_asked(self, gene_adata, cell_names):
        ldata = LongData({"gene": gene_adata}, sample_name="X")
        ldata.add_bam("/A.bam", sample_name="A", cells=cell_names[:1], overwrite=True)
        assert ldata.obs["sample_name"].tolist() == ["A"] + ["X"] * 5

    @pytest.mark.parametrize(
        "path, sample_name, cells, match",
        [
            ("/B.bam", "B", ["bogus"], "not in obs.index"),
            ("/A_other.bam", "A", None, "update_bam_path"),
            ("/B.bam", "B", ["c0"], "overwrite=True"),
        ],
        ids=["unknown-cell", "conflicting-path", "tagged-cell"],
    )
    def test_rejected_add_bam_changes_nothing(self, gene_adata, path, sample_name, cells, match):
        ldata = LongData({"gene": gene_adata})
        ldata.add_bam("/A.bam", sample_name="A", cells=["c0"])
        obs, bams = ldata.obs.copy(), ldata.bams.copy()
        with pytest.raises(ValueError, match=match):
            ldata.add_bam(path, sample_name=sample_name, cells=cells)
        pd.testing.assert_frame_equal(ldata.obs, obs)
        pd.testing.assert_frame_equal(ldata.bams, bams)

    def test_update_bam_path_and_copy_on_write_isolation(self, gene_adata):
        ldata = LongData({"gene": gene_adata}, bam_path="/A.bam")
        ldata.bams.loc[1] = ["sample_name", "B", "/B.bam"]
        sub = ldata.subset_obs(["c0", "c1"])
        sub.update_bam_path("A", "/A_sub.bam")
        assert ldata.bams.loc[0, "path"] == "/A.bam"  # parent untouched!
        assert sub.bams.loc[0, "path"] == "/A_sub.bam"

        ldata.update_bam_path("A", "/A_moved.bam")
        ldata.update_bam_path("B", "/B_moved.bam")
        assert ldata.bams["path"].tolist() == ["/A_moved.bam", "/B_moved.bam"]
        assert (ldata.obs["sample_name"] == "A").all()

    @pytest.mark.parametrize(
        "kwargs, match",
        [({}, "no column 'sample_name'"), ({"sample_name": "A"}, "is empty"), ({"bam_path": "/B.bam"}, "no row")],
        ids=["no-column", "no-table", "no-row"],
    )
    def test_update_bam_path_needs_a_registered_sample(self, gene_adata, kwargs, match):
        ldata = LongData({"gene": gene_adata}, **kwargs)
        with pytest.raises(ValueError, match=match):
            ldata.update_bam_path("A", "/A.bam")
