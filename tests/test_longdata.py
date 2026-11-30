"""Tests for ``lrdata._core.longdata``: the ``LongData`` container and its BAM provenance."""

from __future__ import annotations

import mudata
import numpy as np
import pandas as pd
import pytest
import scipy.sparse as sp
from anndata import AnnData

from lrdata import LongData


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


def _mudata(mods):
    with mudata.set_options(pull_on_update=False):
        return mudata.MuData(mods)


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

    @pytest.mark.parametrize(
        "mods, error, match",
        [
            ({"a": _adata(["c0"]), "b": {"not": "anndata"}}, TypeError, "'b' must be AnnData"),
            ({"a": _adata(["c0", "c1"]), "b": _adata(["c0", "x"])}, ValueError, "disagree"),
            ({"a": _adata(["c0", "c1"]), "b": _adata([])}, ValueError, r"\['b'\] are empty while others"),
        ],
        ids=["not-anndata", "cell-sets", "one-empty"],
    )
    def test_inconsistent_modalities_raise(self, mods, error, match):
        with pytest.raises(error, match=match):
            LongData(mods)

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

    @pytest.mark.parametrize(
        "value, error, match",
        [({"not": "anndata"}, TypeError, "must be AnnData"), (_adata(["x", "y"]), ValueError, "disagree")],
        ids=["not-anndata", "cell-sets"],
    )
    def test_invalid_assignment_raises(self, ldata, value, error, match):
        with pytest.raises(error, match=match):
            ldata.mod["other"] = value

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
        calls = []
        update = mudata.MuData.update
        monkeypatch.setattr(mudata.MuData, "update", lambda self: calls.append(1) or update(self))
        ldata.mod["transcript"] = transcript_adata
        assert len(calls) == 1

    def test_align_to_repairs_the_order(self, cell_names):
        ldata = LongData({"gene": _adata(cell_names, prefix="g"), "tx": _adata(cell_names, prefix="t")})
        tx = ldata["tx"]
        dict.__setitem__(ldata.mod, "tx", tx[cell_names[::-1]].copy())
        ldata.align_to("gene")
        assert list(ldata["tx"].obs_names) == cell_names
        assert _by_cell(ldata["tx"]) == _by_cell(tx)

    def test_align_to_rejects_a_different_cell_set(self, ldata):
        ldata["transcript"].obs_names = ["rogue", *ldata["transcript"].obs_names[1:]]
        with pytest.raises(ValueError, match="repair barcodes"):
            ldata.align_to("gene")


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

    def test_mirror_catalog_columns(self, cell_names, minimal_catalog):
        tx = _adata(cell_names)
        tx.var_names = ["tx1", "ghost"]
        ldata = LongData({"transcript": tx}, catalog=minimal_catalog)
        ldata.mirror_catalog_columns("transcript", ["length"])
        col = ldata["transcript"].var["length"]
        assert col.loc["tx1"] == 701
        assert pd.isna(col.loc["ghost"])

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

    def test_repr(self, gene_adata, transcript_adata, minimal_catalog):
        lines = repr(LongData(
            {"gene": gene_adata, "transcript": transcript_adata}, catalog=minimal_catalog, bam_path="/a.bam",
        )).splitlines()
        assert lines[0] == "LongData object with n_obs x n_vars = 6 x 9"
        assert lines[1] == "  2 modalities"
        assert [ln.split() for ln in lines[2:4]] == [["gene:", "6", "x", "4"], ["transcript:", "6", "x", "5"]]
        assert lines[4:] == ["  catalog: present", "  bams: 1 row"]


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
        ],
        ids=["not-a-frame", "missing-column", "unknown-sample-col", "duplicate-key"],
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

    def test_add_bam_tags_the_given_cells(self, gene_adata, cell_names):
        ldata = LongData({"gene": gene_adata})
        ldata.add_bam("/A.bam", sample_name="A", cells=cell_names[:2])
        assert ldata.obs["sample_name"].tolist()[:2] == ["A", "A"]
        assert ldata.obs["sample_name"].iloc[2:].isna().all()
        ldata.add_bam("/A.bam", sample_name="A")  # cells=None tags all, the row is not repeated
        assert (ldata.obs["sample_name"] == "A").all()
        assert ldata.bams.values.tolist() == [["sample_name", "A", "/A.bam"]]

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

    def test_update_bam_path(self, gene_adata):
        ldata = LongData({"gene": gene_adata}, bam_path="/A.bam")
        ldata.bams.loc[1] = ["sample_name", "B", "/B.bam"]  # a sample no current cell carries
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
