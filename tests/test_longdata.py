"""Tests for LongData construction, views, assignment, copy, and repr."""

from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
import pytest
import scipy.sparse as sp
from anndata import AnnData

from lrdata import LongData, TranscriptCatalog


def _make_adata(obs_names, n_vars=2, var_prefix="v"):
    return AnnData(
        X=sp.csr_matrix(np.zeros((len(obs_names), n_vars))),
        obs=pd.DataFrame(index=list(obs_names)),
        var=pd.DataFrame(index=[f"{var_prefix}{j}" for j in range(n_vars)]),
    )


class TestConstruction:
    def test_empty(self):
        ldata = LongData()
        assert ldata.n_obs == 0
        assert ldata.n_vars == 0
        assert ldata.catalog is None
        assert ldata.bams is None

    def test_dict_construction(self, gene_adata, transcript_adata):
        ldata = LongData(
            {"gene": gene_adata, "transcript": transcript_adata}
        )
        assert set(ldata.mod) == {"gene", "transcript"}
        assert ldata.n_obs == gene_adata.n_obs

    def test_arbitrary_modality_names(self):
        ld = LongData({
            "anything_goes": _make_adata(["a", "b"], var_prefix="a"),
            "another": _make_adata(["a", "b"], var_prefix="b"),
        })
        assert set(ld.mod) == {"anything_goes", "another"}

    def test_non_anndata_modality_raises_type_error(self):
        with pytest.raises(TypeError, match="AnnData"):
            LongData({"bad": {"not": "anndata"}})

    def test_cell_set_mismatch_raises(self):
        a = _make_adata(["a", "b", "c"])
        b = _make_adata(["a", "b", "x"])
        with pytest.raises(ValueError, match="disagree"):
            LongData({"first": a, "second": b})

    def test_cell_order_reordered(self):
        ref = ["c0", "c1", "c2"]
        a = _make_adata(ref, var_prefix="a")
        b = _make_adata(["c2", "c0", "c1"], var_prefix="b")
        # mark b with distinguishable obs columns so we can verify
        b.obs["src"] = ["c2", "c0", "c1"]
        ldata = LongData({"first": a, "second": b})
        assert list(ldata.mod["second"].obs_names) == ref
        assert list(ldata.mod["second"].obs["src"]) == ref

    def test_one_empty_with_nonempty_raises(self):
        empty = _make_adata([])
        full = _make_adata(["a", "b"])
        with pytest.raises(ValueError, match="empty"):
            LongData({"first": full, "empty": empty})

    def test_all_empty_allowed(self):
        a = _make_adata([], var_prefix="a")
        b = _make_adata([], var_prefix="b")
        ldata = LongData({"first": a, "second": b})
        assert ldata.n_obs == 0

    def test_no_pull_on_update_warning(self, gene_adata):
        """LongData construction must not emit mudata FutureWarnings."""
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            LongData({"gene": gene_adata})
        pull_warnings = [
            w for w in caught
            if "pull_on_update" in str(w.message)
        ]
        assert pull_warnings == []


class TestIndexing:
    def test_string_returns_modality(self, ldata, gene_adata):
        assert ldata["gene"] is ldata.mod["gene"]

    def test_slice_returns_longdata_view(self, ldata):
        view = ldata[:3, :]
        assert isinstance(view, LongData)
        assert view.is_view
        assert view.n_obs == 3

    def test_view_shares_catalog(self, gene_adata, minimal_catalog):
        ldata = LongData({"gene": gene_adata}, catalog=minimal_catalog)
        view = ldata[:2, :]
        assert view.catalog is ldata.catalog

    def test_view_catalog_through_constructor_view_branch(
        self, gene_adata, minimal_catalog,
    ):
        # Direct view construction path (not via __getitem__)
        ldata = LongData({"gene": gene_adata}, catalog=minimal_catalog)
        view = LongData(ldata, as_view=True, index=(slice(0, 2), slice(None)))
        assert view.catalog is ldata.catalog


class TestCatalogSlot:
    def test_unset_returns_none(self, gene_adata):
        ldata = LongData({"gene": gene_adata})
        assert ldata.catalog is None

    def test_set_clear(self, gene_adata, minimal_catalog):
        ldata = LongData({"gene": gene_adata})
        ldata.catalog = minimal_catalog
        assert ldata.catalog is minimal_catalog
        ldata.catalog = None
        assert ldata.catalog is None

    def test_wrong_type_raises(self, gene_adata):
        ldata = LongData({"gene": gene_adata})
        with pytest.raises(TypeError, match="TranscriptCatalog"):
            ldata.catalog = "not a catalog"
        with pytest.raises(TypeError):
            ldata.catalog = {"genes": "x"}

    def test_copy_deep_copies_catalog(
        self, gene_adata, minimal_catalog, assert_catalogs_equal,
    ):
        ldata = LongData({"gene": gene_adata}, catalog=minimal_catalog)
        cp = ldata.copy()
        assert cp.catalog is not ldata.catalog
        assert_catalogs_equal(cp.catalog, ldata.catalog)


class TestModAssignment:
    def test_aligned_assignment(self, ldata, junction_adata):
        ldata.mod["junction"] = junction_adata
        assert "junction" in ldata.mod
        # update() ran: n_vars now reflects junctions too
        assert ldata.n_vars == 4 + 5 + 2

    def test_misaligned_set_raises(self, gene_adata):
        ldata = LongData({"gene": gene_adata})
        other = _make_adata(["x", "y"])
        with pytest.raises(ValueError, match="disagree"):
            ldata.mod["transcript"] = other

    def test_reordered_assignment_silent(self, gene_adata, cell_names):
        ldata = LongData({"gene": gene_adata})
        reversed_obs = list(reversed(cell_names))
        b = AnnData(
            X=sp.csr_matrix(np.zeros((len(reversed_obs), 1))),
            obs=pd.DataFrame(index=reversed_obs),
            var=pd.DataFrame(index=["v0"]),
        )
        ldata.mod["other"] = b
        assert list(ldata.mod["other"].obs_names) == list(
            ldata.mod["gene"].obs_names
        )

    def test_non_anndata_raises(self, gene_adata):
        ldata = LongData({"gene": gene_adata})
        with pytest.raises(TypeError, match="AnnData"):
            ldata.mod["foo"] = {"not": "anndata"}

    def test_assignment_calls_update_once(
        self, gene_adata, transcript_adata, monkeypatch,
    ):
        ldata = LongData({"gene": gene_adata})

        from mudata import MuData

        call_counter = {"n": 0}
        original_update = MuData.update

        def counting_update(self):
            call_counter["n"] += 1
            return original_update(self)

        monkeypatch.setattr(MuData, "update", counting_update)
        ldata.mod["transcript"] = transcript_adata
        # exactly one update call from the AlignedModDict path
        assert call_counter["n"] == 1


class TestRepr:
    def test_repr_basic(self, ldata):
        r = repr(ldata)
        assert "LongData" in r
        assert "gene" in r and "transcript" in r
        assert "catalog: absent" in r

    def test_repr_with_catalog(self, gene_adata, minimal_catalog):
        ldata = LongData({"gene": gene_adata}, catalog=minimal_catalog)
        assert "catalog: present" in repr(ldata)

    def test_repr_with_bams(self, gene_adata):
        ldata = LongData({"gene": gene_adata}, bam_path="/tmp/a.bam")
        r = repr(ldata)
        assert "bams: 1 row" in r


class TestPromotion:
    def test_promotion_preserves_catalog(self, gene_adata, minimal_catalog):
        # Build a LongData with catalog, promote via constructor.
        ldata = LongData({"gene": gene_adata}, catalog=minimal_catalog)
        promoted = LongData(ldata)
        assert promoted.catalog is ldata.catalog  # auto-propagated

    def test_promotion_rejects_non_shared_cells(self):
        import mudata
        from mudata import MuData
        a = _make_adata(["c0", "c1"], var_prefix="a")
        b = _make_adata(["x0", "x1"], var_prefix="b")  # disjoint cells
        # Build the source MuData under our quiet option so it does
        # not emit the upstream pull_on_update FutureWarning we're
        # trying to keep out of our own test surface.
        with mudata.set_options(pull_on_update=False):
            mdata = MuData({"a": a, "b": b})
        with pytest.raises(ValueError, match="shared cells"):
            LongData(mdata)


class TestContainerPrimitives:
    def test_require(self, ldata):
        assert ldata.require("gene") is ldata.mod["gene"]
        with pytest.raises(ValueError, match="not present"):
            ldata.require("bogus")

    def test_subset_obs_shares_catalog_and_keeps_uns(
        self, gene_adata, minimal_catalog,
    ):
        import numpy as np

        ldata = LongData(
            {"gene": gene_adata}, catalog=minimal_catalog, bam_path="/A.bam",
        )
        ldata.uns["note"] = {"k": 1}
        mask = np.zeros(ldata.n_obs, dtype=bool)
        mask[:2] = True
        sub = ldata.subset_obs(mask)
        assert sub.n_obs == 2
        assert sub.catalog is ldata.catalog
        assert list(sub.bams["path"]) == ["/A.bam"]
        assert sub.uns["note"] == {"k": 1}
        assert ldata.n_obs == 6

    def test_subset_obs_rejects_modality_names(self, ldata):
        with pytest.raises(TypeError, match="modality name"):
            ldata.subset_obs("gene")

    def test_align_to_reorders_below_the_invariant(self, ldata):
        tx = ldata.mod["transcript"]
        rev = list(reversed(list(tx.obs_names)))
        dict.__setitem__(ldata.mod, "transcript", tx[rev].copy())
        ldata.align_to("gene")
        assert list(ldata.mod["transcript"].obs_names) == list(
            ldata.mod["gene"].obs_names
        )

    def test_align_to_set_mismatch_raises(self, ldata):
        tx = ldata.mod["transcript"]
        names = list(tx.obs_names)
        names[0] = "rogue"
        tx.obs_names = names
        with pytest.raises(ValueError, match="repair barcodes"):
            ldata.align_to("gene")

    def test_mirror_catalog_columns(self, cell_names, minimal_catalog):
        import numpy as np
        import pandas as pd
        import scipy.sparse as sp
        from anndata import AnnData

        tx = AnnData(
            X=sp.csr_matrix(np.ones((len(cell_names), 2))),
            obs=pd.DataFrame(index=cell_names),
            var=pd.DataFrame(index=["tx1", "ghost"]),
        )
        ldata = LongData({"transcript": tx}, catalog=minimal_catalog)
        ldata.mirror_catalog_columns("transcript", ["length"])
        col = ldata.mod["transcript"].var["length"]
        assert col.loc["tx1"] == 701
        assert pd.isna(col.loc["ghost"])

    def test_mirror_requires_known_modality_and_column(
        self, ldata, minimal_catalog,
    ):
        ldata.catalog = minimal_catalog
        with pytest.raises(ValueError, match="no catalog table"):
            ldata.mirror_catalog_columns("apa", ["x"])
        with pytest.raises(ValueError, match="not in catalog"):
            ldata.mirror_catalog_columns("gene", ["nope"])
