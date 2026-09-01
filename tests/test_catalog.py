"""Tests for TranscriptCatalog repr, copy, queries, and event detection."""

from __future__ import annotations

import numpy as np
import pytest
import scipy.sparse as sp

from lrdata import TranscriptCatalog, merge_catalogs


class TestValidation:
    def test_tx2junctions_must_be_sparse(self, minimal_catalog):
        with pytest.raises(TypeError, match="scipy.sparse"):
            TranscriptCatalog(
                genes=minimal_catalog.genes,
                transcripts=minimal_catalog.transcripts,
                exons=minimal_catalog.exons,
                junctions=minimal_catalog.junctions,
                tx2junctions=np.zeros((2, 3), dtype=bool),  # dense
            )

    def test_shape_mismatch_raises(self, minimal_catalog):
        with pytest.raises(ValueError, match="shape"):
            TranscriptCatalog(
                genes=minimal_catalog.genes,
                transcripts=minimal_catalog.transcripts,
                exons=minimal_catalog.exons,
                junctions=minimal_catalog.junctions,
                tx2junctions=sp.csr_matrix((1, 1)),  # wrong shape
            )

    def test_missing_gene_ref_raises(self, minimal_catalog):
        tx_bad = minimal_catalog.transcripts.copy()
        tx_bad["gene_id"] = ["gene1", "gene_missing"]
        with pytest.raises(ValueError, match="not present"):
            TranscriptCatalog(
                genes=minimal_catalog.genes,
                transcripts=tx_bad,
                exons=minimal_catalog.exons,
                junctions=minimal_catalog.junctions,
                tx2junctions=minimal_catalog.tx2junctions,
            )


class TestRepr:
    def test_repr_shows_sizes_and_optionals(self, minimal_catalog):
        r = repr(minimal_catalog)
        assert "1 genes" in r
        assert "2 transcripts" in r
        assert "3 junctions" in r
        assert "cds: absent" in r
        assert "utr: absent" in r
        assert "events: absent" in r

    def test_repr_with_events(self, minimal_catalog):
        minimal_catalog.detect_events(types=["SE"])
        r = repr(minimal_catalog)
        assert "events: detected" in r


class TestCopy:
    def test_deep_copy_independent(self, minimal_catalog):
        cp = minimal_catalog.copy()
        cp.transcripts.loc["tx1", "length"] = 999
        assert minimal_catalog.transcripts.loc["tx1", "length"] != 999

    def test_copy_includes_optional_tables(self, minimal_catalog):
        minimal_catalog.detect_events(types=["SE"])
        cp = minimal_catalog.copy()
        assert cp.events is not None
        assert len(cp.events) == len(minimal_catalog.events)
        assert cp.events is not minimal_catalog.events


class TestQueries:
    def test_get_exons(self, minimal_catalog):
        ex = minimal_catalog.get_exons("tx1")
        assert len(ex) == 3
        assert list(ex["exon_number"]) == [1, 2, 3]

    def test_get_exons_unknown_raises(self, minimal_catalog):
        with pytest.raises(KeyError):
            minimal_catalog.get_exons("nonexistent")

    def test_get_junctions(self, minimal_catalog):
        jids = minimal_catalog.get_junctions("tx1")
        assert "chr1:201-399:+" in jids
        assert "chr1:501-699:+" in jids
        assert "chr1:201-699:+" not in jids

    def test_txs_containing(self, minimal_catalog):
        txs = minimal_catalog.txs_containing("chr1:201-699:+")
        assert txs == ["tx2"]


class TestDetectEvents:
    def test_se_detection(self, minimal_catalog):
        events = minimal_catalog.detect_events(types=["SE"])
        assert len(events) == 1
        assert events.iloc[0]["event_type"] == "SE"
        assert events.iloc[0]["gene_id"] == "gene1"

    def test_unknown_event_type_raises(self, minimal_catalog):
        with pytest.raises(ValueError, match="Unknown"):
            minimal_catalog.detect_events(types=["NOPE"])


class TestMergeCatalogs:
    def test_union_of_features(self, make_catalog):
        # tx1 shared; tx2 only in A, tx3 only in B; each with its own junction.
        a = make_catalog(
            {"tx1": (100, 200), "tx2": (300, 400)},
            {"j1": (200, 300)}, {"tx2": ["j1"]},
        )
        b = make_catalog(
            {"tx1": (100, 200), "tx3": (500, 600)},
            {"j2": (400, 500)}, {"tx3": ["j2"]},
        )
        m = merge_catalogs([a, b])
        assert set(m.transcripts.index) == {"tx1", "tx2", "tx3"}
        assert set(m.junctions.index) == {"j1", "j2"}
        assert m.tx2junctions.shape == (3, 2)
        # per-tx junctions survive the axis remap
        assert m.get_junctions("tx2") == ["j1"]
        assert m.get_junctions("tx3") == ["j2"]
        assert m.get_junctions("tx1") == []
        # child tables unioned by tx_id
        assert set(m.exons["tx_id"]) == {"tx1", "tx2", "tx3"}

    def test_identical_inputs_merge_unchanged(
        self, make_catalog, assert_catalogs_equal,
    ):
        a = make_catalog(
            {"tx1": (100, 200), "tx2": (300, 400)},
            {"j1": (200, 300)}, {"tx2": ["j1"]},
        )
        m = merge_catalogs([a, a.copy()])
        assert set(m.transcripts.index) == {"tx1", "tx2"}
        assert_catalogs_equal(m, a)

    def test_locus_conflict_raises(self, make_catalog):
        a = make_catalog({"tx1": (100, 200)})
        b = make_catalog({"tx1": (100, 999)})  # same id, different end
        with pytest.raises(ValueError, match="different loci"):
            merge_catalogs([a, b])

    def test_warns_when_no_shared_transcripts(self, make_catalog):
        a = make_catalog({"tx1": (100, 200)})
        b = make_catalog({"txZ": (100, 200)})  # disjoint ids (e.g. unharmonised)
        with pytest.warns(UserWarning, match="share no transcript ids"):
            merge_catalogs([a, b])

    def test_single_catalog_is_copy(self, make_catalog, assert_catalogs_equal):
        a = make_catalog({"tx1": (100, 200)})
        m = merge_catalogs([a])
        assert m is not a
        assert_catalogs_equal(m, a)


class TestBatchAccessors:
    def test_transcripts_of_gene(self, minimal_catalog):
        assert minimal_catalog.transcripts_of_gene("gene1") == ["tx1", "tx2"]
        with pytest.raises(KeyError):
            minimal_catalog.transcripts_of_gene("nope")

    def test_exons_of(self, minimal_catalog):
        out = minimal_catalog.exons_of(["tx2", "tx1"])
        assert list(out["tx_id"]) == ["tx1", "tx1", "tx1", "tx2", "tx2"]
        with pytest.raises(KeyError):
            minimal_catalog.exons_of(["tx1", "ghost"])

    def test_junction_ids_by_coords(self, minimal_catalog):
        idx = minimal_catalog.junction_ids_by_coords()
        assert idx[("chr1", 201, 399, "+")] == "chr1:201-399:+"
        assert len(idx) == 3


class TestAnnotate:
    def test_annotate_transcripts_aligns_and_fills(self, minimal_catalog):
        import pandas as pd

        minimal_catalog.annotate_transcripts(
            pd.DataFrame({"flag": [True]}, index=pd.Index(["tx2"], name="tx_id"))
        )
        col = minimal_catalog.transcripts["flag"]
        assert bool(col.loc["tx2"])
        assert pd.isna(col.loc["tx1"])

    def test_locus_columns_are_protected(self, minimal_catalog):
        import pandas as pd

        with pytest.raises(ValueError, match="locus"):
            minimal_catalog.annotate_transcripts(
                pd.DataFrame({"start": [1]}, index=pd.Index(["tx1"]))
            )

    def test_unknown_ids_raise(self, minimal_catalog):
        import pandas as pd

        with pytest.raises(ValueError, match="not in transcripts"):
            minimal_catalog.annotate_transcripts(
                pd.DataFrame({"x": [1]}, index=pd.Index(["ghost"]))
            )

    def test_annotate_junctions(self, minimal_catalog):
        import pandas as pd

        minimal_catalog.annotate_junctions(
            pd.DataFrame(
                {"maxent_5p": [1.0, 2.0, 3.0]},
                index=minimal_catalog.junctions.index,
            )
        )
        assert list(minimal_catalog.junctions["maxent_5p"]) == [1.0, 2.0, 3.0]
