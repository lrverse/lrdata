"""Tests for TranscriptCatalog repr, copy, queries, and event detection.

The ``fingerprint()`` contract lives in its own module,
``tests/test_fingerprint.py``.
"""

from __future__ import annotations

import numpy as np
import pytest
import scipy.sparse as sp

from lrdata import TranscriptCatalog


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

    def test_register_caches(self, minimal_catalog):
        rec1 = minimal_catalog.register("tx1")
        rec2 = minimal_catalog.register("tx1")
        assert rec1 is rec2
        assert "exons" in rec1
        assert rec1["strand"] == "+"
        assert rec1["chrom"] == "chr1"

    def test_register_unknown_raises(self, minimal_catalog):
        with pytest.raises(KeyError):
            minimal_catalog.register("bogus")

    def test_clear_register(self, minimal_catalog):
        rec1 = minimal_catalog.register("tx1")
        minimal_catalog.clear_register()
        rec2 = minimal_catalog.register("tx1")
        assert rec1 is not rec2  # cache cleared, fresh build


class TestDetectEvents:
    def test_se_detection(self, minimal_catalog):
        events = minimal_catalog.detect_events(types=["SE"])
        assert len(events) == 1
        assert events.iloc[0]["event_type"] == "SE"
        assert events.iloc[0]["gene_id"] == "gene1"

    def test_unknown_event_type_raises(self, minimal_catalog):
        with pytest.raises(ValueError, match="Unknown"):
            minimal_catalog.detect_events(types=["NOPE"])
