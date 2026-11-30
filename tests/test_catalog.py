"""Tests for ``lrdata._core.catalog``: ``TranscriptCatalog`` and ``merge_catalogs``."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from lrdata import TranscriptCatalog, merge_catalogs
from lrdata._core.catalog import _subtract_inclusive

# tx1 exons of ``minimal_catalog``: [100,200] [400,500] [700,800].
_CDS = pd.DataFrame([
    {"tx_id": "tx1", "chrom": "chr1", "start": 150, "end": 200, "strand": "+", "frame": 0},
    {"tx_id": "tx1", "chrom": "chr1", "start": 400, "end": 500, "strand": "+", "frame": 0},
    {"tx_id": "tx1", "chrom": "chr1", "start": 700, "end": 750, "strand": "+", "frame": 0},
])


def _rebuild(cat, **tables):
    """A catalog with *cat*'s tables, some of them replaced."""
    kwargs = {name: getattr(cat, name) for name in (
        "genes", "transcripts", "exons", "junctions", "tx2junctions", "cds", "utr", "events",
    )}
    return TranscriptCatalog(**{**kwargs, **tables})


def _on_strand(cat, strand):
    """*cat* with every transcript, exon and CDS row moved to *strand*."""
    tables = {name: getattr(cat, name).assign(strand=strand) for name in ("transcripts", "exons", "cds")}
    return _rebuild(cat, **tables)


class TestValidation:
    @pytest.mark.parametrize(
        "replace, error, match",
        [
            (lambda c: {"tx2junctions": c.tx2junctions.toarray()}, TypeError, "scipy.sparse"),
            (lambda c: {"tx2junctions": c.tx2junctions[:, :2]}, ValueError, r"shape \(2, 2\)"),
            (lambda c: {"transcripts": c.transcripts.drop(columns="gene_id")}, ValueError, "'gene_id' column"),
            (lambda c: {"transcripts": c.transcripts.assign(gene_id=["gene1", "ghost"])},
             ValueError, r"gene_id\(s\) in transcripts not present"),
            (lambda c: {"exons": pd.concat([c.exons, c.exons.iloc[[0]].assign(tx_id="ghost")])},
             ValueError, r"tx_id\(s\) in exons not present"),
        ],
        ids=["dense-incidence", "incidence-shape", "no-gene-id", "unknown-gene", "orphan-exon"],
    )
    def test_inconsistent_tables_raise(self, minimal_catalog, replace, error, match):
        with pytest.raises(error, match=match):
            _rebuild(minimal_catalog, **replace(minimal_catalog))


class TestAccessors:
    def test_exons_are_ordered_whatever_the_table_order(self, minimal_catalog):
        cat = _rebuild(minimal_catalog, exons=minimal_catalog.exons.iloc[::-1])
        assert cat.get_exons("tx1")["exon_number"].tolist() == [1, 2, 3]
        out = cat.exons_of(["tx2", "tx1"])
        assert list(zip(out["tx_id"], out["exon_number"])) == [
            ("tx1", 1), ("tx1", 2), ("tx1", 3), ("tx2", 1), ("tx2", 2),
        ]

    def test_incidence_lookups(self, minimal_catalog):
        assert minimal_catalog.get_junctions("tx1") == ["chr1:201-399:+", "chr1:501-699:+"]
        assert minimal_catalog.get_junctions("tx2") == ["chr1:201-699:+"]
        assert minimal_catalog.txs_containing("chr1:201-699:+") == ["tx2"]
        assert minimal_catalog.transcripts_of_gene("gene1") == ["tx1", "tx2"]

    def test_junction_ids_by_coords_inverts_the_table(self, minimal_catalog):
        j = minimal_catalog.junctions
        assert minimal_catalog.junction_ids_by_coords() == {
            (c, s, e, st): jid for jid, c, s, e, st in zip(j.index, j["chrom"], j["start"], j["end"], j["strand"])
        }

    @pytest.mark.parametrize(
        "method, arg",
        [
            ("get_exons", "ghost"), ("get_junctions", "ghost"), ("txs_containing", "chr9:1-2:+"),
            ("transcripts_of_gene", "ghost"), ("exons_of", ["tx1", "ghost"]),
        ],
    )
    def test_unknown_ids_raise(self, minimal_catalog, method, arg):
        with pytest.raises(KeyError):
            getattr(minimal_catalog, method)(arg)


class TestUtr:
    def test_cds_rows(self, minimal_catalog):
        assert minimal_catalog.get_cds("tx1").empty
        assert minimal_catalog.get_utr("tx1").empty  # nothing to derive a UTR from
        cat = _rebuild(minimal_catalog, cds=_CDS)
        assert cat.get_cds("tx1")["start"].tolist() == [150, 400, 700]
        assert cat.get_cds("tx2").empty

    def test_explicit_table_takes_precedence(self, minimal_catalog):
        explicit = pd.DataFrame([
            {"tx_id": "tx1", "side": "5p", "chrom": "chr1", "start": 100, "end": 120},
            {"tx_id": "tx1", "side": "3p", "chrom": "chr1", "start": 790, "end": 800},
        ])
        cat = _rebuild(minimal_catalog, cds=_CDS, utr=explicit)
        assert cat.get_utr("tx1")["end"].tolist() == [120, 800]
        assert cat.get_utr("tx1", side="3p")["start"].tolist() == [790]

    @pytest.mark.parametrize("strand, sides", [("+", ["5p", "3p"]), ("-", ["3p", "5p"])])
    def test_derived_as_exons_minus_cds(self, minimal_catalog, strand, sides):
        cat = _on_strand(_rebuild(minimal_catalog, cds=_CDS), strand)
        utr = cat.get_utr("tx1")
        assert list(utr.columns) == ["tx_id", "side", "chrom", "start", "end"]
        assert list(zip(utr["start"], utr["end"], utr["side"])) == [(100, 149, sides[0]), (751, 800, sides[1])]
        assert cat.get_utr("tx1", side=sides[1])["start"].tolist() == [751]

    def test_cds_over_every_exonic_base_leaves_no_utr(self, minimal_catalog):
        cds = minimal_catalog.get_exons("tx1").drop(columns="exon_number")
        cat = _rebuild(minimal_catalog, cds=cds)
        utr = cat.get_utr("tx1")
        assert utr.empty
        assert list(utr.columns) == ["tx_id", "side", "chrom", "start", "end"]

    def test_cds_outside_exons_raises(self, minimal_catalog):
        cat = _rebuild(minimal_catalog, cds=_CDS.assign(start=[50, 400, 700]))
        with pytest.raises(ValueError, match="outside its exons"):
            cat.get_utr("tx1")

    def test_subtract_inclusive_matches_base_sets(self):
        rng = np.random.default_rng(0)
        for _ in range(300):
            cuts = np.sort(rng.choice(np.arange(1, 200), size=2 * rng.integers(1, 5), replace=False))
            a = [(int(s), int(e)) for s, e in cuts.reshape(-1, 2)]
            b = [tuple(sorted(map(int, rng.integers(1, 200, size=2)))) for _ in range(rng.integers(0, 5))]
            out = _subtract_inclusive(a, b)
            bases = [p for s, e in out for p in range(s, e + 1)]
            expected = {p for s, e in a for p in range(s, e + 1)} - {p for s, e in b for p in range(s, e + 1)}
            assert len(bases) == len(set(bases))
            assert set(bases) == expected


class TestTableLifecycle:
    def test_detect_events_stores_and_overwrites(self, minimal_catalog):
        events = minimal_catalog.detect_events(types=["SE"])
        assert minimal_catalog.events is events
        assert events["event_type"].tolist() == ["SE"]
        minimal_catalog.detect_events(types=["RI"])
        assert minimal_catalog.events.empty

    def test_copy_is_independent(self, minimal_catalog):
        cat = _rebuild(minimal_catalog, cds=_CDS)
        cat.detect_events()
        before = {n: getattr(cat, n).copy() for n in ("genes", "transcripts", "exons", "junctions", "cds", "events")}
        cp = cat.copy()
        cp.genes.loc["gene1", "name"] = "X"
        cp.transcripts.loc["tx1", "length"] = 0
        cp.exons.loc[0, "end"] = 0
        cp.junctions.iloc[0, cp.junctions.columns.get_loc("motif")] = "X"
        cp.cds.loc[0, "end"] = 0
        cp.events.iloc[0, cp.events.columns.get_loc("alt_end")] = 0
        cp.tx2junctions.data[:] = False
        for name, table in before.items():
            pd.testing.assert_frame_equal(getattr(cat, name), table)
        assert cat.get_junctions("tx2") == ["chr1:201-699:+"]

    def test_repr(self, minimal_catalog):
        assert repr(minimal_catalog).splitlines() == [
            "TranscriptCatalog: 1 genes, 2 transcripts, 3 junctions",
            "  cds: absent", "  utr: absent", "  events: absent",
        ]
        cat = _rebuild(minimal_catalog, cds=_CDS)
        cat.detect_events()
        assert repr(cat).splitlines()[1:] == ["  cds: present", "  utr: absent", "  events: detected (1)"]


class TestAnnotate:
    def test_columns_align_by_id(self, minimal_catalog):
        minimal_catalog.annotate_transcripts(pd.DataFrame({"flag": [True]}, index=pd.Index(["tx2"], name="tx_id")))
        col = minimal_catalog.transcripts["flag"]
        assert bool(col.loc["tx2"])
        assert pd.isna(col.loc["tx1"])
        scores = pd.DataFrame({"maxent_5p": [3.0, 1.0]}, index=minimal_catalog.junctions.index[[2, 0]])
        minimal_catalog.annotate_junctions(scores)
        assert minimal_catalog.junctions["maxent_5p"].tolist()[::2] == [1.0, 3.0]

    @pytest.mark.parametrize(
        "method, column", [("annotate_transcripts", "gene_id"), ("annotate_junctions", "start")],
    )
    def test_locus_columns_are_protected(self, minimal_catalog, method, column):
        table = minimal_catalog.transcripts if method == "annotate_transcripts" else minimal_catalog.junctions
        with pytest.raises(ValueError, match="locus"):
            getattr(minimal_catalog, method)(pd.DataFrame({column: [1]}, index=table.index[:1]))

    def test_unknown_ids_raise(self, minimal_catalog):
        with pytest.raises(ValueError, match="not in transcripts"):
            minimal_catalog.annotate_transcripts(pd.DataFrame({"x": [1]}, index=pd.Index(["ghost"])))


class TestMergeCatalogs:
    def test_union_of_features(self, make_catalog):
        # tx1 shared; tx2 only in A, tx3 only in B; each with its own junction.
        a = make_catalog({"tx1": (100, 200), "tx2": (300, 400)}, {"j1": (200, 300)}, {"tx2": ["j1"]})
        b = make_catalog({"tx1": (100, 200), "tx3": (500, 600)}, {"j2": (400, 500)}, {"tx3": ["j2"]})
        m = merge_catalogs([a, b])
        assert list(m.transcripts.index) == ["tx1", "tx2", "tx3"]
        assert list(m.junctions.index) == ["j1", "j2"]
        assert [m.get_junctions(t) for t in ("tx1", "tx2", "tx3")] == [[], ["j1"], ["j2"]]
        assert sorted(m.exons["tx_id"]) == ["tx1", "tx2", "tx3"]

    def test_identical_inputs_merge_unchanged(self, make_catalog, assert_catalogs_equal):
        a = make_catalog({"tx1": (100, 200), "tx2": (300, 400)}, {"j1": (200, 300)}, {"tx2": ["j1"]})
        assert_catalogs_equal(merge_catalogs([a, a.copy()]), a)

    def test_single_catalog_is_a_copy(self, make_catalog, assert_catalogs_equal):
        a = make_catalog({"tx1": (100, 200)})
        m = merge_catalogs([a])
        assert m is not a
        assert_catalogs_equal(m, a)

    def test_first_input_wins_and_events_are_dropped(self, make_catalog):
        a = make_catalog({"tx1": (100, 200)})
        b = make_catalog({"tx1": (100, 200), "tx3": (500, 600)})
        b.transcripts.loc["tx1", "name"] = "renamed"
        a.cds = pd.DataFrame({"tx_id": ["tx1"], "chrom": "chr1", "start": [120], "end": [200], "strand": "+"})
        b.cds = pd.DataFrame({"tx_id": ["tx1", "tx3"], "chrom": "chr1", "start": [150, 520], "end": 200, "strand": "+"})
        a.events = b.events = pd.DataFrame(columns=["event_type"])
        m = merge_catalogs([a, b])
        assert m.transcripts.loc["tx1", "name"] == ""
        assert list(zip(m.cds["tx_id"], m.cds["start"])) == [("tx1", 120), ("tx3", 520)]
        assert m.events is None

    def test_empty_input_raises(self):
        with pytest.raises(ValueError, match="no catalogs"):
            merge_catalogs([])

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
