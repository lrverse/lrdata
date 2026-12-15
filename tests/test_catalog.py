"""Tests for ``lrdata._core.catalog``: ``TranscriptCatalog`` and ``merge_catalogs``."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
import scipy.sparse as sp

from lrdata import TranscriptCatalog, merge_catalogs
from lrdata._core.catalog import _subtract_inclusive

# tx1 exons of ``minimal_catalog``: [100,200] [400,500] [700,800].
_CDS = pd.DataFrame([
    {"tx_id": "tx1", "chrom": "chr1", "start": 150, "end": 200, "strand": "+", "frame": "0"},
    {"tx_id": "tx1", "chrom": "chr1", "start": 400, "end": 500, "strand": "+", "frame": "0"},
    {"tx_id": "tx1", "chrom": "chr1", "start": 700, "end": 750, "strand": "+", "frame": "0"},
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
            (lambda c: {"genes": pd.concat([c.genes, c.genes])}, ValueError, r"genes\.index must be unique"),
            (lambda c: {"transcripts": pd.concat([c.transcripts, c.transcripts.iloc[[0]]])},
             ValueError, r"transcripts\.index must be unique"),
            (lambda c: {"junctions": pd.concat([c.junctions, c.junctions.iloc[[0]]])},
             ValueError, r"junctions\.index must be unique"),
            (lambda c: {"cds": _CDS.assign(tx_id=["tx1", "tx1", "ghost"])},
             ValueError, r"tx_id\(s\) in cds not present"),
            (lambda c: {"utr": pd.DataFrame([{"tx_id": "ghost", "side": "5p", "chrom": "chr1", "start": 100, "end": 120}])},
             ValueError, r"tx_id\(s\) in utr not present"),
            (lambda c: {"utr": pd.DataFrame([{"tx_id": "tx1", "side": "bad", "chrom": "chr1", "start": 100, "end": 120}])},
             ValueError, r"utr\['side'\] contains invalid"),
        ],
        ids=[
            "dense-incidence", "incidence-shape", "no-gene-id", "unknown-gene",
            "orphan-exon", "dup-gene-idx", "dup-tx-idx", "dup-junc-idx",
            "orphan-cds", "orphan-utr", "bad-utr-side",
        ],
    )
    def test_inconsistent_tables_raise(self, minimal_catalog, replace, error, match):
        with pytest.raises(error, match=match):
            _rebuild(minimal_catalog, **replace(minimal_catalog))

    def test_tx2junctions_coerced_to_csr_and_csc_cache_invalidated(self, minimal_catalog):
        cat = _rebuild(minimal_catalog, tx2junctions=minimal_catalog.tx2junctions.tocsc())
        assert isinstance(cat.tx2junctions, sp.csr_matrix)
        assert cat.txs_containing("chr1:201-699:+") == ["tx2"]
        # Reassigning tx2junctions invalidates the cached CSC transpose.
        flipped = sp.csc_matrix(np.array([[False, False, True], [True, True, False]]))
        cat.tx2junctions = flipped
        assert isinstance(cat.tx2junctions, sp.csr_matrix)
        assert cat.txs_containing("chr1:201-699:+") == ["tx1"]

    def test_plain_string_dtypes_and_tuple_normalization(self, minimal_catalog):
        assert not isinstance(minimal_catalog.genes["chrom"].dtype, pd.CategoricalDtype)
        assert not isinstance(minimal_catalog.transcripts["gene_id"].dtype, pd.CategoricalDtype)
        assert not isinstance(minimal_catalog.exons["tx_id"].dtype, pd.CategoricalDtype)
        # Standard pandas operations work without Categorical pitfalls.
        assert minimal_catalog.junctions["gene_id"].fillna("").tolist() == ["gene1"] * 3
        cp = minimal_catalog.copy()
        cp.genes.loc["gene1", "strand"] = "-"
        assert cp.genes.loc["gene1", "strand"] == "-"

        assert all(isinstance(v, tuple) for v in minimal_catalog.junctions["gene_ids_all"])
        # List inputs normalize to immutable tuples on construction.
        j = minimal_catalog.junctions.copy()
        j["gene_ids_all"] = [["gene1"]] * len(j)
        cat = _rebuild(minimal_catalog, junctions=j)
        assert cat.junctions["gene_ids_all"].tolist() == [("gene1",)] * 3

    def test_events_setter_validates_schema_and_fk(self, minimal_catalog):
        with pytest.raises(ValueError, match="missing required column"):
            minimal_catalog.events = pd.DataFrame({"x": [1]})
        with pytest.raises(ValueError, match=r"events\.index must be unique"):
            minimal_catalog.events = pd.DataFrame(
                {"event_type": ["SE", "SE"], "gene_id": ["gene1", "gene1"]},
                index=pd.Index(["e1", "e1"]),
            )
        with pytest.raises(ValueError, match=r"gene_id\(s\) in events not present"):
            minimal_catalog.events = pd.DataFrame(
                {"event_type": ["SE"], "gene_id": ["ghost"]},
                index=pd.Index(["e1"]),
            )

    @pytest.mark.parametrize("cow", [False, True], ids=["cow-off", "cow-on"])
    def test_row_index_caches_and_invalidates_under_cow(self, minimal_catalog, cow):
        with pd.option_context("mode.copy_on_write", cow):
            cat = minimal_catalog.copy()
            assert len(cat.get_exons("tx1")) == 3
            cached_order = cat._exon_idx._order
            assert len(cat.get_exons("tx2")) == 2
            assert cat._exon_idx._order is cached_order

            # Adding an unrelated column keeps the cache hot.
            cat.exons["extra"] = 1
            assert len(cat.get_exons("tx1")) == 3
            assert cat._exon_idx._order is cached_order

            # 1) In-place .loc mutation on key column invalidates & returns accurate rows.
            cat.exons.loc[0, "tx_id"] = "tx2"
            assert len(cat.get_exons("tx1")) == 2
            assert len(cat.get_exons("tx2")) == 3
            assert cat._exon_idx._order is not cached_order

            # 2) In-place sort_values invalidates & never returns another tx's exons.
            cat2 = minimal_catalog.copy()
            assert cat2.get_exons("tx1")["tx_id"].unique().tolist() == ["tx1"]
            cat2.exons.sort_values("start", inplace=True)
            ex1 = cat2.get_exons("tx1")
            ex2 = cat2.get_exons("tx2")
            assert ex1["tx_id"].unique().tolist() == ["tx1"] and len(ex1) == 3
            assert ex2["tx_id"].unique().tolist() == ["tx2"] and len(ex2) == 2

            # 3) In-place .loc / column replacement on transcripts & exons (harmonize pattern).
            cat3 = minimal_catalog.copy()
            assert len(cat3.get_exons("tx1")) == 3
            assert cat3.transcripts_of_gene("gene1") == ["tx1", "tx2"]
            cat3.genes.index = pd.Index(["G1"], name="gene_id")
            cat3.transcripts.index = pd.Index(["T1", "T2"], name="tx_id")
            cat3.transcripts["gene_id"] = ["G1", "G1"]
            cat3.exons["tx_id"] = cat3.exons["tx_id"].map({"tx1": "T1", "tx2": "T2"})
            assert cat3.transcripts_of_gene("G1") == ["T1", "T2"]
            assert len(cat3.get_exons("T1")) == 3
            assert len(cat3.get_exons("T2")) == 2

            # 4) In-place .loc on transcripts['gene_id'].
            cat4 = minimal_catalog.copy()
            cat4.genes = pd.concat([
                cat4.genes,
                pd.DataFrame(
                    {"chrom": ["chr1"], "start": [100], "end": [900], "strand": ["+"], "biotype": [""], "name": [""]},
                    index=pd.Index(["gene2"], name="gene_id"),
                ),
            ])
            assert cat4.transcripts_of_gene("gene1") == ["tx1", "tx2"]
            cat4.transcripts.loc["tx2", "gene_id"] = "gene2"
            assert cat4.transcripts_of_gene("gene1") == ["tx1"]
            assert cat4.transcripts_of_gene("gene2") == ["tx2"]

            # 5) Replacing via setter (and re-assigning same object) invalidates cache.
            cat5 = minimal_catalog.copy()
            assert len(cat5.get_exons("tx1")) == 3
            prev = cat5._exon_idx._order
            cat5.exons = cat5.exons[cat5.exons["exon_number"] != 2].copy()
            assert cat5.get_exons("tx1")["exon_number"].tolist() == [1, 3]
            rebuilt = cat5._exon_idx._order
            assert rebuilt is not prev
            cat5.exons = cat5.exons
            assert len(cat5.get_exons("tx1")) == 2
            assert cat5._exon_idx._order is not rebuilt

            # 6) pandas StringDtype("python") ExtensionArray (_ndarray token branch).
            cat6 = minimal_catalog.copy()
            cat6.exons = cat6.exons.assign(tx_id=cat6.exons["tx_id"].astype("string[python]"))
            assert len(cat6.get_exons("tx1")) == 3
            s_order = cat6._exon_idx._order
            assert len(cat6.get_exons("tx2")) == 2
            assert cat6._exon_idx._order is s_order
            cat6.exons.loc[0, "tx_id"] = "tx2"
            assert len(cat6.get_exons("tx1")) == 2 and len(cat6.get_exons("tx2")) == 3

    @pytest.mark.parametrize("cow", [False, True], ids=["cow-off", "cow-on"])
    def test_row_index_without_buffer_token_rebuilds_and_skips_missing_keys(self, cow):
        from lrdata._core.catalog import _RowIndex

        with pd.option_context("mode.copy_on_write", cow):
            df = pd.DataFrame({"k": pd.array([7, None, 5, 7], dtype="Int64")})
            idx = _RowIndex()
            assert idx.rows(df, "k", 7).tolist() == [0, 3]
            assert idx.rows(df, "k", 5).tolist() == [2]
            assert idx.rows_many(df, "k", [5, 7, 9]).tolist() == [2, 0, 3]
            df.loc[1, "k"] = 5
            assert idx.rows(df, "k", 5).tolist() == [1, 2]

            empty = df.iloc[:0]
            assert idx.rows(empty, "k", 7).size == 0
            assert idx.rows_many(empty, "k", [5, 7]).size == 0
            assert idx.rows(df, "k", 7).tolist() == [0, 3]

    def test_main_table_and_matrix_setters_validate(self, minimal_catalog):
        cat = minimal_catalog
        # Reject invalid types / broken FKs / shape mismatches without mutating state.
        with pytest.raises(TypeError, match="DataFrame"):
            cat.genes = {"not": "df"}  # type: ignore[assignment]
        with pytest.raises(ValueError, match="not present in genes"):
            cat.genes = cat.genes.iloc[0:0].copy()
        with pytest.raises(ValueError, match="does not match tx2junctions rows"):
            cat.transcripts = pd.DataFrame({"x": [1]})
        with pytest.raises(ValueError, match="gene_id"):
            cat.transcripts = pd.DataFrame({"x": [1, 2]}, index=cat.transcripts.index)
        with pytest.raises(ValueError, match="not present in transcripts"):
            cat.exons = pd.DataFrame({"tx_id": ["ghost"]})
        with pytest.raises(ValueError, match="does not match tx2junctions columns"):
            cat.junctions = cat.junctions.iloc[:1].copy()
        with pytest.raises(ValueError, match="tx2junctions shape"):
            cat.tx2junctions = sp.csr_matrix((1, 1), dtype=bool)
        # Original tables remain intact after failed assignments.
        assert list(cat.genes.index) == ["gene1"]
        assert list(cat.transcripts.index) == ["tx1", "tx2"]
        assert len(cat.exons) == 5

        # Valid reassignments succeed; transcripts setter invalidates _tx_gene_idx
        # and junctions setter normalizes list -> tuple.
        assert cat.transcripts_of_gene("gene1") == ["tx1", "tx2"]
        cached_tx_order = cat._tx_gene_idx._order
        cat.transcripts = cat.transcripts.assign(score=[1.0, 2.0])
        assert cat.transcripts["score"].tolist() == [1.0, 2.0]
        assert cat.transcripts_of_gene("gene1") == ["tx1", "tx2"]
        assert cat._tx_gene_idx._order is not cached_tx_order

        j = cat.junctions.copy()
        j["gene_ids_all"] = [["gene1"]] * len(j)
        cat.junctions = j
        assert cat.junctions["gene_ids_all"].tolist() == [("gene1",)] * 3


class TestAccessors:
    def test_exons_are_ordered_whatever_the_table_order(self, minimal_catalog):
        cat = _rebuild(minimal_catalog, exons=minimal_catalog.exons.iloc[::-1])
        assert cat.get_exons("tx1")["exon_number"].tolist() == [1, 2, 3]
        out = cat.exons_of(["tx2", "tx1"])
        assert list(zip(out["tx_id"], out["exon_number"])) == [
            ("tx1", 1), ("tx1", 2), ("tx1", 3), ("tx2", 1), ("tx2", 2),
        ]
        assert cat.exons_of([]).empty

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
            ("get_exons", "ghost"), ("get_cds", "ghost"), ("get_utr", "ghost"),
            ("get_junctions", "ghost"), ("txs_containing", "chr9:1-2:+"),
            ("transcripts_of_gene", "ghost"), ("exons_of", ["tx1", "ghost"]),
            ("utrs_of", ["tx1", "ghost"]),
        ],
    )
    def test_unknown_ids_raise(self, minimal_catalog, method, arg):
        with pytest.raises(KeyError):
            getattr(minimal_catalog, method)(arg)


class TestUtr:
    def test_cds_rows_and_typed_empties(self, minimal_catalog):
        empty_cds = minimal_catalog.get_cds("tx1")
        assert empty_cds.empty
        assert list(empty_cds.columns) == ["tx_id", "chrom", "start", "end", "strand", "frame"]
        assert empty_cds["start"].dtype == np.int64
        empty_utr = minimal_catalog.get_utr("tx1")
        assert empty_utr.empty
        assert list(empty_utr.columns) == ["tx_id", "side", "chrom", "start", "end"]
        assert empty_utr["start"].dtype == np.int64

        cat = _rebuild(minimal_catalog, cds=_CDS)
        assert cat.get_cds("tx1")["start"].tolist() == [150, 400, 700]
        assert cat.get_cds("tx2").empty
        assert list(cat.get_cds("tx2").columns) == ["tx_id", "chrom", "start", "end", "strand", "frame"]

    def test_explicit_table_takes_precedence_and_validates_side(self, minimal_catalog):
        explicit = pd.DataFrame([
            {"tx_id": "tx1", "side": "5p", "chrom": "chr1", "start": 100, "end": 120},
            {"tx_id": "tx1", "side": "3p", "chrom": "chr1", "start": 790, "end": 800},
        ])
        cat = _rebuild(minimal_catalog, cds=_CDS, utr=explicit)
        assert cat.get_utr("tx1")["end"].tolist() == [120, 800]
        assert cat.get_utr("tx1", side="3p")["start"].tolist() == [790]
        with pytest.raises(ValueError, match="side must be"):
            cat.get_utr("tx1", side="bad")

    @pytest.mark.parametrize("strand, sides", [("+", ["5p", "3p"]), ("-", ["3p", "5p"])])
    def test_derived_as_exons_minus_cds(self, minimal_catalog, strand, sides):
        cat = _on_strand(_rebuild(minimal_catalog, cds=_CDS), strand)
        utr = cat.get_utr("tx1")
        assert list(utr.columns) == ["tx_id", "side", "chrom", "start", "end"]
        assert list(zip(utr["start"], utr["end"], utr["side"])) == [(100, 149, sides[0]), (751, 800, sides[1])]
        assert cat.get_utr("tx1", side=sides[1])["start"].tolist() == [751]

    def test_derived_utr_excludes_internal_cds_gaps_and_rejects_unstranded(self, minimal_catalog):
        # Gap [420..440] inside exon2 [400..500] between CDS pieces must NOT become 5p/3p UTR.
        gapped_cds = pd.DataFrame([
            {"tx_id": "tx1", "chrom": "chr1", "start": 150, "end": 200, "strand": "+", "frame": "0"},
            {"tx_id": "tx1", "chrom": "chr1", "start": 400, "end": 419, "strand": "+", "frame": "0"},
            {"tx_id": "tx1", "chrom": "chr1", "start": 441, "end": 500, "strand": "+", "frame": "0"},
            {"tx_id": "tx1", "chrom": "chr1", "start": 700, "end": 750, "strand": "+", "frame": "0"},
        ])
        cat = _rebuild(minimal_catalog, cds=gapped_cds)
        utr = cat.get_utr("tx1")
        assert list(zip(utr["start"], utr["end"], utr["side"])) == [(100, 149, "5p"), (751, 800, "3p")]

        unstranded = _on_strand(_rebuild(minimal_catalog, cds=_CDS), ".")
        with pytest.raises(ValueError, match=r"strand '\.'"):
            unstranded.get_utr("tx1")

    def test_utrs_of_explicit_and_derived(self, minimal_catalog):
        cat = _rebuild(minimal_catalog, cds=_CDS)
        derived = cat.utrs_of(["tx2", "tx1"])
        assert list(zip(derived["tx_id"], derived["side"], derived["start"], derived["end"])) == [
            ("tx1", "5p", 100, 149), ("tx1", "3p", 751, 800),
        ]
        assert cat.utrs_of(["tx1"], side="3p")["start"].tolist() == [751]
        assert cat.utrs_of([]).empty

        explicit = pd.DataFrame([
            {"tx_id": "tx1", "side": "5p", "chrom": "chr1", "start": 100, "end": 120},
            {"tx_id": "tx2", "side": "3p", "chrom": "chr1", "start": 780, "end": 800},
        ])
        cat_exp = _rebuild(minimal_catalog, cds=_CDS, utr=explicit)
        batch = cat_exp.utrs_of(["tx1", "tx2"])
        assert list(zip(batch["tx_id"], batch["side"], batch["start"])) == [("tx1", "5p", 100), ("tx2", "3p", 780)]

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


class TestSubsetAndRename:
    def test_subset_clears_dangling_junction_gene_id(self, minimal_catalog):
        # Manually crafted catalog whose junction.gene_ids_all omits the kept gene
        # must not retain a dropped gene_id after subsetting.
        genes = pd.concat([
            minimal_catalog.genes,
            pd.DataFrame(
                {"chrom": ["chr1"], "start": [1000], "end": [2000], "strand": ["+"], "biotype": [""], "name": [""]},
                index=pd.Index(["gene2"], name="gene_id"),
            ),
        ])
        junc = minimal_catalog.junctions.copy()
        junc["gene_id"] = "gene2"
        junc["gene_ids_all"] = [("gene2",)] * len(junc)
        cat = _rebuild(minimal_catalog, genes=genes, junctions=junc)
        sub = cat.subset(gene_ids=["gene1"])
        assert set(sub.junctions["gene_id"]) == {""}
        assert all(t == () for t in sub.junctions["gene_ids_all"])

    def test_subset_by_tx_and_gene_preserves_integrity(self, minimal_catalog):
        cat = _rebuild(minimal_catalog, cds=_CDS)
        cat.detect_events()

        sub_tx = cat.subset(tx_ids=["tx2"])
        assert list(sub_tx.genes.index) == ["gene1"]
        assert list(sub_tx.transcripts.index) == ["tx2"]
        assert list(sub_tx.junctions.index) == ["chr1:201-699:+"]
        assert sub_tx.tx2junctions.shape == (1, 1)
        assert sub_tx.get_junctions("tx2") == ["chr1:201-699:+"]
        assert sub_tx.cds.empty
        assert sub_tx.events is None  # events invalidated when subsetting transcripts

        sub_gene = cat.subset(gene_ids=["gene1"])
        assert list(sub_gene.transcripts.index) == ["tx1", "tx2"]
        assert len(sub_gene.events) == 1

        with pytest.raises(ValueError, match="pass at least one"):
            cat.subset()
        # Combining gene_ids and tx_ids intersects them cleanly.
        both = cat.subset(gene_ids=["gene1"], tx_ids=["tx1"])
        assert list(both.transcripts.index) == ["tx1"]
        with pytest.raises(KeyError):
            cat.subset(gene_ids=["ghost"])

    def test_rename_ids_dict_and_callable(self, minimal_catalog):
        cat = _rebuild(minimal_catalog, cds=_CDS)
        cat.detect_events(include_transcripts=True)

        ren = cat.rename_ids(
            gene_map={"gene1": "G1_NEW"},
            tx_map=lambda t: f"renamed_{t}",
        )
        assert list(ren.genes.index) == ["G1_NEW"]
        assert list(ren.transcripts.index) == ["renamed_tx1", "renamed_tx2"]
        assert ren.transcripts["gene_id"].tolist() == ["G1_NEW", "G1_NEW"]
        assert set(ren.exons["tx_id"]) == {"renamed_tx1", "renamed_tx2"}
        assert set(ren.cds["tx_id"]) == {"renamed_tx1"}
        assert ren.junctions["gene_id"].tolist() == ["G1_NEW"] * 3
        assert ren.junctions["gene_ids_all"].tolist() == [("G1_NEW",)] * 3
        assert ren.events["gene_id"].tolist() == ["G1_NEW"]
        assert ren.events.index[0].startswith("G1_NEW;SE:")
        assert ren.events["inclusion_transcripts"].iloc[0] == ("renamed_tx1",)
        assert ren.events["exclusion_transcripts"].iloc[0] == ("renamed_tx2",)

        # Colliding target IDs raise cleanly.
        with pytest.raises(ValueError, match="duplicate"):
            cat.rename_ids(tx_map={"tx1": "tx2"})

        # Missing junction gene_id values stay NA instead of becoming "nan".
        j_na = cat.junctions.copy()
        j_na.iloc[0, j_na.columns.get_loc("gene_id")] = np.nan
        cat_na = _rebuild(cat, junctions=j_na)
        ren_na = cat_na.rename_ids(gene_map={"gene1": "G1_NEW"})
        assert pd.isna(ren_na.junctions["gene_id"].iloc[0])
        assert ren_na.junctions["gene_id"].iloc[1] == "G1_NEW"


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
        cp.junctions.iloc[0, cp.junctions.columns.get_loc("start")] = 0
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
        minimal_catalog.annotate_genes(pd.DataFrame({"pathway": ["WNT"]}, index=pd.Index(["gene1"], name="gene_id")))
        assert minimal_catalog.genes.loc["gene1", "pathway"] == "WNT"
        minimal_catalog.annotate_transcripts(pd.DataFrame({"flag": [True]}, index=pd.Index(["tx2"], name="tx_id")))
        col = minimal_catalog.transcripts["flag"]
        assert bool(col.loc["tx2"])
        assert pd.isna(col.loc["tx1"])
        scores = pd.DataFrame({"maxent_5p": [3.0, 1.0]}, index=minimal_catalog.junctions.index[[2, 0]])
        minimal_catalog.annotate_junctions(scores)
        assert minimal_catalog.junctions["maxent_5p"].tolist()[::2] == [1.0, 3.0]

    @pytest.mark.parametrize(
        "method, column",
        [("annotate_genes", "chrom"), ("annotate_transcripts", "gene_id"), ("annotate_junctions", "start")],
    )
    def test_locus_columns_are_protected(self, minimal_catalog, method, column):
        table = getattr(minimal_catalog, method.split("_")[1])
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

    def test_single_catalog_is_a_copy_with_events_cleared(self, minimal_catalog):
        minimal_catalog.detect_events()
        m = merge_catalogs([minimal_catalog])
        assert m is not minimal_catalog
        assert m.events is None
        pd.testing.assert_frame_equal(m.genes, minimal_catalog.genes)

    def test_gene_span_widens_and_gene_ids_all_unions(self, make_catalog):
        a = make_catalog(
            {"tx1": (100, 200)}, {"j1": (201, 299)}, {"tx1": ["j1"]},
            gene_id="g1", gene_span=(100, 500),
        )
        b = make_catalog(
            {"tx1": (100, 200), "tx2": (50, 900)}, {"j1": (201, 299)}, {"tx1": ["j1"], "tx2": ["j1"]},
            gene_id="g1", gene_span=(50, 900),
        )
        m = merge_catalogs([a, b])
        assert m.genes.loc["g1", ["start", "end"]].tolist() == [50, 900]

        # Same junction referenced by g1 in A and g2 in B -> gene_ids_all is union ("g1", "g2").
        c = make_catalog(
            {"tx3": (100, 400)}, {"j1": (201, 299)}, {"tx3": ["j1"]},
            gene_id="g2", gene_span=(100, 400),
        )
        with pytest.warns(UserWarning, match="share no transcript ids"):
            m2 = merge_catalogs([a, c])
        assert m2.junctions.loc["j1", "gene_ids_all"] == ("g1", "g2")

    def test_first_input_wins_and_explicit_false_eliminated(self, make_catalog):
        a = make_catalog({"tx1": (100, 200)}, {"j1": (201, 299)}, {"tx1": ["j1"]})
        b = make_catalog({"tx1": (100, 200), "tx3": (500, 600)}, {"j1": (201, 299)}, {"tx3": ["j1"]})
        b.transcripts.loc["tx1", "name"] = "renamed"
        a.cds = pd.DataFrame({"tx_id": ["tx1"], "chrom": "chr1", "start": [120], "end": [200], "strand": "+", "frame": "0"})
        b.cds = pd.DataFrame({"tx_id": ["tx1", "tx3"], "chrom": "chr1", "start": [150, 520], "end": 200, "strand": "+", "frame": "0"})
        a.events = pd.DataFrame(columns=["event_type", "gene_id"])
        b.events = pd.DataFrame(columns=["event_type", "gene_id"])
        # Inject an explicit False stored entry into a.tx2junctions.
        a.tx2junctions = sp.csr_matrix(([False], ([0], [0])), shape=(1, 1), dtype=bool)
        m = merge_catalogs([a, b])
        assert m.transcripts.loc["tx1", "name"] == ""
        assert list(zip(m.cds["tx_id"], m.cds["start"])) == [("tx1", 120), ("tx3", 520)]
        assert m.events is None
        assert m.get_junctions("tx1") == []
        assert m.get_junctions("tx3") == ["j1"]
        assert m.tx2junctions.nnz == 1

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
