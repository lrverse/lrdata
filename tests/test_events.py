"""Tests for ``lrdata._core.events``: local splicing events as SUPPA2 defines them."""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from lrdata import TranscriptCatalog
from lrdata._core.events import detect_events

DATA = Path(__file__).parent / "data"

# One minimal layout per event type: {tx_id: exons}, 1-based inclusive.
_LAYOUTS = {
    "SE": {"in": [(100, 200), (400, 500), (700, 800)], "out": [(100, 200), (700, 800)]},
    "A5SS": {"long": [(100, 300), (400, 500)], "short": [(100, 200), (400, 500)]},
    "A3SS": {"long": [(100, 200), (300, 500)], "short": [(100, 200), (400, 500)]},
    "RI": {"spliced": [(100, 200), (400, 500)], "retained": [(100, 500)]},
    "MX": {"a": [(100, 200), (300, 400), (900, 1000)], "b": [(100, 200), (600, 700), (900, 1000)]},
    "AF": {"a": [(100, 200), (500, 600)], "b": [(300, 400), (500, 600)]},
    "AL": {"a": [(100, 200), (500, 600)], "b": [(100, 200), (800, 900)]},
}


class TestEventTypes:
    @pytest.mark.parametrize(
        "event_type, event_id, alt, inclusion, exclusion",
        [
            ("SE", "G;SE:chr1:200-400:500-700:+", (400, 500),
             ("chr1:201-399:+", "chr1:501-699:+"), ("chr1:201-699:+",)),
            ("A5SS", "G;A5:chr1:300-400:200-400:+", (201, 300), ("chr1:301-399:+",), ("chr1:201-399:+",)),
            ("A3SS", "G;A3:chr1:200-300:200-400:+", (300, 399), ("chr1:201-299:+",), ("chr1:201-399:+",)),
            ("RI", "G;RI:chr1:100:200-400:500:+", (201, 399), (), ("chr1:201-399:+",)),
            ("MX", "G;MX:chr1:200-300:400-900:200-600:700-900:+", (300, 700),
             ("chr1:201-299:+", "chr1:401-899:+"), ("chr1:201-599:+", "chr1:701-899:+")),
            ("AF", "G;AF:chr1:100:200-500:300:400-500:+", (100, 400), ("chr1:201-499:+",), ("chr1:401-499:+",)),
            ("AL", "G;AL:chr1:200-500:600:200-800:900:+", (500, 900), ("chr1:201-499:+",), ("chr1:201-799:+",)),
        ],
    )
    def test_each_layout_is_exactly_its_event(
        self, gene_catalog, event_type, event_id, alt, inclusion, exclusion,
    ):
        ev = gene_catalog(_LAYOUTS[event_type]).detect_events()
        assert list(ev.index) == [event_id]
        e = ev.iloc[0]
        assert (e["event_type"], e["gene_id"], e["chrom"], e["strand"]) == (event_type, "G", "chr1", "+")
        assert (e["alt_start"], e["alt_end"]) == alt
        assert e["inclusion_junctions"] == inclusion
        assert e["exclusion_junctions"] == exclusion

    @pytest.mark.parametrize(
        "layout, minus_type",
        [("SE", "SE"), ("RI", "RI"), ("MX", "MX"),
         ("A5SS", "A3SS"), ("A3SS", "A5SS"), ("AF", "AL"), ("AL", "AF")],
    )
    def test_minus_strand_mirrors_the_type_over_the_same_region(self, gene_catalog, layout, minus_type):
        plus = gene_catalog(_LAYOUTS[layout]).detect_events()
        minus = gene_catalog(_LAYOUTS[layout], strand="-").detect_events()
        assert minus["event_type"].tolist() == [minus_type]
        assert minus[["alt_start", "alt_end"]].values.tolist() == plus[["alt_start", "alt_end"]].values.tolist()

    def test_unstranded_gene_skips_directional_types_with_warning(self, gene_catalog):
        # SE is strand-symmetric -> detected; A5SS is directional -> skipped with warning.
        with pytest.warns(UserWarning, match="unstranded"):
            ev_se = gene_catalog(_LAYOUTS["SE"], strand=".").detect_events()
        assert ev_se["event_type"].tolist() == ["SE"]
        with pytest.warns(UserWarning, match="unstranded"):
            ev_a5 = gene_catalog(_LAYOUTS["A5SS"], strand=".").detect_events()
        assert ev_a5.empty

    @pytest.mark.parametrize(
        "txs, types",
        [
            ({"spliced": [(100, 200), (400, 500)], "long": [(50, 500)]}, []),
            ({"t1": [(100, 300), (500, 600)], "t2": [(250, 400), (500, 600)]}, ["A5SS"]),
        ],
        ids=["no-RI-without-exact-span", "no-AF-for-overlapping-exons"],
    )
    def test_near_misses(self, gene_catalog, txs, types):
        assert gene_catalog(txs).detect_events()["event_type"].tolist() == types


class TestOptions:
    def test_unknown_type_raises(self, minimal_catalog):
        with pytest.raises(ValueError, match=r"Unknown event types: \['NOPE'\]"):
            minimal_catalog.detect_events(types=["SE", "NOPE"])

    def test_genes_below_the_transcript_minimum_are_skipped_with_typed_empty(self, gene_catalog):
        ev = gene_catalog(_LAYOUTS["SE"]).detect_events(min_transcripts_per_gene=3)
        assert ev.empty
        assert ev.index.name == "event_id"
        assert list(ev.columns) == [
            "event_type", "gene_id", "chrom", "alt_start", "alt_end", "strand",
            "inclusion_junctions", "exclusion_junctions",
        ]
        assert ev["alt_start"].dtype == np.int64
        assert ev["event_type"].dtype == object

        ev_tx = gene_catalog(_LAYOUTS["SE"]).detect_events(
            min_transcripts_per_gene=3, include_transcripts=True,
        )
        assert list(ev_tx.columns)[-2:] == ["inclusion_transcripts", "exclusion_transcripts"]

    def test_min_transcripts_applied_after_exon_filtering(self, minimal_catalog):
        # Drop tx2's exons so only 1 transcript has exons; min_transcripts_per_gene=2 skips gene1.
        exons = minimal_catalog.exons[minimal_catalog.exons["tx_id"] == "tx1"].copy()
        ev = detect_events(
            minimal_catalog.transcripts, exons, minimal_catalog.junctions,
            min_transcripts_per_gene=2,
        )
        assert ev.empty

    def test_intron_missing_from_the_junctions_raises(self, minimal_catalog):
        with pytest.raises(ValueError, match="chr1:201-699:\\+ of a gene1 transcript is missing"):
            detect_events(
                minimal_catalog.transcripts, minimal_catalog.exons,
                minimal_catalog.junctions.drop(index="chr1:201-699:+"),
            )

    def test_order_does_not_depend_on_the_hash_seed(self, gtf_file):
        exons = {
            "t1": [(100, 200), (400, 500), (700, 900), (1200, 1400), (1700, 2000)],
            "t2": [(100, 250), (380, 520), (650, 900), (1150, 1400), (1650, 2000)],
            "t3": [(100, 300), (350, 520), (680, 950), (1100, 1450), (1600, 2000)],
            "t4": [(100, 2000)],
            "t5": [(100, 200), (400, 900), (1200, 2000)],
        }
        rows = []
        for tx, blocks in exons.items():
            rows.append(f'chr1\tt\ttranscript\t100\t2000\t.\t+\t.\tgene_id "G"; transcript_id "{tx}";')
            rows += [f'chr1\tt\texon\t{a}\t{b}\t.\t+\t.\tgene_id "G"; transcript_id "{tx}";' for a, b in blocks]
        path = gtf_file("\n".join(rows) + "\n")
        code = (
            "import sys; from lrdata import TranscriptCatalog; "
            "print('|'.join(TranscriptCatalog.from_gtf(sys.argv[1]).detect_events().index))"
        )
        orders = {
            subprocess.run(
                [sys.executable, "-c", code, str(path)], capture_output=True, text=True, check=True,
                env={**os.environ, "PYTHONHASHSEED": seed},
            ).stdout
            for seed in ("1", "2", "3", "4")
        }
        assert len(orders) == 1
        assert orders.pop().count("|") >= 4


FLANK_SUM_MX = ("ENSMUSG00000005043.13;MX:chr11:119346837-119347688:119347891-119350924:"
                "119347784-119349540:119349621-119349977:-")


@pytest.fixture(scope="module")
def suppa2_catalog():
    cat = TranscriptCatalog.from_gtf(DATA / "suppa2_vM24_subset.gtf.gz")
    cat.detect_events(include_transcripts=True)
    return cat


@pytest.fixture(scope="module")
def suppa2_events():
    return pd.read_csv(DATA / "suppa2_vM24_subset_strict.ioe.gz", sep="\t", index_col=0)


class TestSuppa2Parity:
    """``detect_events`` against SUPPA2 ``generateEvents`` itself."""

    def test_event_ids_match_suppa2(self, suppa2_catalog, suppa2_events):
        assert set(suppa2_events.index) - set(suppa2_catalog.events.index) == {FLANK_SUM_MX}
        assert set(suppa2_catalog.events.index) <= set(suppa2_events.index)

    def test_every_type_and_strand_is_covered(self, suppa2_catalog):
        events = suppa2_catalog.events
        covered = set(zip(events["event_type"], events["strand"]))
        assert covered == {(t, s) for t in ("SE", "A5SS", "A3SS", "RI", "MX", "AF", "AL") for s in "+-"}

    def test_inclusion_and_transcripts_match_suppa2(self, suppa2_catalog, suppa2_events):
        tx_row = {t: i for i, t in enumerate(suppa2_catalog.transcripts.index)}
        j_col = {j: i for i, j in enumerate(suppa2_catalog.junctions.index)}
        tx2j = suppa2_catalog.tx2junctions.tocsr()

        def carries(tx, junctions):
            return all(tx2j[tx_row[tx], j_col[j]] for j in junctions)

        for event_id, ev in suppa2_catalog.events.iterrows():
            alternative = set(suppa2_events.at[event_id, "alternative_transcripts"].split(","))
            others = set(suppa2_events.at[event_id, "total_transcripts"].split(",")) - alternative
            assert all(carries(t, ev["inclusion_junctions"]) for t in alternative), event_id
            assert all(carries(t, ev["exclusion_junctions"]) for t in others), event_id
            assert isinstance(ev["inclusion_transcripts"], tuple)
            assert isinstance(ev["exclusion_transcripts"], tuple)
            assert set(ev["inclusion_transcripts"]) == alternative, event_id
            assert set(ev["exclusion_transcripts"]) == others, event_id
