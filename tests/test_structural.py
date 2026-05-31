"""Tests for the structural modules: gtf, events, and splice_graph."""

from __future__ import annotations

import textwrap

import pytest

from lrdata._core.events import detect_events
from lrdata._core.gtf import parse_gtf
from lrdata._core.splice_graph import build_splice_graph


_HAPPY_GTF = textwrap.dedent(
    """\
    chr1	test	gene	100	800	.	+	.	gene_id "gene1"; gene_name "G1";
    chr1	test	transcript	100	800	.	+	.	gene_id "gene1"; transcript_id "tx1";
    chr1	test	exon	100	200	.	+	.	gene_id "gene1"; transcript_id "tx1"; exon_number "1";
    chr1	test	exon	400	500	.	+	.	gene_id "gene1"; transcript_id "tx1"; exon_number "2";
    chr1	test	exon	700	800	.	+	.	gene_id "gene1"; transcript_id "tx1"; exon_number "3";
    chr1	test	transcript	100	800	.	+	.	gene_id "gene1"; transcript_id "tx2";
    chr1	test	exon	100	200	.	+	.	gene_id "gene1"; transcript_id "tx2"; exon_number "1";
    chr1	test	exon	700	800	.	+	.	gene_id "gene1"; transcript_id "tx2"; exon_number "2";
    """
)


class TestGTF:
    def test_happy_path(self, tmp_path):
        gtf = tmp_path / "small.gtf"
        gtf.write_text(_HAPPY_GTF)
        tables = parse_gtf(gtf)
        assert set(tables["genes"].index) == {"gene1"}
        assert set(tables["transcripts"].index) == {"tx1", "tx2"}
        assert len(tables["exons"]) == 5
        # tx1 → 2 junctions, tx2 → 1 junction; deduped = 3 unique
        assert len(tables["junctions"]) == 3
        assert tables["tx2junctions"].shape == (2, 3)

    def test_missing_file(self, tmp_path):
        with pytest.raises(FileNotFoundError):
            parse_gtf(tmp_path / "nope.gtf")

    def test_malformed_line(self, tmp_path):
        gtf = tmp_path / "bad.gtf"
        gtf.write_text("chr1\ttest\tgene\t100\n")
        with pytest.raises(ValueError, match="9"):
            parse_gtf(gtf)

    def test_missing_transcript_id(self, tmp_path):
        gtf = tmp_path / "bad.gtf"
        gtf.write_text(
            'chr1\ttest\texon\t100\t200\t.\t+\t.\tgene_id "gene1";\n'
        )
        with pytest.raises(ValueError, match="transcript_id"):
            parse_gtf(gtf)


class TestEvents:
    def test_unknown_event_type_raises(self, minimal_catalog):
        with pytest.raises(ValueError, match="Unknown"):
            detect_events(
                minimal_catalog.transcripts,
                minimal_catalog.exons,
                minimal_catalog.junctions,
                types=["NOPE"],
            )

    def test_detects_se(self, minimal_catalog):
        events = detect_events(
            minimal_catalog.transcripts,
            minimal_catalog.exons,
            minimal_catalog.junctions,
            types=["SE"],
        )
        assert len(events) == 1
        assert events.iloc[0]["event_type"] == "SE"


class TestSpliceGraph:
    def test_builds(self, minimal_catalog):
        sg = build_splice_graph(minimal_catalog, "gene1")
        assert sg.gene_id == "gene1"
        assert sg.graph.number_of_nodes() > 0

    def test_unknown_gene_raises(self, minimal_catalog):
        with pytest.raises(KeyError):
            build_splice_graph(minimal_catalog, "bogus")

    def test_gene_without_transcripts_raises(self, minimal_catalog):
        import pandas as pd
        cat = minimal_catalog.copy()
        # Add a gene that has no transcripts referencing it.
        cat.genes.loc["empty_gene"] = pd.Series(
            {"chrom": "chr2", "start": 1, "end": 10, "strand": "+",
             "biotype": "", "name": ""},
        )
        with pytest.raises(ValueError, match="no transcripts"):
            build_splice_graph(cat, "empty_gene")
