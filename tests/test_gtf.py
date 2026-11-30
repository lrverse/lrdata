"""Tests for ``lrdata._core.gtf``: GTF / GFF3 parsing into the catalog tables."""

from __future__ import annotations

import gzip
import textwrap

import numpy as np
import pytest

from lrdata import TranscriptCatalog
from lrdata._core.gtf import parse_gtf

# gene1: tx1 = three exons, tx2 skips the middle one.
_GTF = textwrap.dedent(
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

# A third isoform of gene1 reaching beyond its gene line on both sides.
_TX3 = (
    'chr1\ttest\ttranscript\t50\t900\t.\t+\t.\tgene_id "gene1"; transcript_id "tx3";\n'
    'chr1\ttest\texon\t50\t200\t.\t+\t.\tgene_id "gene1"; transcript_id "tx3";\n'
    'chr1\ttest\texon\t700\t900\t.\t+\t.\tgene_id "gene1"; transcript_id "tx3";\n'
)

# Ensembl-style GFF3: namespaced ids, SO gene/transcript types beyond the
# coding pair, child features of ET1, and a GENCODE-style stop_codon record
# (ID + Parent, but its parent is a transcript, so it is not one).
_GFF3 = textwrap.dedent(
    """\
    ##gff-version 3
    chr1	e	gene	100	800	.	+	.	ID=gene:EG1;Name=Alpha;biotype=protein_coding
    chr1	e	mRNA	100	800	.	+	.	ID=transcript:ET1;Parent=gene:EG1;biotype=protein_coding
    chr1	e	exon	100	200	.	+	.	Parent=transcript:ET1
    chr1	e	exon	700	800	.	+	.	Parent=transcript:ET1
    chr1	e	five_prime_UTR	100	149	.	+	.	Parent=transcript:ET1
    chr1	e	CDS	150	200	.	+	0	ID=CDS:EP1;Parent=transcript:ET1
    chr1	e	CDS	700	750	.	+	1	ID=CDS:EP1;Parent=transcript:ET1
    chr1	e	stop_codon	748	750	.	+	0	ID=stop_codon:ET1;Parent=transcript:ET1
    chr1	e	three_prime_UTR	751	800	.	+	.	Parent=transcript:ET1
    chr1	e	ncRNA_gene	2000	2800	.	-	.	ID=gene:EG2;Name=Mhrt;biotype=lncRNA
    chr1	e	lnc_RNA	2000	2800	.	-	.	ID=transcript:ET2;Parent=gene:EG2;biotype=lncRNA
    chr1	e	exon	2000	2100	.	-	.	Parent=transcript:ET2
    chr1	e	exon	2700	2800	.	-	.	Parent=transcript:ET2
    chr1	e	pseudogene	5000	5400	.	+	.	ID=gene:EG3;Name=Ps1
    chr1	e	pseudogenic_transcript	5000	5400	.	+	.	ID=transcript:ET3;Parent=gene:EG3
    chr1	e	exon	5000	5400	.	+	.	Parent=transcript:ET3
    """
)


def _incidence(tables):
    """``{tx_id: {junction_id, ...}}`` read off ``tx2junctions``."""
    m, jids = tables["tx2junctions"].tocsr(), tables["junctions"].index
    return {tx: set(jids[m[i].nonzero()[1]]) for i, tx in enumerate(tables["transcripts"].index)}


class TestGTF:
    def test_tables(self, gtf_file):
        t = parse_gtf(gtf_file(_GTF))
        assert list(t["genes"].index) == ["gene1"]
        assert t["genes"].loc["gene1", "name"] == "G1"
        tx = t["transcripts"]
        assert list(tx.index) == ["tx1", "tx2"]
        assert tx.loc["tx1", ["gene_id", "start", "end", "length"]].tolist() == ["gene1", 100, 800, 701]
        exon_numbers = t["exons"].groupby("tx_id")["exon_number"].apply(list).to_dict()
        assert exon_numbers == {"tx1": [1, 2, 3], "tx2": [1, 2]}
        assert _incidence(t) == {
            "tx1": {"chr1:201-399:+", "chr1:501-699:+"},
            "tx2": {"chr1:201-699:+"},
        }
        assert t["cds"] is None
        assert t["utr"] is None

    def test_gzipped_input(self, tmp_path):
        path = tmp_path / "small.gtf.gz"
        with gzip.open(path, "wt") as fh:
            fh.write(_GTF)
        assert list(parse_gtf(path)["transcripts"].index) == ["tx1", "tx2"]

    def test_id_base_drops_the_version_and_bambu_ids_are_novel(self, gtf_file):
        text = _GTF.replace('"tx1"', '"tx1.3"').replace('"tx2"', '"BambuTx2"')
        tx = parse_gtf(gtf_file(text))["transcripts"]
        assert tx.loc["tx1.3", ["id_base", "novel"]].tolist() == ["tx1", False]
        assert tx.loc["BambuTx2", ["id_base", "novel"]].tolist() == ["BambuTx2", True]

    def test_cds_and_sided_utr_rows(self, gtf_file):
        # GENCODE's side-less ``UTR`` rows are left out: the catalog derives
        # UTR sides from exon ∖ CDS instead.
        t = parse_gtf(gtf_file(_GTF + textwrap.dedent(
            """\
            chr1	test	CDS	150	200	.	+	0	gene_id "gene1"; transcript_id "tx1";
            chr1	test	CDS	400	500	.	+	2	gene_id "gene1"; transcript_id "tx1";
            chr1	test	CDS	700	750	.	+	0	gene_id "gene1"; transcript_id "tx1";
            chr1	test	five_prime_utr	100	149	.	+	.	gene_id "gene1"; transcript_id "tx1";
            chr1	test	three_prime_utr	751	800	.	+	.	gene_id "gene1"; transcript_id "tx1";
            chr1	test	UTR	100	149	.	+	.	gene_id "gene1"; transcript_id "tx1";
            """
        )))
        assert t["cds"][["tx_id", "start", "end", "frame"]].values.tolist() == [
            ["tx1", 150, 200, "0"], ["tx1", 400, 500, "2"], ["tx1", 700, 750, "0"],
        ]
        assert t["utr"][["tx_id", "side", "start", "end"]].values.tolist() == [
            ["tx1", "5p", 100, 149], ["tx1", "3p", 751, 800],
        ]


class TestGFF3:
    def test_levels_are_recognised_structurally(self, gtf_file):
        t = parse_gtf(gtf_file(_GFF3, "ens.gff3"))
        assert list(t["genes"].index) == ["EG1", "EG2", "EG3"]
        assert list(t["transcripts"].index) == ["ET1", "ET2", "ET3"]
        assert t["transcripts"].loc["ET2", ["gene_id", "biotype"]].tolist() == ["EG2", "lncRNA"]
        assert t["genes"].loc["EG2", "name"] == "Mhrt"
        assert t["exons"].groupby("tx_id").size().to_dict() == {"ET1": 2, "ET2": 2, "ET3": 1}
        assert "chr1:2101-2699:-" in t["junctions"].index

    def test_child_features(self, gtf_file):
        t = parse_gtf(gtf_file(_GFF3, "ens.gff3"))
        assert t["cds"][["tx_id", "start", "end"]].values.tolist() == [["ET1", 150, 200], ["ET1", 700, 750]]
        assert t["utr"][["tx_id", "side"]].values.tolist() == [["ET1", "5p"], ["ET1", "3p"]]

    def test_unresolvable_children_warn_and_drop(self, gtf_file):
        path = gtf_file(_GFF3 + "chr1\te\texon\t9000\t9100\t.\t+\t.\tParent=transcript:GHOST\n", "ghost.gff3")
        with pytest.warns(UserWarning, match="dropped 1"):
            t = parse_gtf(path)
        assert "GHOST" not in set(t["exons"]["tx_id"])


class TestGeneExtent:
    def test_gene_without_record_is_built_from_its_transcripts(self, gtf_file):
        lines = [ln for ln in (_GTF + _TX3).splitlines(keepends=True) if "\tgene\t" not in ln]
        text = "".join(lines).replace(
            'transcript_id "tx1";\n', 'transcript_id "tx1"; gene_name "G1"; gene_type "lncRNA";\n', 1,
        )
        g = parse_gtf(gtf_file(text))["genes"].loc["gene1"]
        assert (g["chrom"], g["start"], g["end"], g["strand"]) == ("chr1", 50, 900, "+")
        assert (g["name"], g["biotype"]) == ("G1", "lncRNA")

    def test_gene_is_widened_to_span_its_transcripts(self, gtf_file):
        g = parse_gtf(gtf_file(_GTF + _TX3))["genes"].loc["gene1"]
        assert (g["start"], g["end"]) == (50, 900)

    def test_gene_record_is_never_narrowed(self, gtf_file):
        genes = parse_gtf(gtf_file(
            _GTF.replace("gene\t100\t800", "gene\t20\t1000")
            + 'chr2\ttest\tgene\t5\t9\t.\t-\t.\tgene_id "no_transcripts";\n'
        ))["genes"]
        assert genes.loc["gene1", ["start", "end"]].tolist() == [20, 1000]
        assert genes.loc["no_transcripts", ["start", "end"]].tolist() == [5, 9]
        assert genes["start"].dtype == genes["end"].dtype == np.int64

    @pytest.mark.parametrize(
        "gene_line", ["chr1\ttest\tgene\t100\t800\t.\t-", "chr2\ttest\tgene\t100\t800\t.\t+"],
        ids=["strand", "chromosome"],
    )
    def test_transcript_off_its_gene_locus_raises(self, gtf_file, gene_line):
        path = gtf_file(_GTF.replace("chr1\ttest\tgene\t100\t800\t.\t+", gene_line))
        with pytest.raises(ValueError, match=r"2 transcript\(s\) lie on another chromosome or strand"):
            parse_gtf(path)

    def test_gene_id_shared_by_two_loci_raises(self, gtf_file):
        # Symbol-keyed annotations reuse a gene_id across loci (PAR, alt contigs) and carry no gene line.
        path = gtf_file("".join(
            ln.replace("chr1", "chrY") if '"tx2"' in ln else ln
            for ln in _GTF.splitlines(keepends=True) if "\tgene\t" not in ln
        ))
        with pytest.raises(ValueError, match=r"1 transcript\(s\) .* e\.g\. \['tx2'\]"):
            parse_gtf(path)


class TestJunctions:
    @pytest.mark.parametrize("strand, donor, acceptor", [("+", 201, 399), ("-", 399, 201)])
    def test_donor_and_acceptor_follow_the_strand(self, gtf_file, strand, donor, acceptor):
        j = parse_gtf(gtf_file(_GTF.replace("\t+\t", f"\t{strand}\t")))["junctions"]
        assert j.loc[f"chr1:201-399:{strand}", ["donor_site", "acceptor_site"]].tolist() == [donor, acceptor]

    def test_junction_shared_by_two_genes_lists_both(self, gtf_file):
        # gB reads through gA: both splice chr1:201-399.
        j = parse_gtf(gtf_file(
            """\
            chr1	t	transcript	100	500	.	+	.	gene_id "gA"; transcript_id "tA";
            chr1	t	exon	100	200	.	+	.	gene_id "gA"; transcript_id "tA";
            chr1	t	exon	400	500	.	+	.	gene_id "gA"; transcript_id "tA";
            chr1	t	transcript	100	900	.	+	.	gene_id "gB"; transcript_id "tB";
            chr1	t	exon	100	200	.	+	.	gene_id "gB"; transcript_id "tB";
            chr1	t	exon	400	500	.	+	.	gene_id "gB"; transcript_id "tB";
            chr1	t	exon	800	900	.	+	.	gene_id "gB"; transcript_id "tB";
            """
        ))["junctions"]
        assert j.loc["chr1:201-399:+", ["gene_id", "gene_ids_all"]].tolist() == ["gA", ["gA", "gB"]]
        assert j.loc["chr1:501-799:+", ["gene_id", "gene_ids_all"]].tolist() == ["gB", ["gB"]]

    def test_single_exon_transcripts_keep_the_junction_schema(self, gtf_file):
        path = gtf_file(
            """\
            chrM	t	exon	100	800	.	+	.	gene_id "G"; transcript_id "t1";
            chrM	t	exon	900	950	.	+	.	gene_id "G"; transcript_id "t2";
            chrM	t	transcript	100	800	.	+	.	gene_id "G"; transcript_id "t1";
            chrM	t	transcript	900	950	.	+	.	gene_id "G"; transcript_id "t2";
            """
        )
        cat = TranscriptCatalog.from_gtf(path)
        assert cat.junctions.empty
        assert cat.junctions.index.name == "junction_id"
        assert list(cat.junctions.columns) == [
            "chrom", "start", "end", "strand", "motif", "canonical", "novel",
            "gene_id", "gene_ids_all", "donor_site", "acceptor_site",
        ]
        assert cat.tx2junctions.shape == (2, 0)
        assert cat.detect_events().empty

    def test_overlapping_exons_raise(self, gtf_file):
        path = gtf_file(
            'chr1\ttest\ttranscript\t100\t500\t.\t+\t.\tgene_id "gene1"; transcript_id "tx1";\n'
            'chr1\ttest\texon\t100\t300\t.\t+\t.\tgene_id "gene1"; transcript_id "tx1";\n'
            'chr1\ttest\texon\t200\t500\t.\t+\t.\tgene_id "gene1"; transcript_id "tx1";\n'
        )
        with pytest.raises(ValueError, match="overlapping"):
            parse_gtf(path)


_ROW = "chr1\ttest\t{}\t100\t200\t.\t+\t.\t{}\n"


class TestMalformed:
    def test_missing_file(self, tmp_path):
        with pytest.raises(FileNotFoundError):
            parse_gtf(tmp_path / "nope.gtf")

    @pytest.mark.parametrize(
        "text, match",
        [
            ("chr1\ttest\tgene\t100\n", "expected 9 tab-separated fields, got 4"),
            ('chr1\ttest\texon\tx\t200\t.\t+\t.\ttranscript_id "t";\n', "non-integer coordinate"),
            (_ROW.format("gene", 'gene_name "A";'), "gene feature missing"),
            (_ROW.format("transcript", 'gene_id "g";'), "transcript feature missing"),
            *[
                (_ROW.format(feature, 'gene_id "g";'), f"{label} feature missing")
                for feature, label in [
                    ("exon", "exon"), ("CDS", "CDS"),
                    ("five_prime_utr", "5'UTR"), ("three_prime_utr", "3'UTR"),
                ]
            ],
            (_ROW.format("gene", 'gene_id "g";'), "no transcript rows"),
            (_ROW.format("gene", 'gene_id "g";') + _ROW.format("transcript", 'gene_id "g"; transcript_id "t";'),
             "no exon rows"),
        ],
        ids=["field-count", "coordinate", "gene-id", "transcript-id", "exon-parent", "cds-parent",
             "5utr-parent", "3utr-parent", "no-transcripts", "no-exons"],
    )
    def test_malformed_input_raises(self, gtf_file, text, match):
        with pytest.raises(ValueError, match=match):
            parse_gtf(gtf_file(text))
