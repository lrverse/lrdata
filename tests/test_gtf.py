"""Tests for ``lrdata._core.gtf``: GTF / GFF3 parsing into the catalog tables."""

from __future__ import annotations

import gzip
import textwrap

import numpy as np
import pandas as pd
import pytest

from lrdata import TranscriptCatalog
from lrdata._core.gtf import parse_gtf

# gene1: tx1 = three exons (101+101+101=303 nt), tx2 skips the middle one (101+101=202 nt).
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

# "The Canonical Gene" of the GFF3 specification (The-Sequence-Ontology/Specifications, gff3.md)
_EDEN = "\n".join("\t".join(line.split()) for line in """\
##gff-version 3.1.26
##sequence-region ctg123 1 1497228
ctg123 . gene            1000  9000  .  +  .  ID=gene00001;Name=EDEN
ctg123 . TF_binding_site 1000  1012  .  +  .  ID=tfbs00001;Parent=gene00001
ctg123 . mRNA            1050  9000  .  +  .  ID=mRNA00001;Parent=gene00001;Name=EDEN.1
ctg123 . mRNA            1050  9000  .  +  .  ID=mRNA00002;Parent=gene00001;Name=EDEN.2
ctg123 . mRNA            1300  9000  .  +  .  ID=mRNA00003;Parent=gene00001;Name=EDEN.3
ctg123 . exon            1300  1500  .  +  .  ID=exon00001;Parent=mRNA00003
ctg123 . exon            1050  1500  .  +  .  ID=exon00002;Parent=mRNA00001,mRNA00002
ctg123 . exon            3000  3902  .  +  .  ID=exon00003;Parent=mRNA00001,mRNA00003
ctg123 . exon            5000  5500  .  +  .  ID=exon00004;Parent=mRNA00001,mRNA00002,mRNA00003
ctg123 . exon            7000  9000  .  +  .  ID=exon00005;Parent=mRNA00001,mRNA00002,mRNA00003
ctg123 . CDS             1201  1500  .  +  0  ID=cds00001;Parent=mRNA00001;Name=edenprotein.1
ctg123 . CDS             3000  3902  .  +  0  ID=cds00001;Parent=mRNA00001;Name=edenprotein.1
ctg123 . CDS             5000  5500  .  +  0  ID=cds00001;Parent=mRNA00001;Name=edenprotein.1
ctg123 . CDS             7000  7600  .  +  0  ID=cds00001;Parent=mRNA00001;Name=edenprotein.1
ctg123 . CDS             1201  1500  .  +  0  ID=cds00002;Parent=mRNA00002;Name=edenprotein.2
ctg123 . CDS             5000  5500  .  +  0  ID=cds00002;Parent=mRNA00002;Name=edenprotein.2
ctg123 . CDS             7000  7600  .  +  0  ID=cds00002;Parent=mRNA00002;Name=edenprotein.2
ctg123 . CDS             3301  3902  .  +  0  ID=cds00003;Parent=mRNA00003;Name=edenprotein.3
ctg123 . CDS             5000  5500  .  +  1  ID=cds00003;Parent=mRNA00003;Name=edenprotein.3
ctg123 . CDS             7000  7600  .  +  1  ID=cds00003;Parent=mRNA00003;Name=edenprotein.3
ctg123 . CDS             3391  3902  .  +  0  ID=cds00004;Parent=mRNA00003;Name=edenprotein.4
ctg123 . CDS             5000  5500  .  +  1  ID=cds00004;Parent=mRNA00003;Name=edenprotein.4
ctg123 . CDS             7000  7600  .  +  1  ID=cds00004;Parent=mRNA00003;Name=edenprotein.4
""".splitlines()) + "\n"

# FlyBase r5.23 gene FBgn0031208
_FLYBASE = "\n".join("\t".join(line.split()) for line in """\
chr2L FlyBase gene 7529 9484 . + . ID=FBgn0031208;Name=CG11023
chr2L FlyBase mRNA 7529 9484 . + . ID=FBtr0300689;Name=CG11023-RB;Parent=FBgn0031208
chr2L FlyBase mRNA 7529 9484 . + . ID=FBtr0300690;Name=CG11023-RC;Parent=FBgn0031208
chr2L FlyBase five_prime_UTR 7529 7679 . + . ID=five_prime_UTR_FBgn0031208:1_737;Parent=FBtr0300689,FBtr0300690
chr2L FlyBase exon 7529 8116 . + . ID=FBgn0031208:1;Parent=FBtr0300689,FBtr0300690
chr2L FlyBase CDS 7680 8116 . + 0 ID=CDS_FBgn0031208:1_737;Parent=FBtr0300689,FBtr0300690
chr2L FlyBase intron 8117 8192 . + . ID=intron_FBgn0031208:1_FBgn0031208:2;Parent=FBtr0300690
chr2L FlyBase intron 8117 8192 . + . ID=intron_FBgn0031208:1_FBgn0031208:3;Parent=FBtr0300689
chr2L FlyBase exon 8193 8589 . + . ID=FBgn0031208:2;Parent=FBtr0300690
chr2L FlyBase exon 8193 9484 . + . ID=FBgn0031208:3;Parent=FBtr0300689
chr2L FlyBase CDS 8193 8610 . + 2 ID=CDS_FBgn0031208:3_737;Parent=FBtr0300689
chr2L FlyBase CDS 8193 8589 . + 2 ID=CDS_FBgn0031208:2_737;Parent=FBtr0300690
chr2L FlyBase exon 8668 9484 . + . ID=FBgn0031208:4;Parent=FBtr0300690
chr2L FlyBase CDS 8668 9276 . + 0 ID=CDS_FBgn0031208:4_737;Parent=FBtr0300690
chr2L FlyBase intron 8590 8667 . + . ID=intron_FBgn0031208:2_FBgn0031208:4;Parent=FBtr0300690
chr2L FlyBase three_prime_UTR 8611 9484 . + . ID=three_prime_UTR_FBgn0031208:3_737;Parent=FBtr0300689
chr2L FlyBase three_prime_UTR 9277 9484 . + . ID=three_prime_UTR_FBgn0031208:4_737;Parent=FBtr0300690
chr2L FlyBase protein 7680 9273 . + . ID=FBpp0289914;Derives_from=FBtr0300690
chr2L DGRC_1 pcr_product 8272 8589 . + . ID=INC121G01_pcr_product
>chr2L
CGACAATGCACGACAGAGGAAGCAGAACAGATATTTAGATTGCCTCTCATTTTCTCTCCCATATTATAGGGAGAAATATG
""".splitlines()) + "\n"


def _exons(tables):
    """``{tx_id: [(start, end), ...]}`` in ``exon_number`` order."""
    ordered = tables["exons"].sort_values(["tx_id", "exon_number"])
    return {tx: list(zip(g["start"], g["end"])) for tx, g in ordered.groupby("tx_id", observed=True)}


def _incidence(tables):
    """``{tx_id: {junction_id, ...}}`` read off ``tx2junctions``."""
    m, jids = tables["tx2junctions"].tocsr(), tables["junctions"].index
    return {tx: set(jids[m[i].nonzero()[1]]) for i, tx in enumerate(tables["transcripts"].index)}


class TestGTF:
    def test_tables_and_spliced_length(self, gtf_file):
        t = parse_gtf(gtf_file(_GTF))
        assert list(t["genes"].index) == ["gene1"]
        assert t["genes"].loc["gene1", "name"] == "G1"
        tx = t["transcripts"]
        assert list(tx.index) == ["tx1", "tx2"]
        assert tx.loc["tx1", ["gene_id", "start", "end", "length"]].tolist() == ["gene1", 100, 800, 303]
        assert tx.loc["tx2", "length"] == 202
        assert "novel" not in tx.columns and "id_base" not in tx.columns
        assert not ({"motif", "canonical", "novel"} & set(t["junctions"].columns))
        exon_numbers = t["exons"].groupby("tx_id", observed=True)["exon_number"].apply(list).to_dict()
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

    def test_unquoted_first_gtf_attribute(self, gtf_file):
        text = (
            'chr1\tt\ttranscript\t100\t200\t.\t+\t.\tlevel 1; gene_id "g1"; transcript_id "t1";\n'
            'chr1\tt\texon\t100\t200\t.\t+\t.\tlevel 1; gene_id "g1"; transcript_id "t1";\n'
        )
        t = parse_gtf(gtf_file(text))
        assert list(t["transcripts"].index) == ["t1"]
        assert t["transcripts"].loc["t1", "gene_id"] == "g1"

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

    def test_transcripts_are_built_from_exons_when_the_file_has_no_transcript_rows(self, gtf_file):
        # GTF 2.2 defines no ``transcript`` (or ``gene``) feature.
        exon_rows = "".join(line for line in _GTF.splitlines(keepends=True) if "\texon\t" in line)
        full, bare = parse_gtf(gtf_file(_GTF)), parse_gtf(gtf_file(exon_rows, "gtf22.gtf"))
        pd.testing.assert_frame_equal(bare["transcripts"], full["transcripts"])
        pd.testing.assert_frame_equal(bare["exons"], full["exons"])
        assert _incidence(bare) == _incidence(full)
        assert bare["genes"].loc["gene1", ["start", "end", "strand"]].tolist() == [100, 800, "+"]

    def test_transcript_row_without_exons_is_no_transcript(self, gtf_file):
        path = gtf_file(_GTF + 'chr1\ttest\ttranscript\t100\t800\t.\t+\t.\tgene_id "gene1"; transcript_id "tx9";\n')
        with pytest.warns(UserWarning, match=r"1 record\(s\) .* are not transcripts: \{'transcript': 1\}"):
            t = parse_gtf(path)
        assert list(t["transcripts"].index) == ["tx1", "tx2"]

    @pytest.mark.parametrize("strand, numbers", [("+", [1, 2, 3]), ("-", [3, 2, 1])])
    def test_exon_number_is_the_rank_along_transcription(self, gtf_file, strand, numbers):
        rows = "".join(
            f'chr1\tt\texon\t{s}\t{s + 50}\t.\t{strand}\t.\tgene_id "g"; transcript_id "t"; exon_number "{n}";\n'
            for s, n in [(100, 7), (300, 8), (500, 9)]
        )
        assert parse_gtf(gtf_file(rows))["exons"]["exon_number"].tolist() == numbers


class TestGFF3:
    def test_levels_are_recognised_structurally(self, gtf_file):
        t = parse_gtf(gtf_file(_GFF3, "ens.gff3"))
        assert list(t["genes"].index) == ["EG1", "EG2", "EG3"]
        assert list(t["transcripts"].index) == ["ET1", "ET2", "ET3"]
        assert t["transcripts"].loc["ET2", ["gene_id", "biotype"]].tolist() == ["EG2", "lncRNA"]
        assert t["genes"].loc["EG2", "name"] == "Mhrt"
        assert t["exons"].groupby("tx_id", observed=True).size().to_dict() == {"ET1": 2, "ET2": 2, "ET3": 1}
        assert "chr1:2101-2699:-" in t["junctions"].index

    def test_namespace_prefix_curation_url_unescaping_and_gene_tx_same_id(self, gtf_file):
        text = textwrap.dedent(
            """\
            ##gff-version 3
            chr1\te\tgene\t100\t500\t.\t+\t.\tID=gene:X;Name=Gene%20One%3B%20A;biotype=protein_coding
            chr1\te\tmRNA\t100\t500\t.\t+\t.\tID=transcript:X;Parent=gene:X;Name=Tx%2C1
            chr1\te\texon\t100\t200\t.\t+\t.\tParent=transcript:X
            chr1\te\texon\t400\t500\t.\t+\t.\tParent=transcript:X
            chr1\te\tgene\t1000\t1200\t.\t+\t.\tID=chr1:1000-1200:+;Name=LocusID
            chr1\te\texon\t1000\t1200\t.\t+\t.\tParent=chr1:1000-1200:+
            """
        )
        t = parse_gtf(gtf_file(text, "ns.gff3"))
        assert list(t["genes"].index) == ["X", "chr1:1000-1200:+"]
        assert list(t["transcripts"].index) == ["X", "chr1:1000-1200:+"]
        assert t["genes"].loc["X", "name"] == "Gene One; A"
        assert t["transcripts"].loc["X", "name"] == "Tx,1"
        assert t["transcripts"].loc["chr1:1000-1200:+", "name"] == "LocusID"

    def test_child_features(self, gtf_file):
        t = parse_gtf(gtf_file(_GFF3, "ens.gff3"))
        assert t["cds"][["tx_id", "start", "end"]].values.tolist() == [["ET1", 150, 200], ["ET1", 700, 750]]
        assert t["utr"][["tx_id", "side"]].values.tolist() == [["ET1", "5p"], ["ET1", "3p"]]

    def test_unresolvable_children_warn_and_drop(self, gtf_file):
        path = gtf_file(_GFF3 + "chr1\te\texon\t9000\t9100\t.\t+\t.\tParent=transcript:GHOST\n", "ghost.gff3")
        with pytest.warns(UserWarning, match="dropped 1"):
            t = parse_gtf(path)
        assert "GHOST" not in set(t["exons"]["tx_id"])

    def test_parentless_child_rows_warn_and_drop(self, gtf_file):
        path = gtf_file(_GFF3 + "chr1\thistory\tCDS\t9000\t9100\t.\t+\t0\tID=CDS:old\n", "history.gff3")
        with pytest.warns(UserWarning, match="dropped 1"):
            t = parse_gtf(path)
        assert set(t["cds"]["tx_id"]) == {"ET1"}

    def test_canonical_gene_of_the_specification(self, gtf_file):
        with pytest.warns(UserWarning) as caught:
            t = parse_gtf(gtf_file(_EDEN, "eden.gff3"))
        messages = sorted(str(w.message).split(" (")[0] for w in caught)
        assert messages == [
            "parse_gtf: 1 record(s) under a gene have no exon rows and are not transcripts: {'TF_binding_site': 1}",
            "parse_gtf: 1 transcript(s) have overlapping CDS rows, e.g. ['mRNA00003'] — several CDSs of one "
            "transcript, or a ribosomal frameshift; the rows are kept as given",
        ]
        assert _exons(t) == {
            "mRNA00001": [(1050, 1500), (3000, 3902), (5000, 5500), (7000, 9000)],
            "mRNA00002": [(1050, 1500), (5000, 5500), (7000, 9000)],
            "mRNA00003": [(1300, 1500), (3000, 3902), (5000, 5500), (7000, 9000)],
        }
        assert t["transcripts"]["gene_id"].unique().tolist() == ["gene00001"]
        assert t["transcripts"].loc["mRNA00002", ["start", "end", "name"]].tolist() == [1050, 9000, "EDEN.2"]
        assert t["cds"].groupby("tx_id", observed=True).size().to_dict() == {"mRNA00001": 4, "mRNA00002": 3, "mRNA00003": 6}
        assert _incidence(t)["mRNA00002"] == {"ctg123:1501-4999:+", "ctg123:5501-6999:+"}

    def test_flybase_gene_with_shared_rows_and_trailing_sequence(self, gtf_file, recwarn):
        t = parse_gtf(gtf_file(_FLYBASE, "FBgn0031208.gff"))
        assert not recwarn.list
        assert _exons(t) == {
            "FBtr0300689": [(7529, 8116), (8193, 9484)],
            "FBtr0300690": [(7529, 8116), (8193, 8589), (8668, 9484)],
        }
        cds = t["cds"].groupby("tx_id", observed=True)[["start", "end"]].apply(lambda g: g.values.tolist()).to_dict()
        assert cds == {
            "FBtr0300689": [[7680, 8116], [8193, 8610]],
            "FBtr0300690": [[7680, 8116], [8193, 8589], [8668, 9276]],
        }
        assert sorted(t["utr"][["tx_id", "side", "start", "end"]].values.tolist()) == [
            ["FBtr0300689", "3p", 8611, 9484], ["FBtr0300689", "5p", 7529, 7679],
            ["FBtr0300690", "3p", 9277, 9484], ["FBtr0300690", "5p", 7529, 7679],
        ]
        assert t["genes"].loc["FBgn0031208", "name"] == "CG11023"

    def test_transcript_belongs_to_the_gene_its_parent_chain_reaches(self, gtf_file):
        t = parse_gtf(gtf_file(
            """\
            chr1	r	gene	100	200	.	-	.	ID=gene-Mir1;Name=Mir1
            chr1	r	primary_transcript	100	200	.	-	.	ID=rna-NR_1;Parent=gene-Mir1
            chr1	r	exon	100	200	.	-	.	ID=exon-NR_1;Parent=rna-NR_1
            chr1	r	miRNA	120	141	.	-	.	ID=rna-Mir1;Parent=rna-NR_1
            chr1	r	exon	120	141	.	-	.	ID=exon-Mir1;Parent=rna-Mir1
            """, "mir.gff3",
        ))
        assert t["transcripts"]["gene_id"].to_dict() == {"rna-NR_1": "gene-Mir1", "rna-Mir1": "gene-Mir1"}
        assert list(t["genes"].index) == ["gene-Mir1"]

    def test_gene_with_exons_of_its_own_is_its_transcript(self, gtf_file):
        t = parse_gtf(gtf_file(
            """\
            chr1	x	gene	100	500	.	-	.	ID=g1;Name=Solo;biotype=snRNA;Note=the "only" gene
            chr1	x	exon	100	200	.	-	.	Parent=g1
            chr1	x	exon	400	500	.	-	.	Parent=g1
            """, "solo.gff3",
        ))
        assert t["transcripts"].loc["g1", ["gene_id", "start", "end", "name", "biotype"]].tolist() == [
            "g1", 100, 500, "Solo", "snRNA",
        ]
        assert t["exons"][["start", "exon_number"]].values.tolist() == [[100, 2], [400, 1]]

    def test_top_level_record_with_exons_is_its_own_gene(self, gtf_file):
        t = parse_gtf(gtf_file(
            """\
            chr1	x	tRNA	100	172	.	+	.	ID=trna1;Name=tRNA-Ala
            chr1	x	exon	100	172	.	+	.	Parent=trna1
            """, "trna.gff3",
        ))
        assert t["transcripts"].loc["trna1", ["gene_id", "name"]].tolist() == ["trna1", "tRNA-Ala"]
        assert t["genes"].loc["trna1", ["start", "end"]].tolist() == [100, 172]

    def test_record_with_cds_but_no_exons_is_no_transcript(self, gtf_file):
        path = gtf_file(_GFF3 + (
            "chr1\te\tmRNA\t6000\t6400\t.\t+\t.\tID=transcript:ET4;Parent=gene:EG3\n"
            "chr1\te\tCDS\t6000\t6400\t.\t+\t0\tParent=transcript:ET4\n"
        ), "cds_only.gff3")
        with pytest.warns(UserWarning) as caught:
            t = parse_gtf(path)
        assert sorted(str(w.message).split(": ")[1].split(" (")[0] for w in caught) == [
            "1 record(s) under a gene have no exon rows and are not transcripts",
            "dropped 1 exon/CDS/UTR row(s) that belong to no transcript, i.e. to no id that exon rows name",
        ]
        assert "ET4" not in t["transcripts"].index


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

    def test_unstranded_junction_has_na_donor_acceptor(self, gtf_file):
        j = parse_gtf(gtf_file(_GTF.replace("\t+\t", "\t.\t")))["junctions"]
        assert j["donor_site"].dtype == pd.Int64Dtype()
        assert j["acceptor_site"].dtype == pd.Int64Dtype()
        assert j["donor_site"].isna().all()
        assert j["acceptor_site"].isna().all()

    def test_junction_shared_by_two_genes_lists_both(self, gtf_file):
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
        assert j.loc["chr1:201-399:+", ["gene_id", "gene_ids_all"]].tolist() == ["gA", ("gA", "gB")]
        assert j.loc["chr1:501-799:+", ["gene_id", "gene_ids_all"]].tolist() == ["gB", ("gB",)]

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
            "chrom", "start", "end", "strand",
            "gene_id", "gene_ids_all", "donor_site", "acceptor_site",
        ]
        assert cat.tx2junctions.shape == (2, 0)
        assert cat.detect_events().empty

    @pytest.mark.parametrize("e2_start", [200, 201], ids=["overlapping", "touching"])
    def test_overlapping_or_touching_exons_raise(self, gtf_file, e2_start):
        path = gtf_file(
            'chr1\ttest\ttranscript\t100\t500\t.\t+\t.\tgene_id "gene1"; transcript_id "tx1";\n'
            'chr1\ttest\texon\t100\t200\t.\t+\t.\tgene_id "gene1"; transcript_id "tx1";\n'
            f'chr1\ttest\texon\t{e2_start}\t500\t.\t+\t.\tgene_id "gene1"; transcript_id "tx1";\n'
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
            ('chr1\ttest\texon\t0\t200\t.\t+\t.\tgene_id "g"; transcript_id "t";\n', "invalid coordinate span"),
            ('chr1\ttest\texon\t300\t200\t.\t+\t.\tgene_id "g"; transcript_id "t";\n', "invalid coordinate span"),
            (_ROW.format("gene", 'gene_name "A";'), "gene row without a 'gene_id' or 'ID'"),
            (_ROW.format("transcript", 'gene_id "g";'), "transcript row without a 'transcript_id' or 'gene_id'"),
            *[
                (_ROW.format(feature, 'gene_id "g";'), f"{feature} row without a 'transcript_id'")
                for feature in ("exon", "CDS", "five_prime_utr", "three_prime_utr")
            ],
            (_ROW.format("exon", 'transcript_id "t";'), "transcript 't' has no 'gene_id'"),
            (_ROW.format("gene", 'gene_id "g";'), "no exon rows that belong to a transcript"),
            ("chr1\te\texon\t100\t200\t.\t+\t.\tParent=t1,t2,t1\n", "exon row names one parent twice"),
            (
                "chr1\te\tmRNA\t100\t200\t.\t+\t.\tID=t1;Parent=g1,g2\n"
                "chr1\te\texon\t100\t200\t.\t+\t.\tParent=t1\n",
                r"transcript 't1': record 't1' has parents \['g1', 'g2'\]",
            ),
            (
                "chr1\te\tmRNA\t100\t200\t.\t+\t.\tID=t1;Parent=t2\n"
                "chr1\te\tmRNA\t100\t200\t.\t+\t.\tID=t2;Parent=t1\n"
                "chr1\te\texon\t100\t200\t.\t+\t.\tParent=t1\n",
                r"transcript 't1': record 't2' has parents \['t1'\]",
            ),
            (
                'chr1\tt\tgene\t100\t500\t.\t+\t.\tgene_id "g1";\n'
                'chr2\tt\tgene\t100\t500\t.\t+\t.\tgene_id "g1";\n'
                'chr1\tt\texon\t100\t200\t.\t+\t.\tgene_id "g1"; transcript_id "t1";\n',
                "gene 'g1' appears on conflicting loci",
            ),
            (
                'chr1\tt\ttranscript\t100\t500\t.\t+\t.\tgene_id "g1"; transcript_id "t1";\n'
                'chr1\tt\ttranscript\t100\t600\t.\t+\t.\tgene_id "g1"; transcript_id "t1";\n'
                'chr1\tt\texon\t100\t200\t.\t+\t.\tgene_id "g1"; transcript_id "t1";\n',
                "transcript 't1' appears on conflicting loci",
            ),
            (
                'chr1\tt\ttranscript\t100\t500\t.\t+\t.\tgene_id "g1"; transcript_id "t1";\n'
                'chr1\tt\texon\t100\t200\t.\t+\t.\tgene_id "g1"; transcript_id "t1";\n'
                'chr2\tt\texon\t300\t400\t.\t+\t.\tgene_id "g1"; transcript_id "t1";\n',
                r"exon\(s\) of transcript 't1' lie on another chromosome or strand",
            ),
            (
                'chr1\tt\ttranscript\t100\t500\t.\t+\t.\tgene_id "g1"; transcript_id "t1";\n'
                'chr1\tt\texon\t100\t200\t.\t+\t.\tgene_id "g1"; transcript_id "t1";\n'
                'chr1\tt\tCDS\t120\t180\t.\t-\t0\tgene_id "g1"; transcript_id "t1";\n',
                "CDS row",
            ),
        ],
        ids=[
            "field-count", "coordinate", "start-lt-1", "start-gt-end",
            "gene-id", "transcript-id", "exon-parent", "cds-parent",
            "5utr-parent", "3utr-parent", "exon-gene-id", "no-exons",
            "parent-twice", "two-genes", "parent-cycle",
            "dup-gene-conflict", "dup-tx-conflict", "exon-off-chrom", "cds-off-strand",
        ],
    )
    def test_malformed_input_raises(self, gtf_file, text, match):
        with pytest.raises(ValueError, match=match):
            parse_gtf(gtf_file(text))
