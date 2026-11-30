"""Tests for the structural modules: gtf, events, and splice_graph."""

from __future__ import annotations

import gzip
import textwrap

import numpy as np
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

# A third isoform of gene1 reaching beyond its gene line on both sides.
_TX3 = (
    'chr1\ttest\ttranscript\t50\t900\t.\t+\t.\tgene_id "gene1"; transcript_id "tx3";\n'
    'chr1\ttest\texon\t50\t200\t.\t+\t.\tgene_id "gene1"; transcript_id "tx3";\n'
    'chr1\ttest\texon\t700\t900\t.\t+\t.\tgene_id "gene1"; transcript_id "tx3";\n'
)

# Ensembl-style GFF3: namespaced ids, SO gene/transcript types beyond the
# coding pair (ncRNA_gene / lnc_RNA, pseudogene / pseudogenic_transcript).
_ENSEMBL_GFF3 = textwrap.dedent(
    """\
    ##gff-version 3
    chr1	e	gene	100	800	.	+	.	ID=gene:EG1;Name=Alpha;biotype=protein_coding
    chr1	e	mRNA	100	800	.	+	.	ID=transcript:ET1;Parent=gene:EG1;biotype=protein_coding
    chr1	e	exon	100	200	.	+	.	Parent=transcript:ET1
    chr1	e	exon	700	800	.	+	.	Parent=transcript:ET1
    chr1	e	ncRNA_gene	2000	2800	.	-	.	ID=gene:EG2;Name=Mhrt;biotype=lncRNA
    chr1	e	lnc_RNA	2000	2800	.	-	.	ID=transcript:ET2;Parent=gene:EG2;biotype=lncRNA
    chr1	e	exon	2000	2100	.	-	.	Parent=transcript:ET2
    chr1	e	exon	2700	2800	.	-	.	Parent=transcript:ET2
    chr1	e	pseudogene	5000	5400	.	+	.	ID=gene:EG3;Name=Ps1
    chr1	e	pseudogenic_transcript	5000	5400	.	+	.	ID=transcript:ET3;Parent=gene:EG3
    chr1	e	exon	5000	5400	.	+	.	Parent=transcript:ET3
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

    def test_gff3_structural_transcripts_and_prefix_stripping(self, tmp_path):
        gff = tmp_path / "ens.gff3"
        gff.write_text(_ENSEMBL_GFF3)
        t = parse_gtf(gff)
        assert set(t["genes"].index) == {"EG1", "EG2", "EG3"}
        assert set(t["transcripts"].index) == {"ET1", "ET2", "ET3"}
        assert t["transcripts"].loc["ET2", "gene_id"] == "EG2"
        assert t["transcripts"].loc["ET2", "biotype"] == "lncRNA"
        assert t["genes"].loc["EG2", "name"] == "Mhrt"
        assert len(t["exons"]) == 5
        # the lncRNA's junction is derived and keyed intronic-inclusive
        assert "chr1:2101-2699:-" in t["junctions"].index

    def test_gff3_unresolvable_children_warn_and_drop(self, tmp_path):
        gff = tmp_path / "ghost.gff3"
        gff.write_text(
            _ENSEMBL_GFF3
            + "chr1\te\texon\t9000\t9100\t.\t+\t.\tParent=transcript:GHOST\n"
        )
        with pytest.warns(UserWarning, match="dropped 1"):
            t = parse_gtf(gff)
        assert "GHOST" not in set(t["exons"]["tx_id"])

    def test_gzipped_input(self, tmp_path):
        gtf = tmp_path / "small.gtf.gz"
        with gzip.open(gtf, "wt") as fh:
            fh.write(_HAPPY_GTF)
        assert set(parse_gtf(gtf)["transcripts"].index) == {"tx1", "tx2"}

    def test_id_base_strips_version(self, tmp_path):
        gtf = tmp_path / "versioned.gtf"
        gtf.write_text(_HAPPY_GTF.replace('"tx1"', '"tx1.3"'))
        tx = parse_gtf(gtf)["transcripts"]
        assert tx.loc["tx1.3", "id_base"] == "tx1"
        assert tx.loc["tx2", "id_base"] == "tx2"

    def test_gene_without_record_is_built_from_its_transcripts(self, tmp_path):
        gtf = tmp_path / "no_gene_line.gtf"
        lines = [ln for ln in (_HAPPY_GTF + _TX3).splitlines(keepends=True) if "\tgene\t" not in ln]
        gtf.write_text("".join(lines).replace(
            'transcript_id "tx1";\n', 'transcript_id "tx1"; gene_name "G1"; gene_type "lncRNA";\n', 1,
        ))
        g = parse_gtf(gtf)["genes"].loc["gene1"]
        assert (g["chrom"], g["start"], g["end"], g["strand"]) == ("chr1", 50, 900, "+")
        assert (g["name"], g["biotype"]) == ("G1", "lncRNA")

    def test_gene_is_widened_to_span_its_transcripts(self, tmp_path):
        gtf = tmp_path / "extended.gtf"
        gtf.write_text(_HAPPY_GTF + _TX3)
        g = parse_gtf(gtf)["genes"].loc["gene1"]
        assert (g["start"], g["end"]) == (50, 900)

    def test_gene_record_is_never_narrowed(self, tmp_path):
        gtf = tmp_path / "wide_gene.gtf"
        gtf.write_text(
            _HAPPY_GTF.replace("gene\t100\t800", "gene\t20\t1000")
            + 'chr2\ttest\tgene\t5\t9\t.\t-\t.\tgene_id "no_transcripts";\n'
        )
        genes = parse_gtf(gtf)["genes"]
        assert genes.loc["gene1", ["start", "end"]].tolist() == [20, 1000]
        assert genes.loc["no_transcripts", ["start", "end"]].tolist() == [5, 9]
        assert genes["start"].dtype == genes["end"].dtype == np.int64

    @pytest.mark.parametrize(
        "gene_line", ["chr1\ttest\tgene\t100\t800\t.\t-", "chr2\ttest\tgene\t100\t800\t.\t+"],
        ids=["strand", "chromosome"],
    )
    def test_transcript_off_its_gene_locus_raises(self, tmp_path, gene_line):
        gtf = tmp_path / "off_locus.gtf"
        gtf.write_text(_HAPPY_GTF.replace("chr1\ttest\tgene\t100\t800\t.\t+", gene_line))
        with pytest.raises(ValueError, match=r"2 transcript\(s\) lie on another chromosome or strand"):
            parse_gtf(gtf)

    def test_gene_id_shared_by_two_loci_raises(self, tmp_path):
        # Symbol-keyed annotations reuse a gene_id across loci (PAR, alt contigs) and carry no gene line.
        gtf = tmp_path / "two_loci.gtf"
        gtf.write_text("".join(
            ln.replace("chr1", "chrY") if '"tx2"' in ln else ln
            for ln in _HAPPY_GTF.splitlines(keepends=True) if "\tgene\t" not in ln
        ))
        with pytest.raises(ValueError, match=r"1 transcript\(s\) .* e\.g\. \['tx2'\]"):
            parse_gtf(gtf)

    def test_overlapping_exons_raise(self, tmp_path):
        gtf = tmp_path / "overlap.gtf"
        gtf.write_text(
            'chr1\ttest\ttranscript\t100\t500\t.\t+\t.\tgene_id "gene1"; transcript_id "tx1";\n'
            'chr1\ttest\texon\t100\t300\t.\t+\t.\tgene_id "gene1"; transcript_id "tx1";\n'
            'chr1\ttest\texon\t200\t500\t.\t+\t.\tgene_id "gene1"; transcript_id "tx1";\n'
        )
        with pytest.raises(ValueError, match="overlapping"):
            parse_gtf(gtf)

    @pytest.mark.parametrize(
        "strand, donor, acceptor", [("+", 201, 399), ("-", 399, 201)],
    )
    def test_donor_acceptor_follow_strand(self, tmp_path, strand, donor, acceptor):
        gtf = tmp_path / "strand.gtf"
        gtf.write_text(_HAPPY_GTF.replace("\t+\t", f"\t{strand}\t"))
        j = parse_gtf(gtf)["junctions"].loc[f"chr1:201-399:{strand}"]
        assert (j["donor_site"], j["acceptor_site"]) == (donor, acceptor)


class TestCatalogValidation:
    def test_orphan_exon_tx_raises(self, minimal_catalog):
        import pandas as pd

        from lrdata import TranscriptCatalog

        exons = pd.concat(
            [
                minimal_catalog.exons,
                pd.DataFrame([{
                    "tx_id": "ghost", "exon_number": 1, "chrom": "chr1",
                    "start": 1, "end": 10, "strand": "+",
                }]),
            ],
            ignore_index=True,
        )
        with pytest.raises(ValueError, match="exons"):
            TranscriptCatalog(
                genes=minimal_catalog.genes,
                transcripts=minimal_catalog.transcripts,
                exons=exons,
                junctions=minimal_catalog.junctions,
                tx2junctions=minimal_catalog.tx2junctions,
            )


def test_event_types_is_public():
    from lrdata import EVENT_TYPES

    assert EVENT_TYPES == ("SE", "A5SS", "A3SS", "RI", "MX", "AF", "AL")


def _events_from_gtf(tmp_path, text, types):
    gtf = tmp_path / "events.gtf"
    gtf.write_text(textwrap.dedent(text))
    t = parse_gtf(gtf)
    return detect_events(
        t["transcripts"], t["exons"], t["junctions"], types=types,
    )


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
        ev = events.iloc[0]
        assert ev["event_type"] == "SE"
        assert (ev["alt_start"], ev["alt_end"]) == (400, 500)
        assert ev["inclusion_junctions"] == ["chr1:201-399:+", "chr1:501-699:+"]
        assert ev["exclusion_junctions"] == ["chr1:201-699:+"]

    def test_detects_a5ss(self, tmp_path):
        ev = _events_from_gtf(tmp_path, """\
            chr1	t	gene	100	500	.	+	.	gene_id "G";
            chr1	t	transcript	100	500	.	+	.	gene_id "G"; transcript_id "t1";
            chr1	t	exon	100	200	.	+	.	gene_id "G"; transcript_id "t1";
            chr1	t	exon	400	500	.	+	.	gene_id "G"; transcript_id "t1";
            chr1	t	transcript	100	500	.	+	.	gene_id "G"; transcript_id "t2";
            chr1	t	exon	100	300	.	+	.	gene_id "G"; transcript_id "t2";
            chr1	t	exon	400	500	.	+	.	gene_id "G"; transcript_id "t2";
            """, ["A5SS"])
        assert len(ev) == 1
        e = ev.iloc[0]
        assert ev.index[0] == "G;A5:chr1:300-400:200-400:+"
        assert (e["alt_start"], e["alt_end"]) == (201, 300)
        assert e["inclusion_junctions"] == ["chr1:301-399:+"]
        assert e["exclusion_junctions"] == ["chr1:201-399:+"]

    def test_cassette_exon_is_only_se(self, minimal_catalog):
        events = detect_events(
            minimal_catalog.transcripts,
            minimal_catalog.exons,
            minimal_catalog.junctions,
        )
        assert list(events["event_type"]) == ["SE"]

    def test_ri_needs_an_exon_spanning_both_exactly(self, tmp_path):
        ev = _events_from_gtf(tmp_path, """\
            chr1	t	gene	50	500	.	+	.	gene_id "G";
            chr1	t	transcript	100	500	.	+	.	gene_id "G"; transcript_id "sp";
            chr1	t	exon	100	200	.	+	.	gene_id "G"; transcript_id "sp";
            chr1	t	exon	400	500	.	+	.	gene_id "G"; transcript_id "sp";
            chr1	t	transcript	50	500	.	+	.	gene_id "G"; transcript_id "long";
            chr1	t	exon	50	500	.	+	.	gene_id "G"; transcript_id "long";
            """, ["RI"])
        assert ev.empty

    def test_overlapping_first_exons_are_not_af(self, tmp_path):
        ev = _events_from_gtf(tmp_path, """\
            chr1	t	gene	100	600	.	+	.	gene_id "G";
            chr1	t	transcript	100	600	.	+	.	gene_id "G"; transcript_id "t1";
            chr1	t	exon	100	300	.	+	.	gene_id "G"; transcript_id "t1";
            chr1	t	exon	500	600	.	+	.	gene_id "G"; transcript_id "t1";
            chr1	t	transcript	250	600	.	+	.	gene_id "G"; transcript_id "t2";
            chr1	t	exon	250	400	.	+	.	gene_id "G"; transcript_id "t2";
            chr1	t	exon	500	600	.	+	.	gene_id "G"; transcript_id "t2";
            """, ["AF"])
        assert ev.empty

    def test_detects_a3ss(self, tmp_path):
        ev = _events_from_gtf(tmp_path, """\
            chr1	t	gene	100	500	.	+	.	gene_id "G";
            chr1	t	transcript	100	500	.	+	.	gene_id "G"; transcript_id "t1";
            chr1	t	exon	100	200	.	+	.	gene_id "G"; transcript_id "t1";
            chr1	t	exon	400	500	.	+	.	gene_id "G"; transcript_id "t1";
            chr1	t	transcript	100	500	.	+	.	gene_id "G"; transcript_id "t2";
            chr1	t	exon	100	200	.	+	.	gene_id "G"; transcript_id "t2";
            chr1	t	exon	300	500	.	+	.	gene_id "G"; transcript_id "t2";
            """, ["A3SS"])
        assert len(ev) == 1
        e = ev.iloc[0]
        assert (e["alt_start"], e["alt_end"]) == (300, 399)
        assert e["inclusion_junctions"] == ["chr1:201-299:+"]
        assert e["exclusion_junctions"] == ["chr1:201-399:+"]

    def test_detects_ri(self, tmp_path):
        ev = _events_from_gtf(tmp_path, """\
            chr1	t	gene	100	500	.	+	.	gene_id "G";
            chr1	t	transcript	100	500	.	+	.	gene_id "G"; transcript_id "sp";
            chr1	t	exon	100	200	.	+	.	gene_id "G"; transcript_id "sp";
            chr1	t	exon	400	500	.	+	.	gene_id "G"; transcript_id "sp";
            chr1	t	transcript	100	500	.	+	.	gene_id "G"; transcript_id "ret";
            chr1	t	exon	100	500	.	+	.	gene_id "G"; transcript_id "ret";
            """, ["RI"])
        assert len(ev) == 1
        e = ev.iloc[0]
        assert (e["alt_start"], e["alt_end"]) == (201, 399)
        assert e["inclusion_junctions"] == []
        assert e["exclusion_junctions"] == ["chr1:201-399:+"]

    def test_order_does_not_depend_on_the_hash_seed(self, tmp_path):
        import os
        import subprocess
        import sys

        gtf = tmp_path / "order.gtf"
        exons = {
            "t1": [(100, 200), (400, 500), (700, 900), (1200, 1400), (1700, 2000)],
            "t2": [(100, 250), (380, 520), (650, 900), (1150, 1400), (1650, 2000)],
            "t3": [(100, 300), (350, 520), (680, 950), (1100, 1450), (1600, 2000)],
            "t4": [(100, 2000)],
            "t5": [(100, 200), (400, 900), (1200, 2000)],
        }
        rows = ['chr1\tt\tgene\t100\t2000\t.\t+\t.\tgene_id "G";']
        for tx, blocks in exons.items():
            rows.append(f'chr1\tt\ttranscript\t100\t2000\t.\t+\t.\tgene_id "G"; transcript_id "{tx}";')
            rows += [f'chr1\tt\texon\t{a}\t{b}\t.\t+\t.\tgene_id "G"; transcript_id "{tx}";' for a, b in blocks]
        gtf.write_text("\n".join(rows) + "\n")
        code = (
            "import sys; from lrdata._core.gtf import parse_gtf; "
            "from lrdata._core.events import detect_events; "
            "t = parse_gtf(sys.argv[1]); "
            "print('|'.join(detect_events(t['transcripts'], t['exons'], t['junctions']).index))"
        )
        orders = {
            subprocess.run(
                [sys.executable, "-c", code, str(gtf)], capture_output=True, text=True, check=True,
                env={**os.environ, "PYTHONHASHSEED": seed},
            ).stdout
            for seed in ("1", "2", "3", "4")
        }
        assert len(orders) == 1
        assert orders.pop().count("|") >= 4

    def test_detects_mx(self, tmp_path):
        ev = _events_from_gtf(tmp_path, """\
            chr1	t	gene	100	1000	.	+	.	gene_id "G";
            chr1	t	transcript	100	1000	.	+	.	gene_id "G"; transcript_id "t1";
            chr1	t	exon	100	200	.	+	.	gene_id "G"; transcript_id "t1";
            chr1	t	exon	300	400	.	+	.	gene_id "G"; transcript_id "t1";
            chr1	t	exon	900	1000	.	+	.	gene_id "G"; transcript_id "t1";
            chr1	t	transcript	100	1000	.	+	.	gene_id "G"; transcript_id "t2";
            chr1	t	exon	100	200	.	+	.	gene_id "G"; transcript_id "t2";
            chr1	t	exon	600	700	.	+	.	gene_id "G"; transcript_id "t2";
            chr1	t	exon	900	1000	.	+	.	gene_id "G"; transcript_id "t2";
            """, ["MX"])
        assert len(ev) == 1
        e = ev.iloc[0]
        assert (e["alt_start"], e["alt_end"]) == (300, 700)
        assert e["inclusion_junctions"] == ["chr1:201-299:+", "chr1:401-899:+"]
        assert e["exclusion_junctions"] == ["chr1:201-599:+", "chr1:701-899:+"]

    def test_detects_af(self, tmp_path):
        ev = _events_from_gtf(tmp_path, """\
            chr1	t	gene	100	600	.	+	.	gene_id "G";
            chr1	t	transcript	100	600	.	+	.	gene_id "G"; transcript_id "t1";
            chr1	t	exon	100	200	.	+	.	gene_id "G"; transcript_id "t1";
            chr1	t	exon	500	600	.	+	.	gene_id "G"; transcript_id "t1";
            chr1	t	transcript	300	600	.	+	.	gene_id "G"; transcript_id "t2";
            chr1	t	exon	300	400	.	+	.	gene_id "G"; transcript_id "t2";
            chr1	t	exon	500	600	.	+	.	gene_id "G"; transcript_id "t2";
            """, ["AF"])
        assert len(ev) == 1
        e = ev.iloc[0]
        assert (e["alt_start"], e["alt_end"]) == (100, 400)
        assert e["inclusion_junctions"] == ["chr1:201-499:+"]
        assert e["exclusion_junctions"] == ["chr1:401-499:+"]

    def test_detects_al(self, tmp_path):
        ev = _events_from_gtf(tmp_path, """\
            chr1	t	gene	100	900	.	+	.	gene_id "G";
            chr1	t	transcript	100	600	.	+	.	gene_id "G"; transcript_id "t1";
            chr1	t	exon	100	200	.	+	.	gene_id "G"; transcript_id "t1";
            chr1	t	exon	500	600	.	+	.	gene_id "G"; transcript_id "t1";
            chr1	t	transcript	100	900	.	+	.	gene_id "G"; transcript_id "t2";
            chr1	t	exon	100	200	.	+	.	gene_id "G"; transcript_id "t2";
            chr1	t	exon	800	900	.	+	.	gene_id "G"; transcript_id "t2";
            """, ["AL"])
        assert len(ev) == 1
        e = ev.iloc[0]
        assert (e["alt_start"], e["alt_end"]) == (500, 900)
        assert e["inclusion_junctions"] == ["chr1:201-499:+"]
        assert e["exclusion_junctions"] == ["chr1:201-799:+"]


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

    def test_skip_bubble_is_se_not_ri(self, minimal_catalog):
        # minimal_catalog is an exon skip: tx1 includes the middle exon, tx2
        # skips it. The bubble must classify as SE, not RI. Regression for the
        # _classify_bubble edge-kind fix (a skip and a retained intron are both
        # {0, 2} by inner-node count; only the straight edge's kind tells them
        # apart).
        sg = build_splice_graph(minimal_catalog, "gene1")
        assert [b.type for b in sg.bubbles] == ["SE"]

    def test_retained_intron_bubble_is_ri(self, tmp_path):
        from lrdata import TranscriptCatalog

        gtf = tmp_path / "ri.gtf"
        gtf.write_text(textwrap.dedent(
            """\
            chr2\tt\tgene\t100\t700\t.\t+\t.\tgene_id "G2";
            chr2\tt\ttranscript\t100\t700\t.\t+\t.\tgene_id "G2"; transcript_id "sp";
            chr2\tt\texon\t100\t150\t.\t+\t.\tgene_id "G2"; transcript_id "sp"; exon_number "1";
            chr2\tt\texon\t200\t300\t.\t+\t.\tgene_id "G2"; transcript_id "sp"; exon_number "2";
            chr2\tt\texon\t400\t500\t.\t+\t.\tgene_id "G2"; transcript_id "sp"; exon_number "3";
            chr2\tt\texon\t600\t700\t.\t+\t.\tgene_id "G2"; transcript_id "sp"; exon_number "4";
            chr2\tt\ttranscript\t100\t700\t.\t+\t.\tgene_id "G2"; transcript_id "ret";
            chr2\tt\texon\t100\t150\t.\t+\t.\tgene_id "G2"; transcript_id "ret"; exon_number "1";
            chr2\tt\texon\t200\t500\t.\t+\t.\tgene_id "G2"; transcript_id "ret"; exon_number "2";
            chr2\tt\texon\t600\t700\t.\t+\t.\tgene_id "G2"; transcript_id "ret"; exon_number "3";
            """
        ))
        cat = TranscriptCatalog.from_gtf(gtf)
        sg = build_splice_graph(cat, "G2")
        assert [b.type for b in sg.bubbles] == ["RI"]
