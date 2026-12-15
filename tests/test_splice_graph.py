"""Tests for ``lrdata._core.splice_graph``: per-gene splicing graphs and their bubbles."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from lrdata import TranscriptCatalog

DATA = Path(__file__).parent / "data"

# Exon layouts as read on the + strand; the − column is the same coordinates on the − strand.
LAYOUTS = {
    "cassette exon": (
        {"in": [(100, 200), (400, 500), (700, 800)], "out": [(100, 200), (700, 800)]},
        ["0,1-2^"], ["0,1-2^"],
    ),
    "alternative exon end": (
        {"a": [(50, 80), (100, 200), (700, 800)], "b": [(50, 80), (100, 250), (700, 800)]},
        ["1^,2^"], ["1-,2-"],
    ),
    "alternative exon start": (
        {"a": [(100, 200), (600, 800), (900, 950)], "b": [(100, 200), (700, 800), (900, 950)]},
        ["1-,2-"], ["1^,2^"],
    ),
    "retained intron of a two-exon gene": (
        {"spliced": [(100, 200), (400, 500)], "retained": [(100, 500)]},
        ["0,1^2-"], ["0,1^2-"],
    ),
    "shared TSS, first exon ends differ": (
        {"a": [(100, 200), (700, 800)], "b": [(100, 250), (700, 800)]},
        ["1^,2^"], ["1-,2-"],
    ),
    "alternative first exons": (
        {"a": [(100, 200), (700, 800), (900, 950)], "b": [(400, 500), (700, 800), (900, 950)]},
        ["1[2^,3[4^"], ["1-2],3-4]"],
    ),
    "alternative last exons": (
        {"a": [(50, 80), (100, 200), (400, 500)], "b": [(50, 80), (100, 200), (700, 800)]},
        ["1-2],3-4]"], ["1[2^,3[4^"],
    ),
    "mutually exclusive exons": (
        {"a": [(100, 200), (300, 400), (900, 1000)], "b": [(100, 200), (600, 700), (900, 1000)]},
        ["1-2^,3-4^"], ["1-2^,3-4^"],
    ),
    "one-base cassette exon": (
        {"in": [(100, 200), (400, 400), (700, 800)], "out": [(100, 200), (700, 800)]},
        ["0,1-2^"], ["0,1-2^"],
    ),
    "cassette exon whose start an alternative first exon also splices to": (
        {"in": [(100, 200), (400, 500), (700, 800)], "out": [(100, 200), (700, 800)],
         "alt": [(250, 300), (400, 500), (700, 800)]},
        ["0,1-2^", "1[2^,1[2^5-6^,3[4^5-6^", "1[2^,3[4^"],
        ["0,1-2^", "1-2],3-4]", "1-2^3-4],1-2^5-6],5-6]"],
    ),
    "two independent cassette exons": (
        {"both": [(100, 200), (300, 400), (500, 600), (700, 800)],
         "first": [(100, 200), (300, 400), (700, 800)],
         "second": [(100, 200), (500, 600), (700, 800)]},
        ["0,1-2^", "0,1-2^", "1-2^,1-2^3-4^,3-4^"], ["0,1-2^", "0,1-2^", "1-2^,1-2^3-4^,3-4^"],
    ),
    "alternative exon end plus an isoform skipping the exon": (
        {"a": [(100, 200), (300, 400), (700, 800)], "b": [(100, 200), (300, 450), (700, 800)],
         "skip": [(100, 200), (700, 800)]},
        ["0,1-2^,1-3^", "1^,2^"], ["0,1-3^,2-3^", "1-,2-"],
    ),
}
NAMES = {"0,1-2^": "SE", "1^,2^": "A5SS", "1-,2-": "A3SS", "0,1^2-": "RI", "1-2^,3-4^": "MX",
         "1[2^,3[4^": "AFE", "1-2],3-4]": "ALE"}


@pytest.mark.parametrize("strand", ["+", "-"])
@pytest.mark.parametrize("layout", LAYOUTS)
def test_layout_gives_its_as_codes(gene_catalog, layout, strand):
    txs, plus, minus = LAYOUTS[layout]
    bubbles = gene_catalog(txs, strand=strand).build_splice_graph("G").bubbles
    expected = plus if strand == "+" else minus
    assert sorted(bubbles["ascode"]) == expected
    assert sorted(bubbles["type"]) == sorted(NAMES.get(code, "COMPLEX") for code in expected)
    assert (bubbles["d"] == bubbles["ascode"].str.count(",") + 1).all()


def test_cassette_exon_tables(gene_catalog):
    sg = gene_catalog(LAYOUTS["cassette exon"][0], strand="-").build_splice_graph("G")
    assert repr(sg) == "<SpliceGraph gene='G' sites=8 edges=8 bubbles=1>"
    assert sg.sites["pos"].tolist() == [pd.NA, 800, 700, 500, 400, 200, 100, pd.NA]
    assert sg.sites["kind"].tolist() == ["R", *["exon_start", "exon_end"] * 3, "L"]
    assert sg.tx_paths.to_dict() == {"in": [0, 1, 2, 3, 4, 5, 6, 7], "out": [0, 1, 2, 5, 6, 7]}
    assert sg.edges.to_dict("records") == [
        {"source": 0, "target": 1, "kind": "terminal", "tx_ids": ["in", "out"]},
        {"source": 1, "target": 2, "kind": "exon", "tx_ids": ["in", "out"]},
        {"source": 2, "target": 3, "kind": "intron", "tx_ids": ["in"]},
        {"source": 2, "target": 5, "kind": "intron", "tx_ids": ["out"]},
        {"source": 3, "target": 4, "kind": "exon", "tx_ids": ["in"]},
        {"source": 4, "target": 5, "kind": "intron", "tx_ids": ["in"]},
        {"source": 5, "target": 6, "kind": "exon", "tx_ids": ["in", "out"]},
        {"source": 6, "target": 7, "kind": "terminal", "tx_ids": ["in", "out"]},
    ]
    assert sg.bubbles.to_dict("records") == [{
        "source": 2, "sink": 5, "d": 2, "ascode": "0,1-2^", "type": "SE",
        "paths": [[], [3, 4]], "transcripts": [["out"], ["in"]],
    }]


def test_single_isoform_has_typed_empty_bubbles(gene_catalog):
    sg = gene_catalog({"t1": [(100, 200), (400, 500)]}).build_splice_graph("G")
    assert sg.bubbles.empty
    assert list(sg.bubbles.columns) == ["source", "sink", "d", "ascode", "type", "paths", "transcripts"]
    assert sg.bubbles["source"].dtype == np.int64
    assert sg.bubbles["sink"].dtype == np.int64
    assert sg.bubbles["d"].dtype == np.int64


def test_ascode_sorts_numerically_past_nine_sites(gene_catalog):
    # Six mutually exclusive single exons between [100,200] and [2000,2100] produce 12 inner sites (1..12).
    # Numeric ordering puts "1-2^,3-4^,...,9-10^,11-12^" (NOT ASCII "1-2^,11-12^,3-4^,...").
    txs = {
        f"t{i}": [(100, 200), (300 + i * 200, 400 + i * 200), (2000, 2100)]
        for i in range(6)
    }
    sg = gene_catalog(txs).build_splice_graph("G")
    assert len(sg.bubbles) == 1
    assert sg.bubbles["ascode"].iloc[0] == "1-2^,3-4^,5-6^,7-8^,9-10^,11-12^"


def _random_gene(rng):
    """2–6 transcripts, each a random subset of non-overlapping exons drawn from a shared pool."""
    cuts = np.sort(rng.choice(np.arange(100, 2000, 10), size=16, replace=False))
    pool = [(int(a), int(b) - 3) for a, b in zip(cuts[:-1], cuts[1:])]
    pool += [(a, b - 4) for a, b in pool[::3]] + [(a + 4, b) for a, b in pool[1::3]]
    txs = {}
    for k in range(rng.integers(2, 7)):
        chosen, end = [], 0
        for a, b in sorted(pool):
            if a > end and rng.random() < 0.4:
                chosen.append((a, b))
                end = b
        txs[f"t{k}"] = chosen or [pool[0]]
    return txs


@pytest.fixture(scope="module")
def random_genes():
    rng = np.random.default_rng(0)
    return [_random_gene(rng) for _ in range(40)]


def _bubbles_by_definition(tx_paths):
    """Every bubble straight from the definition, over all site pairs."""
    n = max(map(max, tx_paths))
    found = {}
    for i in range(n):
        for j in range(i + 1, n + 1):
            inner = {t: tuple(s for s in p if i < s < j) for t, p in tx_paths.items() if i in p and j in p}
            if len(inner) < 2 or set.intersection(*map(set, inner.values())):
                continue
            variants = {}
            for t, chain in inner.items():
                variants.setdefault(chain, []).append(t)
            if len(variants) >= 2:
                found[i, j] = variants
    return found


def _variants(bubbles):
    return {
        (b.source, b.sink): dict(zip(map(tuple, b.paths), b.transcripts)) for b in bubbles.itertuples()
    }


def test_bubbles_equal_the_definition_over_all_site_pairs(gene_catalog, random_genes):
    n_bubbles = 0
    for txs in random_genes:
        sg = gene_catalog(txs).build_splice_graph("G")
        assert _variants(sg.bubbles) == _bubbles_by_definition(sg.tx_paths)
        n_bubbles += len(sg.bubbles)
    assert n_bubbles > 200


def test_mirrored_gene_has_the_same_bubbles(gene_catalog, random_genes):
    for txs in random_genes[:15]:
        mirrored = {t: [(3000 - e, 3000 - s) for s, e in exons] for t, exons in txs.items()}
        plus = gene_catalog(txs, strand="+").build_splice_graph("G")
        minus = gene_catalog(mirrored, strand="-").build_splice_graph("G")
        pd.testing.assert_frame_equal(plus.bubbles, minus.bubbles)
        pd.testing.assert_frame_equal(plus.edges, minus.edges)
        assert (3000 - minus.sites["pos"]).tolist() == plus.sites["pos"].tolist()


def test_graph_tables_agree_with_each_other(gene_catalog, random_genes):
    for txs in random_genes[:15]:
        sg = gene_catalog(txs).build_splice_graph("G")
        kind = sg.sites["kind"]
        edges = sg.edges.set_index(["source", "target"])
        assert edges.index.is_unique
        used = {(u, v, t) for t, path in sg.tx_paths.items() for u, v in zip(path, path[1:])}
        assert used == {(u, v, t) for (u, v), txs_ in edges["tx_ids"].items() for t in txs_}
        for (u, v), edge_kind in edges["kind"].items():
            expected = {("exon_start", "exon_end"): "exon", ("exon_end", "exon_start"): "intron"}
            assert edge_kind == expected.get((kind[u], kind[v]), "terminal")


def test_without_termini_only_the_virtual_ends_go(gene_catalog, random_genes):
    for txs in random_genes[:15]:
        cat = gene_catalog(txs)
        full, inner = cat.build_splice_graph("G"), cat.build_splice_graph("G", include_termini=False)
        last = full.sites.index[-1]
        pd.testing.assert_frame_equal(inner.sites, full.sites.iloc[1:-1])
        assert set(inner.sites["kind"]) == {"exon_start", "exon_end"}
        assert inner.tx_paths.to_dict() == {t: p[1:-1] for t, p in full.tx_paths.items()}
        assert "terminal" not in set(inner.edges["kind"])
        kept = full.bubbles[(full.bubbles["source"] != 0) & (full.bubbles["sink"] != last)]
        pd.testing.assert_frame_equal(inner.bubbles, kept.reset_index(drop=True))
        assert not inner.bubbles["ascode"].str.contains(r"[\[\]]").any()


@pytest.fixture(scope="module")
def suppa2_catalog():
    return TranscriptCatalog.from_gtf(DATA / "suppa2_vM24_subset.gtf.gz")


@pytest.fixture(scope="module")
def suppa2_event_keys():
    """SUPPA2's own events as ``(gene, type, coordinates)``."""
    keys = set()
    for event_id in pd.read_csv(DATA / "suppa2_vM24_subset_strict.ioe.gz", sep="\t")["event_id"]:
        gene, rest = event_id.split(";")
        kind, _chrom, *coords, _strand = rest.split(":")
        keys.add((gene, kind, frozenset(int(x) for c in coords for x in c.split("-"))))
    return keys


def test_named_bubbles_are_suppa2_events(suppa2_catalog, suppa2_event_keys):
    suppa2_type = {"A5SS": "A5", "A3SS": "A3", "AFE": "AF", "ALE": "AL"}
    without_source, without_sink = {"A5SS", "AFE"}, {"A3SS", "ALE"}
    seen = set()
    for gene in suppa2_catalog.genes.index:
        sg = suppa2_catalog.build_splice_graph(gene)
        pos = sg.sites["pos"]
        for b in sg.bubbles[sg.bubbles["type"] != "COMPLEX"].itertuples():
            sites = {s for path in b.paths for s in path}
            sites |= set() if b.type in without_source else {b.source}
            sites |= set() if b.type in without_sink else {b.sink}
            key = (gene, suppa2_type.get(b.type, b.type), frozenset(int(pos[s]) for s in sites))
            assert key in suppa2_event_keys, (gene, b)
            seen.add((b.type, sg.strand))
    assert {t for t, _ in seen} == {"SE", "A5SS", "A3SS", "RI", "MX", "AFE", "ALE"}
    assert {s for _, s in seen} == {"+", "-"}


def test_genes_without_a_graph_raise(gtf_file):
    cat = TranscriptCatalog.from_gtf(gtf_file(
        """\
        chr1	t	gene	1	50	.	+	.	gene_id "lonely";
        chr1	t	exon	400	500	.	.	.	gene_id "unstranded"; transcript_id "u1";
        chr1	t	exon	800	900	.	.	.	gene_id "unstranded"; transcript_id "u1";
        """
    ))
    with pytest.raises(KeyError, match="'ghost' not in genes"):
        cat.build_splice_graph("ghost")
    with pytest.raises(ValueError, match="'lonely' has no transcripts"):
        cat.build_splice_graph("lonely")
    with pytest.raises(ValueError, match=r"has strand '\.'"):
        cat.build_splice_graph("unstranded")


@pytest.mark.parametrize(
    "edit, match",
    [
        (lambda exons: exons[exons["tx_id"] != "tx2"], r"transcript\(s\) \['tx2'\] of gene 'gene1' have no exons"),
        (lambda exons: exons.assign(start=exons["start"].replace(400, 150)), "'tx1' has overlapping or touching exons"),
        (lambda exons: exons.assign(start=exons["start"].replace(400, 201)), "'tx1' has overlapping or touching exons"),
        (lambda exons: exons.assign(strand=["+", "+", "-", "+", "+"]), "exons off its chromosome or strand"),
        (lambda exons: exons.assign(chrom=["chr1", "chr2", "chr1", "chr1", "chr1"]), "exons off its chromosome"),
    ],
    ids=["missing-tx-exons", "overlapping", "touching", "off-strand", "off-chrom"],
)
def test_inconsistent_exon_tables_raise(minimal_catalog, edit, match):
    minimal_catalog.exons = edit(minimal_catalog.exons)
    with pytest.raises(ValueError, match=match):
        minimal_catalog.build_splice_graph("gene1")
