"""Tests for ``lrdata._core.splice_graph``: per-gene splice graphs and their bubbles."""

from __future__ import annotations

import importlib
import importlib.util
import sys

import pytest

from lrdata import TranscriptCatalog


def _site(*positions):
    return tuple(("site", p) for p in positions)


def _paths(bubble):
    """``{path: transcripts}`` of a bubble, independent of enumeration order."""
    return {tuple(p): txs for p, txs in zip(bubble.paths, bubble.path_transcripts)}


_SE = {"in": [(100, 200), (400, 500), (700, 800)], "out": [(100, 200), (700, 800)]}


@pytest.mark.parametrize("include_termini", [True, False])
@pytest.mark.parametrize(
    "strand, source, sink, detour",
    [("+", 200, 700, _site(200, 400, 500, 700)), ("-", 700, 200, _site(700, 500, 400, 200))],
)
def test_cassette_exon_is_se(gene_catalog, include_termini, strand, source, sink, detour):
    sg = gene_catalog(_SE, strand=strand).build_splice_graph("G", include_termini=include_termini)
    assert {kind for kind, _ in sg.graph.nodes} == ({"site", "TSS", "PAS"} if include_termini else {"site"})
    [bubble] = sg.bubbles
    assert (bubble.type, bubble.source, bubble.sink) == ("SE", ("site", source), ("site", sink))
    assert _paths(bubble) == {detour: ["in"], _site(source, sink): ["out"]}


@pytest.mark.parametrize("strand", ["+", "-"])
def test_retained_intron_is_ri(gene_catalog, strand):
    cat = gene_catalog({
        "spliced": [(100, 150), (200, 300), (400, 500), (600, 700)],
        "retained": [(100, 150), (200, 500), (600, 700)],
    }, strand=strand)
    [bubble] = cat.build_splice_graph("G").bubbles
    assert bubble.type == "RI"
    assert sorted(_paths(bubble).values()) == [["retained"], ["spliced"]]


@pytest.mark.parametrize("strand", ["+", "-"])
def test_mutually_exclusive_exons_are_mx(gene_catalog, strand):
    cat = gene_catalog({
        "a": [(100, 200), (300, 400), (900, 1000)],
        "b": [(100, 200), (600, 700), (900, 1000)],
    }, strand=strand)
    [bubble] = cat.build_splice_graph("G").bubbles
    assert bubble.type == "MX"
    assert sorted(_paths(bubble).values()) == [["a"], ["b"]]


def test_three_paths_are_complex_and_the_enumeration_is_capped(gene_catalog):
    cat = gene_catalog({
        "a": [(100, 200), (300, 400), (900, 1000)],
        "b": [(100, 200), (600, 700), (900, 1000)],
        "skip": [(100, 200), (900, 1000)],
    })
    [bubble] = cat.build_splice_graph("G").bubbles
    assert bubble.type == "COMPLEX"
    assert sorted(_paths(bubble).values()) == [["a"], ["b"], ["skip"]]
    [capped] = cat.build_splice_graph("G", max_paths_per_bubble=2).bubbles
    assert len(capped.paths) == 2


def test_consecutive_events_are_separate_bubbles(gene_catalog):
    # Both cassettes are skipped by one transcript: two SE bubbles, never one spanning both.
    sg = gene_catalog({
        "all": [(100, 200), (300, 400), (500, 600), (700, 800), (900, 1000)],
        "skips": [(100, 200), (500, 600), (900, 1000)],
    }).build_splice_graph("G")
    assert [(b.type, b.source, b.sink) for b in sg.bubbles] == [
        ("SE", ("site", 200), ("site", 500)), ("SE", ("site", 600), ("site", 900)),
    ]


def test_single_isoform_has_no_bubbles(gene_catalog):
    sg = gene_catalog({"t1": [(100, 200), (400, 500)]}).build_splice_graph("G")
    assert sg.bubbles == []
    assert repr(sg) == "<SpliceGraph gene='G' nodes=4 edges=3 bubbles=0>"


@pytest.mark.parametrize(
    "gene_id, error, match",
    [
        ("ghost", KeyError, "not in catalog.genes"),
        ("lonely", ValueError, "has no transcripts"),
        ("bare", ValueError, "has no exons"),
        ("unstranded", ValueError, "unparseable strand '.'"),
    ],
)
def test_genes_without_a_graph_raise(gtf_file, gene_id, error, match):
    cat = TranscriptCatalog.from_gtf(gtf_file(
        """\
        chr1	t	gene	1	50	.	+	.	gene_id "lonely";
        chr1	t	transcript	100	300	.	+	.	gene_id "bare"; transcript_id "b1";
        chr1	t	transcript	400	900	.	.	.	gene_id "unstranded"; transcript_id "u1";
        chr1	t	exon	400	500	.	.	.	gene_id "unstranded"; transcript_id "u1";
        chr1	t	exon	800	900	.	.	.	gene_id "unstranded"; transcript_id "u1";
        """
    ))
    with pytest.raises(error, match=match):
        cat.build_splice_graph(gene_id)


def test_missing_networkx_names_the_extra(monkeypatch):
    find_spec = importlib.util.find_spec
    monkeypatch.setattr(
        importlib.util, "find_spec", lambda name, *a: None if name == "networkx" else find_spec(name, *a),
    )
    monkeypatch.delitem(sys.modules, "lrdata._core.splice_graph")
    with pytest.raises(ImportError, match=r"pip install 'lrdata\[graph\]'"):
        importlib.import_module("lrdata._core.splice_graph")
