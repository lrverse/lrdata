"""Tests for derived UTRs (``TranscriptCatalog.get_utr`` when no ``utr`` table).

UTR = ``exon ∖ cds`` (the same definition ggtranscript ``add_utr`` uses via
``GenomicRanges::setdiff``), on 1-based inclusive genomic coordinates.
"""

from __future__ import annotations

import pandas as pd
import pytest

from lrdata import TranscriptCatalog
from lrdata._core.catalog import _subtract_inclusive


def test_subtract_inclusive_basic():
    # exon [100,200] minus cds [150,200] -> [100,149]
    assert _subtract_inclusive([(100, 200)], [(150, 200)]) == [(100, 149)]
    # cds fully inside -> two flanks
    assert _subtract_inclusive([(100, 200)], [(150, 170)]) == [(100, 149), (171, 200)]
    # no overlap -> unchanged
    assert _subtract_inclusive([(100, 200)], [(300, 400)]) == [(100, 200)]
    # exon fully covered -> empty
    assert _subtract_inclusive([(100, 200)], [(50, 250)]) == []
    # multi-exon, multi-cds
    assert _subtract_inclusive(
        [(100, 200), (400, 500), (700, 800)],
        [(150, 200), (400, 500), (700, 750)],
    ) == [(100, 149), (751, 800)]


def _catalog_with_cds(minimal_catalog, cds_df, strand="+"):
    mc = minimal_catalog
    tx = mc.transcripts.copy()
    ex = mc.exons.copy()
    if strand == "-":
        tx["strand"] = "-"
        ex["strand"] = "-"
        cds_df = cds_df.copy()
        cds_df["strand"] = "-"
    return TranscriptCatalog(
        genes=mc.genes, transcripts=tx, exons=ex,
        junctions=mc.junctions, tx2junctions=mc.tx2junctions,
        cds=cds_df, utr=None,
    )


# tx1 exons: [100,200] [400,500] [700,800]
CDS = pd.DataFrame([
    {"tx_id": "tx1", "chrom": "chr1", "start": 150, "end": 200, "strand": "+", "frame": 0},
    {"tx_id": "tx1", "chrom": "chr1", "start": 400, "end": 500, "strand": "+", "frame": 0},
    {"tx_id": "tx1", "chrom": "chr1", "start": 700, "end": 750, "strand": "+", "frame": 0},
])


def test_derive_plus_strand(minimal_catalog):
    cat = _catalog_with_cds(minimal_catalog, CDS, strand="+")
    utr = cat.get_utr("tx1").sort_values("start").reset_index(drop=True)
    assert list(zip(utr["start"], utr["end"])) == [(100, 149), (751, 800)]
    # + strand: upstream piece is 5′, downstream is 3′
    assert utr.loc[utr["start"] == 100, "side"].iloc[0] == "5p"
    assert utr.loc[utr["start"] == 751, "side"].iloc[0] == "3p"
    # schema matches the explicit-table schema
    assert list(utr.columns) == ["tx_id", "side", "chrom", "start", "end"]
    # side filter works on derived UTRs
    assert len(cat.get_utr("tx1", side="5p")) == 1


def test_derive_minus_strand_flips_sides(minimal_catalog):
    cat = _catalog_with_cds(minimal_catalog, CDS, strand="-")
    utr = cat.get_utr("tx1").sort_values("start").reset_index(drop=True)
    assert utr.loc[utr["start"] == 100, "side"].iloc[0] == "3p"
    assert utr.loc[utr["start"] == 751, "side"].iloc[0] == "5p"


def test_no_cds_yields_empty(minimal_catalog):
    # minimal_catalog has cds=None -> nothing to derive
    assert minimal_catalog.get_utr("tx1").empty


def test_explicit_table_takes_precedence(minimal_catalog):
    mc = minimal_catalog
    explicit = pd.DataFrame([
        {"tx_id": "tx1", "side": "5p", "chrom": "chr1", "start": 100, "end": 120},
    ])
    cat = TranscriptCatalog(
        genes=mc.genes, transcripts=mc.transcripts, exons=mc.exons,
        junctions=mc.junctions, tx2junctions=mc.tx2junctions,
        cds=CDS, utr=explicit,
    )
    out = cat.get_utr("tx1")
    assert len(out) == 1 and out["end"].iloc[0] == 120  # the explicit row, not derived


def test_cds_outside_exons_fails_loud(minimal_catalog):
    bad_cds = pd.DataFrame([
        {"tx_id": "tx1", "chrom": "chr1", "start": 50, "end": 200, "strand": "+", "frame": 0},
    ])
    cat = _catalog_with_cds(minimal_catalog, bad_cds, strand="+")
    with pytest.raises(ValueError, match="outside its exons"):
        cat.get_utr("tx1")
