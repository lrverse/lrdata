"""detect_events against SUPPA2 ``generateEvents`` itself.

The fixture is 29 GENCODE vM24 mouse genes chosen to carry every event type
on both strands; the expected table is SUPPA2's own output on it
(``suppa.py generateEvents -f ioe -e SE SS MX RI FL``, strict boundaries,
SUPPA2 commit f41febf). On the whole of vM24 the two agree on 78,416 of
SUPPA2's 78,417 events. The exception is in this fixture: SUPPA2's MX
matching compares the *sum* of the two flanking coordinates
(``MXE.coord_match``), so it also pairs two exons whose flanks differ;
detect_events requires the same flanks.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest

from lrdata import TranscriptCatalog

DATA = Path(__file__).parent / "data"
FLANK_SUM_MX = ("ENSMUSG00000005043.13;MX:chr11:119346837-119347688:119347891-119350924:"
                "119347784-119349540:119349621-119349977:-")


@pytest.fixture(scope="module")
def catalog():
    cat = TranscriptCatalog.from_gtf(DATA / "suppa2_vM24_subset.gtf.gz")
    cat.detect_events()
    return cat


@pytest.fixture(scope="module")
def suppa2():
    return pd.read_csv(DATA / "suppa2_vM24_subset_strict.ioe.gz", sep="\t", index_col=0)


def test_event_ids_match_suppa2(catalog, suppa2):
    assert set(suppa2.index) - set(catalog.events.index) == {FLANK_SUM_MX}
    assert set(catalog.events.index) <= set(suppa2.index)


def test_every_type_and_strand_is_covered(catalog):
    covered = set(zip(catalog.events["event_type"], catalog.events["strand"]))
    assert covered == {(t, s) for t in ("SE", "A5SS", "A3SS", "RI", "MX", "AF", "AL") for s in "+-"}


def test_inclusion_is_suppa2s_first_alternative(catalog, suppa2):
    tx_row = {t: i for i, t in enumerate(catalog.transcripts.index)}
    j_col = {j: i for i, j in enumerate(catalog.junctions.index)}
    tx2j = catalog.tx2junctions.tocsr()

    def carries(tx, junctions):
        return all(tx2j[tx_row[tx], j_col[j]] for j in junctions)

    for event_id, ev in catalog.events.iterrows():
        alternative = suppa2.at[event_id, "alternative_transcripts"].split(",")
        others = set(suppa2.at[event_id, "total_transcripts"].split(",")) - set(alternative)
        assert all(carries(t, ev["inclusion_junctions"]) for t in alternative), event_id
        assert all(carries(t, ev["exclusion_junctions"]) for t in others), event_id
