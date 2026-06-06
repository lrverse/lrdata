"""Tests for :class:`lrdata._core.coords.GenomicMapper`.

Covers both intron-compression modes:

* ``scale`` — multiplicative (the historic behaviour), and
* ``clamp`` — absolute ``min(length, target_gap_width)``, the
  ggtranscript ``shorten_gaps``-style mode added for the track grammar.
"""

from __future__ import annotations

import numpy as np
import pytest

from lrdata._core.coords import GenomicMapper

# exon1 [0,100) | intron [100,1100) len=1000 | exon2 [1100,1200) len=100
SPANS = [(0, 100, "exon"), (100, 1100, "intron"), (1100, 1200, "exon")]


def test_scale_mode_is_default_and_unchanged():
    m = GenomicMapper(SPANS, intron_scale=0.15, intron_min=20)
    assert m.intron_mode == "scale"
    # gap 1000 * 0.15 = 150 -> exon2 starts at display 100 + 150 = 250
    assert m.to_display(1100) == pytest.approx(250.0)
    assert m.display_extent == (0.0, 350.0)


def test_clamp_mode_preserves_exon_widths_and_clamps_gap():
    m = GenomicMapper(SPANS, intron_mode="clamp", target_gap_width=50, intron_min=20)
    # exon1 0..100, gap clamped to 50 -> 100..150, exon2 150..250
    assert m.to_display(0) == pytest.approx(0.0)
    assert m.to_display(100) == pytest.approx(100.0)
    assert m.to_display(1100) == pytest.approx(150.0)
    assert m.to_display(1200) == pytest.approx(250.0)
    assert m.display_extent == (0.0, 250.0)
    assert m.target_gap_width == 50


def test_clamp_only_reduces_never_enlarges():
    # gap of 30 bp is below target 50 -> must stay 30, not grow to 50
    spans = [(0, 100, "exon"), (100, 130, "intron"), (130, 230, "exon")]
    m = GenomicMapper(spans, intron_mode="clamp", target_gap_width=50, intron_min=20)
    assert m.to_display(130) == pytest.approx(130.0)


def test_clamp_respects_intron_min():
    # gap 15 bp < intron_min 20 -> never compressed regardless of mode
    spans = [(0, 100, "exon"), (100, 115, "intron"), (115, 215, "exon")]
    m = GenomicMapper(spans, intron_mode="clamp", target_gap_width=5, intron_min=20)
    assert m.to_display(115) == pytest.approx(115.0)


def test_roundtrip_on_exonic_positions_both_modes():
    exonic = np.array([0, 50, 99, 1100, 1150, 1199], dtype=float)
    for mode, kw in (("scale", {}), ("clamp", {"target_gap_width": 40})):
        m = GenomicMapper(SPANS, intron_mode=mode, intron_min=20, **kw)
        back = m.to_genomic_array(m.to_display_array(exonic))
        assert np.allclose(back, exonic, atol=1e-6), (mode, back)


def test_from_intervals_threads_clamp_params():
    # two exons separated by a 1 kb gap
    m = GenomicMapper.from_intervals(
        [(0, 100), (1100, 1200)],
        intron_mode="clamp",
        target_gap_width=25,
        intron_min=20,
    )
    assert m.intron_mode == "clamp"
    assert m.target_gap_width == 25
    assert m.to_display(1100) == pytest.approx(125.0)  # 100 + 25


@pytest.mark.parametrize(
    "kwargs",
    [
        {"intron_mode": "bogus"},
        {"target_gap_width": -1},
    ],
)
def test_invalid_params_fail_loud(kwargs):
    with pytest.raises(ValueError):
        GenomicMapper(SPANS, **kwargs)
