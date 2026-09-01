# Coordinate conventions

![Coordinate conventions on one locus](../_static/img/coordinates.svg)

Genomic coordinates are the most common source of off-by-one bugs, because
different tools count differently. lrdata is internally consistent: every
coordinate it stores is 1-based, inclusive. You only meet another convention
when handing data off — and the two you will meet are **different from each
other**: BED is 0-based half-open, while the
[`ggtracks`](https://github.com/jefferyUstc/ggtracks-python) display layer is
**1-based** half-open. This page is the one rule you need to remember.

## The rule

> **Everything in lrdata is 1-based, inclusive.** Convert only at a hand-off,
> and convert to the frame that tool actually uses: `end + 1` for `ggtracks`
> (1-based half-open), `start − 1` for BED (0-based half-open).

| where | convention | example (exon E1 = chr1 100–200) |
|---|---|---|
| `genes` / `transcripts` / `exons` / `cds` / `utr` | **1-based inclusive** | `start=100, end=200` |
| junction ids | **1-based inclusive, intronic** | `chr1:201-299:+` |
| event ids (SUPPA2) | **exonic-boundary positions** | `…:200-300:…` |
| `ggtracks` intervals (on hand-off) | **1-based half-open** | `[100, 201)` |
| BED / bigWig / bedGraph (on hand-off) | **0-based half-open** | `[99, 200)` |

The last two rows describe the *same 101 bases*; only the origin differs. Two
half-open frames one base apart is exactly the kind of thing that renders
without error and is wrong — see [Pitfalls](#pitfalls).

Two subtleties beyond the base:

- **Junction ids use *intronic* coordinates:** for adjacent exons, the junction
  is `E1.end + 1 … E2.start − 1`. With E1 `…–200` and E2 `300–…`, the junction
  is `chr1:201-299:+`. See [Junctions](junctions.md).
- **Event ids use the *exonic boundary* positions** flanking the intron(s)
  (the SUPPA2 convention), e.g. `200` and `300`, not `201`/`299`. See
  [Splicing events](events.md). The two conventions are intentional so event
  ids line up with SUPPA2 tooling.

Donor/acceptor orientation is strand-aware: on `+` the donor is the intron's
5′ (smaller) coordinate; on `−` it is the larger one. The `junctions` table
records both as `donor_site` / `acceptor_site`.

## Interval arithmetic stays 1-based inclusive

Operations on coordinates use inclusive math. The catalog derives UTRs as the
exonic regions outside the CDS — `exon ∖ cds` — using `_subtract_inclusive`,
the integer analogue of `GenomicRanges::setdiff` on closed intervals:

```python
>>> from lrdata._core.catalog import _subtract_inclusive
>>> _subtract_inclusive([(100, 200)], [(150, 200)])   # exon minus a CDS piece
[(100, 149)]
```

So for a transcript whose CDS covers `150–200`, `300–400`, `500–550` inside
exons `100–200`, `300–400`, `500–600`, the derived UTR is:

```text
tx_id side chrom  start  end
  tx1   5p  chr1    100  149      # E1 upstream of the CDS
  tx1   3p  chr1    551  600      # E3 downstream of the CDS
```

(E2 is fully coding, so it contributes no UTR.) Sides are assigned by strand:
the piece upstream of the CDS is 5′, downstream is 3′ — flipped on the `−`
strand. If a CDS base ever falls outside the exons, derivation **fails loud**
rather than silently corrupting the subtraction.

## Pitfalls

- Don't hand a 1-based inclusive catalog `start`/`end` to a tool expecting BED
  (0-based half-open) without converting (`start − 1`, same `end`).
- **Don't reach for that BED conversion when the destination is `ggtracks`.**
  It is 1-based half-open, so the conversion is `end + 1` with `start`
  unchanged — `[100, 201)`, not `[99, 200)`. Its readers already do this at the
  file boundary: GTF/GFF3 gets `end + 1`, and the BED family (BED, bigWig,
  bedGraph, cytoband) is shifted *up* to 1-based. A 0-based frame still
  **renders** — `GenomicMapper` only computes relative layout — but its axis
  labels read one base low and it sits one base off every correctly-built layer
  in the same figure.
- Don't compare a junction id (`201-299`, intronic) against an event id
  (`200-300`, exonic) coordinate-for-coordinate — they describe the same locus
  in different frames.

## Next

- [Junctions & `tx2junctions`](junctions.md) — intronic coordinates in action.
- [Splicing events](events.md) — the exonic-boundary id format.
