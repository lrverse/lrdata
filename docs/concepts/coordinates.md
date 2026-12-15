# Coordinate conventions

![Coordinate conventions on one locus](../_static/img/coordinates.svg)

> **Every coordinate stored in `lrdata` is 1-based, inclusive** (same as GTF).
> Convert only at a tool boundary: `start − 1` for BED (0-based half-open),
> `end + 1` for [`ggtracks`](https://github.com/jefferyUstc/ggtracks-python)
> (1-based half-open).

## Summary

| where | convention | example (exon E1 = chr1 100–200) |
|---|---|---|
| `genes` / `transcripts` / `exons` / `cds` / `utr` | **1-based inclusive** | `start=100, end=200` |
| junction IDs | **1-based inclusive, intronic** | `chr1:201-299:+` |
| event IDs (SUPPA2) | **exonic-boundary positions** | `…:200-300:…` |
| `ggtracks` intervals (hand-off) | **1-based half-open** | `[100, 201)` |
| BED / bigWig / bedGraph (hand-off) | **0-based half-open** | `[99, 200)` |

- **Junction IDs are intronic:** between exons `…–200` and `300–…`, the intron
  is `E1.end + 1 … E2.start − 1` = `chr1:201-299:+`. `donor_site` /
  `acceptor_site` are strand-aware (`+`: donor = `start`, acceptor = `end`;
  `−`: flipped; unstranded `"."`: nullable `Int64` `pd.NA`).
- **Event IDs use exonic boundaries** (`200-300`), matching SUPPA2 so event IDs
  join directly with SUPPA2 outputs.

## Inclusive UTR derivation

When no explicit `utr` table is stored, `cat.get_utr(tx_id)` /
`cat.utrs_of(tx_ids)` compute `exon ∖ cds` in closed 1-based arithmetic. For
exons `100–200`, `300–400`, `500–600` with CDS `150–200`, `300–400`, `500–550`:

```python
cat.get_utr("tx1")
# tx_id side chrom  start  end
#   tx1   5p  chr1    100  149
#   tx1   3p  chr1    551  600
```

Segments strictly upstream of `min(cds.start)` are `5p` and strictly downstream
of `max(cds.end)` are `3p` (flipped on `−`). Internal gaps between CDS blocks
(e.g. frameshifts or selenocysteine codons) are excluded rather than labeled as
UTR. Unstranded (`"."`) transcripts and CDS coordinates outside exons raise
`ValueError`.

## Pitfalls

- Do not pass catalog `start`/`end` to BED / pysam (0-based half-open) without
  converting to `(start − 1, end)`.
- Do not use that BED shift for 1-based half-open layers (`ggtracks`): keep
  `start` and use `end + 1`.
- Do not compare intronic junction coordinates (`201-299`) directly against
  exonic SUPPA2 event coordinates (`200-300`).

## Next

- [Junctions & `tx2junctions`](junctions.md) — intronic coordinates in action.
- [Splicing events](events.md) — SUPPA2 exonic-boundary IDs.
