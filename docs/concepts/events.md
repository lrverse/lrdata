# Splicing events

![The seven local splicing-event types](../_static/img/events.svg)

[`detect_events()`][lrdata.TranscriptCatalog] identifies local alternative
splicing events following SUPPA2 `generateEvents` (strict boundaries; verified
against SUPPA2 on GENCODE vM24).

## The seven types

| type | name | definition |
|---|---|---|
| `SE` | skipped exon | exon between U and D skipped by another transcript splicing U → D |
| `A5SS` | alt 5′ splice site | two introns sharing an acceptor; alternative donor lies inside the longer exon |
| `A3SS` | alt 3′ splice site | two introns sharing a donor; alternative acceptor lies inside the longer exon |
| `RI` | retained intron | intron between two exons spanned exactly by a single exon in another transcript |
| `MX` | mutually exclusive exons | two non-overlapping exons between the same U end and D start |
| `AF` | alternative first exon | non-overlapping first exons splicing to the same second-exon start |
| `AL` | alternative last exon | non-overlapping last exons spliced from the same penultimate-exon end |

`inclusion_junctions` corresponds to SUPPA2's first alternative (the form ψ
quantifies):

- `SE` — the two flanking junctions (exclusion is the skip junction);
- `A5SS`, `A3SS` — the junction of the longer exon;
- `RI` — empty `()` for retention (exclusion is the spliced intron);
- `MX`, `AF`, `AL` — the alternative exon at the smaller genomic coordinate (on
  either strand).

`alt_start` / `alt_end` bound the alternative region: the cassette exon (`SE`),
the extra exonic stretch (`A5SS` / `A3SS`), the intron (`RI`), or both
alternative exons (`MX` / `AF` / `AL`).

## Event IDs & worked example

Event IDs match SUPPA2's format (`A5SS` / `A3SS` written as `A5` / `A3`), using
**exonic-boundary** coordinates (see [Coordinates](coordinates.md)):

```text
<gene_id>;<TYPE>:<chrom>:<key_coords>:<strand>
```

On the two-isoform gene from [Junctions](junctions.md) (`tx1` keeps middle exon
`300–400`, `tx2` skips it):

```text
event_id                      event_type  alt_start  alt_end  inclusion_junctions                   exclusion_junctions
G1;SE:chr1:200-300:400-500:+  SE                300      400  ('chr1:201-299:+', 'chr1:401-499:+')  ('chr1:201-499:+',)
```

## Usage

```python
cat.detect_events()                             # all 7 types -> overwrites cat.events
cat.detect_events(types=["SE", "RI"])           # subset of ld.EVENT_TYPES
cat.detect_events(min_transcripts_per_gene=3)   # default 2
cat.detect_events(include_transcripts=True)     # add inclusion_transcripts / exclusion_transcripts
```

`cat.events` columns are `event_type`, `gene_id`, `chrom`, `alt_start`,
`alt_end`, `strand`, `inclusion_junctions`, `exclusion_junctions` (all junction
and optional transcript sets stored as `tuple[str, ...]`). On unstranded
(`"."`) genes, directional types (`A5SS`, `A3SS`, `AF`, `AL`) are skipped with
a warning while symmetric types (`SE`, `RI`, `MX`) are still detected.

## Next

- [Splice graphs & bubbles](splice-graphs.md) — global per-gene alternative splicing.
- [Junctions & `tx2junctions`](junctions.md) — the underlying junction matrix.
