# Splicing events

![The seven local splicing-event types](../_static/img/events.svg)

A *local splicing event* is a small, well-defined difference between isoforms of
the same gene, described by which junctions **include** versus **exclude** an
alternative element. [`detect_events()`][lrdata.TranscriptCatalog] scans the
catalog tables and finds the events SUPPA2 `generateEvents` finds (strict
boundaries; checked against SUPPA2's own output on GENCODE vM24).

## The seven types

| type | name | definition |
|---|---|---|
| `SE` | skipped exon | an exon between exons U and D, where another transcript splices U directly to D |
| `A5SS` | alt 5′ splice site | two introns sharing their acceptor, the alternative donor inside the longer exon |
| `A3SS` | alt 3′ splice site | two introns sharing their donor, the alternative acceptor inside the longer exon |
| `RI` | retained intron | an intron between two exons, where another transcript has one exon spanning both exactly |
| `MX` | mutually exclusive exons | two non-overlapping exons, each between the same U end and D start |
| `AF` | alternative first exon | non-overlapping first exons splicing to the same second-exon start |
| `AL` | alternative last exon | non-overlapping last exons spliced from the same penultimate-exon end |

Each event is stored with its **inclusion** and **exclusion** junction sets, so
it is really a pattern over [`tx2junctions`](junctions.md). The inclusion side
is SUPPA2's first alternative, the form its ψ counts:

- `SE` — the exon spliced in (two junctions); exclusion skips it (one).
- `A5SS`, `A3SS` — the longer exon, which includes the alternative stretch.
- `RI` — the retained intron; `inclusion_junctions` is **empty** (retention
  has no junction) and `exclusion_junctions` is the spliced intron.
- `MX`, `AF`, `AL` — the alternative exon at the smaller genomic coordinate,
  on either strand.

`alt_start` / `alt_end` bound the alternative region: the exon (SE), the extra
exonic stretch (A5SS / A3SS), the intron (RI), or both alternative exons
(MX / AF / AL).

## Event ids (SUPPA2 format)

```text
<gene_id>;<TYPE>:<chrom>:<key_coords>:<strand>
```

The ids are SUPPA2's, so they join with SUPPA2's own tables; SUPPA2 writes
A5SS / A3SS as `A5` / `A3`. The `key_coords` are the **exonic boundary**
positions adjacent to the intron(s) — not intronic coordinates (see
[Coordinates](coordinates.md)).

## Worked example

Take a gene with two isoforms — `tx1` keeps the middle exon, `tx2` skips it
(the same structure as the [junctions example](junctions.md)). `detect_events()`
returns one event:

```text
event_id                          event_type  alt_start  alt_end  inclusion_junctions               exclusion_junctions
G1;SE:chr1:200-300:400-500:+      SE                300      400  [chr1:201-299:+, chr1:401-499:+]  [chr1:201-499:+]
```

Include the cassette exon via `201-299` + `401-499`, or exclude it via the
long skip `201-499`. The skip shares an acceptor with `401-499` and a donor
with `201-299`, but neither alternative site lies inside an exon of the other
isoform, so the pair is not also an `A5SS` or `A3SS`.

## Usage

```python
cat.detect_events()                        # all seven types → fills cat.events
cat.detect_events(types=["SE", "RI"])      # only some types
cat.detect_events(min_transcripts_per_gene=3)   # require ≥3 isoforms per gene (default 2)
```

The result is returned and stored on `cat.events` (columns: `event_type`,
`gene_id`, `chrom`, `alt_start`, `alt_end`, `strand`, `inclusion_junctions`,
`exclusion_junctions` — the alternative region as typed integer bounds, the
junction sets as lists of junction ids); each call overwrites it.
`ld.EVENT_TYPES` holds the seven type codes.

## Next

- [Splice graphs & bubbles](splice-graphs.md) — the complementary *global*,
  per-gene view of alternative splicing.
- [Junctions & `tx2junctions`](junctions.md) — the inclusion/exclusion sets.
