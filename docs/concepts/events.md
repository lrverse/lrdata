# Splicing events

![The seven local splicing-event types](../_static/img/events.svg)

A *local splicing event* is a small, well-defined difference between isoforms of
the same gene, described by which junctions **include** versus **exclude** an
alternative element. [`detect_events()`][lrdata.TranscriptCatalog] scans the
catalog tables and produces a SUPPA2-style event table.

## The seven types

| type | name | definition |
|---|---|---|
| `SE` | skipped exon | a middle exon included via two junctions, excluded via one |
| `A5SS` | alt 5′ splice site | alternative **donor** (intron 5′ end varies; acceptor shared) |
| `A3SS` | alt 3′ splice site | alternative **acceptor** (intron 3′ end varies; donor shared) |
| `RI` | retained intron | a junction lying inside another transcript's exon of the same gene |
| `MX` | mutually exclusive exons | a pair of exons sharing flanks, never co-occurring |
| `AF` | alternative first exon | different first exons sharing a common second exon |
| `AL` | alternative last exon | different last exons sharing a common penultimate exon |

Each event is stored with its **inclusion** and **exclusion** junction sets, so
it is really a pattern over [`tx2junctions`](junctions.md).

## Event ids (SUPPA2 format)

```text
<gene_id>;<TYPE>:<chrom>:<key_coords>:<strand>
```

The `key_coords` are the **exonic boundary** positions adjacent to the
intron(s) — not intronic coordinates (see [Coordinates](coordinates.md)). This
matches SUPPA2 so ids line up with SUPPA2 GTF tooling.

## Worked example

Take a gene with two isoforms — `tx1` keeps the middle exon, `tx2` skips it
(the same structure as the [junctions example](junctions.md)). `detect_events()`
returns:

```text
event_id                          event_type  alt_start  alt_end  inclusion_junctions               exclusion_junctions
G1;SE:chr1:200-300:400-500:+      SE                300      400  [chr1:201-299:+, chr1:401-499:+]  [chr1:201-499:+]
G1;A5SS:chr1:200-500:400-500:+    A5SS              201      400  [chr1:201-499:+]                  [chr1:401-499:+]
G1;A3SS:chr1:200-300:200-500:+    A3SS              300      499  [chr1:201-299:+]                  [chr1:201-499:+]
```

The **SE** call is the obvious one: include the cassette exon via
`201-299` + `401-499`, or exclude it via the long skip `201-499`.

!!! note "Why one skip yields three events"
    A single exon-skip is decomposed into several *local* events because the
    skip junction `201-499` **shares a donor** with `201-299` (→ an `A5SS`
    relative to it) and **shares an acceptor** with `401-499` (→ an `A3SS`).
    Local-event detection describes geometry between junction *pairs*, so the
    same isoform difference legitimately surfaces under more than one type.
    This is expected SUPPA2-style behavior, not a bug.

## Usage

```python
cat.detect_events()                        # all seven types → fills cat.events
cat.detect_events(types=["SE", "RI"])      # only some types
cat.detect_events(min_transcripts_per_gene=3)   # require ≥3 isoforms per gene
```

The result is stored on `cat.events` (columns: `event_type`, `gene_id`,
`chrom`, `alt_start`, `alt_end`, `strand`, `inclusion_junctions`,
`exclusion_junctions` — the alternative region as typed integer bounds)
and is re-computed each time you call it.

## Next

- [Splice graphs & bubbles](splice-graphs.md) — the complementary *global*,
  per-gene view of alternative splicing.
- [Junctions & `tx2junctions`](junctions.md) — the inclusion/exclusion sets.
