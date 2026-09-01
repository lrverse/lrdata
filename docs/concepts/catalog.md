# The transcript catalog

![TranscriptCatalog tables](../_static/img/catalog.svg)

A [`TranscriptCatalog`][lrdata.TranscriptCatalog] is the *structural* annotation
behind a [`LongData`](data-model.md): a small **relational database** of genes,
transcripts, exons, junctions, and (optionally) CDS / UTR / splicing events.
It is the same for every cell, so it lives in its own `.catalog` slot rather
than in `uns`.

## The tables

| table | index | links to | stored or derived |
|---|---|---|---|
| `genes` | `gene_id` | — | stored |
| `transcripts` | `tx_id` | `gene_id` → `genes` | stored |
| `exons` | (row) | `tx_id` → `transcripts` | stored |
| `cds` | (row) | `tx_id` → `transcripts` | stored (optional) |
| `utr` | (row) | `tx_id` → `transcripts` | **derived** (`exon − cds`) or stored |
| `junctions` | `junction_id` | — | **derived** (exon adjacency) |
| `tx2junctions` | — | rows ↔ `transcripts`, cols ↔ `junctions` | **derived** (sparse bool) |
| `events` | `event_id` | `gene_id` → `genes` | **detected** on demand |

The tables are linked by **foreign keys**, exactly like a normalized database,
and that linkage is validated on construction:

- every `transcripts.gene_id` must exist in `genes` (else `ValueError`);
- `tx2junctions.shape` must equal `(n_transcripts, n_junctions)` and be a
  `scipy.sparse` matrix (else `TypeError` / `ValueError`).

!!! note "Stored vs derived vs detected"
    - **Stored** tables come straight from the source (see [From GTF to the
      catalog](from-gtf.md)).
    - **Derived** tables are computed from structure: `junctions` /
      `tx2junctions` from exon adjacency, and `utr` as `exon − cds` when no
      explicit UTR table is present.
    - **`events`** are produced only when you call `detect_events()`.

## Accessors

Per-transcript lookups return tidy sub-frames or lists:

```python
cat = ld.TranscriptCatalog.from_gtf("annotation.gtf")

cat.get_exons("tx1")        # exon rows for a transcript
cat.get_cds("tx1")          # CDS rows (empty if none)
cat.get_utr("tx1")          # UTR rows (derived if no explicit table)
cat.get_junctions("tx1")    # list of junction_ids the transcript uses
```

Batch shapes serve loops and per-gene tools — one scan instead of one per
transcript:

```python
cat.transcripts_of_gene("G1")     # tx ids of a gene, in table order
cat.exons_of(["tx1", "tx2"])      # exon rows for many transcripts at once
cat.junction_ids_by_coords()      # (chrom, start, end, strand) → junction_id
```

Annotation columns are written through the annotation API — aligned by id,
with the locus-identity columns protected from overwrite:

```python
cat.annotate_transcripts(df)      # df indexed by tx_id
cat.annotate_junctions(scores)    # scores indexed by junction_id
```

Two methods turn the structure into analysis objects:

```python
cat.detect_events()              # → fills cat.events  (see Splicing events)
cat.build_splice_graph("G1")     # → a SpliceGraph     (see Splice graphs)
```

## Scale

A catalog from a full annotation keeps this shape at scale — the demo dataset
is `genes 55385×6`, `transcripts 142552×11`, `exons 842873×6`,
`junctions 285032×11`, `cds 528267×6`. See
[From GTF to the catalog](from-gtf.md) for the table contents.

## Next

- [From GTF to the catalog](from-gtf.md) — how the tables are built.
- [Junctions & `tx2junctions`](junctions.md) — the splicing bridge.
- [Splicing events](events.md) and [Splice graphs](splice-graphs.md) — analysis.
- [Coordinate conventions](coordinates.md) — the `start`/`end` rules.
