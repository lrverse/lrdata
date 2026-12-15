# The transcript catalog

![TranscriptCatalog tables](../_static/img/catalog.svg)

A [`TranscriptCatalog`][lrdata.TranscriptCatalog] is the cell-independent
structural annotation attached to a [`LongData`](data-model.md): a normalized
relational table set of genes, transcripts, exons, junctions, and optional
CDS / UTR / splicing events.

## Schema & invariants

| table | index | canonical columns | link | origin |
|---|---|---|---|---|
| `genes` | `gene_id` | `chrom`, `start`, `end`, `strand`, `biotype`, `name` | — | stored |
| `transcripts` | `tx_id` | `gene_id`, `chrom`, `start`, `end`, `strand`, `biotype`, `length`, `name`, `support_level` | `gene_id` → `genes` | stored |
| `exons` | (row) | `tx_id`, `exon_number`, `chrom`, `start`, `end`, `strand` | `tx_id` → `transcripts` | stored |
| `cds` | (row) | `tx_id`, `chrom`, `start`, `end`, `strand`, `frame` | `tx_id` → `transcripts` | optional |
| `utr` | (row) | `tx_id`, `side`, `chrom`, `start`, `end` | `tx_id` → `transcripts` | optional / derived |
| `junctions` | `junction_id` | `chrom`, `start`, `end`, `strand`, `gene_id`, `gene_ids_all`, `donor_site`, `acceptor_site` | — | derived |
| `tx2junctions` | — | boolean CSR `(n_transcripts, n_junctions)` | rows ↔ `transcripts`, cols ↔ `junctions` | derived |
| `events` | `event_id` | `event_type`, `gene_id`, `chrom`, `alt_start`, `alt_end`, `strand`, `inclusion_junctions`, `exclusion_junctions` | `gene_id` → `genes` | detected |

When `cat.utr` is `None`, `get_utr` / `utrs_of` derive UTRs on demand as
`exon ∖ cds` (`cat.utr` remains `None`). `events` is `None` until
`detect_events()` is called (optional `inclusion_transcripts` /
`exclusion_transcripts` columns are added when `include_transcripts=True`).

Validation runs on construction and on all table setters (`genes`,
`transcripts`, `exons`, `junctions`, `cds`, `utr`, `events`, `tx2junctions`):

- `genes`, `transcripts`, `junctions`, and `events` must have unique indices;
- `transcripts.gene_id` (non-empty) and `events.gene_id` must exist in `genes`;
  `exons.tx_id`, `cds.tx_id`, and `utr.tx_id` must exist in `transcripts`;
- `utr.side` values must be `"5p"` or `"3p"`;
- `tx2junctions` must be a `scipy.sparse` matrix of shape
  `(n_transcripts, n_junctions)` (coerced to CSR).

### Memory & storage representation

High-redundancy string columns (`chrom`, `strand`, `biotype`, `gene_id`,
`tx_id`, `frame`, `side`, `event_type`, `support_level`) are dictionary-encoded
as `pandas.Categorical` **only on disk** (HDF5 / Zarr) and decoded back to
shared plain-string arrays in memory — preserving compact files and fast I/O
without pandas `Categorical` `groupby` / assignment pitfalls, while lazy
per-column row indices keep repeated queries O(result) and invalidate
automatically on table reassignment or DataFrame-level writes (`.loc` /
`.iloc` / `.at`, column assignment, `inplace` methods; legacy chained writes
via an extracted `Series` or raw `ndarray` are unsupported). Multi-valued
columns
(`junctions.gene_ids_all`, `events.*_junctions`, `events.*_transcripts`) store
immutable `tuple[str, ...]`.

## Querying & transforming

```python
cat = ld.TranscriptCatalog.from_gtf("annotation.gtf.gz")

# Single-feature & batch lookups (indexed, no full-table scan)
cat.get_exons("tx1")
cat.get_cds("tx1")                       # typed empty frame if non-coding; KeyError if unknown
cat.get_utr("tx1", side="3p")            # explicit or derived
cat.get_junctions("tx1")                 # list[str] (O(degree) CSR row)
cat.txs_containing("chr1:201-299:+")     # list[str] (O(degree) lazy CSC col)
cat.transcripts_of_gene("G1")
cat.exons_of(["tx1", "tx2"])
cat.utrs_of(["tx1", "tx2"])
cat.junction_ids_by_coords()             # (chrom, start, end, strand) -> junction_id

# Relational mutations & merging
cat.annotate_genes(gene_meta)            # aligned by index; locus columns protected
cat.annotate_transcripts(tx_meta)
cat.annotate_junctions(junc_meta)
sub = cat.subset(gene_ids=["G1"])        # junctions derived from kept txs; events kept only for gene_ids-only
ren = cat.rename_ids(gene_map={"G1": "GENE1"})   # injective remap across all tables incl. events
merged = ld.merge_catalogs([cat_a, cat_b])       # union gene spans & gene_ids_all; drops events

# Structural analyses
cat.detect_events()                      # fills cat.events
cat.build_splice_graph("G1")             # returns SpliceGraph
```

## Next

- [From GTF to the catalog](from-gtf.md) — parsing GTF / GFF3 files.
- [Junctions & `tx2junctions`](junctions.md) — the sparse splicing bridge.
- [Splicing events](events.md) and [Splice graphs](splice-graphs.md) — splicing analysis.
- [Coordinate conventions](coordinates.md) — 1-based inclusive rules.
