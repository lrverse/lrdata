# Junctions & the `tx2junctions` matrix

![Junctions and the tx2junctions matrix](../_static/img/tx2junctions.svg)

In a [`TranscriptCatalog`][lrdata.TranscriptCatalog], a **junction** is the
intron between two adjacent exons, derived from exon coordinates and identified
as `chrom:intron_start-intron_end:strand` (1-based inclusive intronic
coordinates). Transcripts sharing an intron share one `junctions` row:
`gene_ids_all` stores an immutable `tuple[str, ...]` of every gene using it
(`gene_id` is the first), and unstranded (`"."`) junctions hold nullable
`Int64` `pd.NA` in `donor_site` / `acceptor_site`.

`tx2junctions` is a boolean `scipy.sparse.csr_matrix` of shape
`(n_transcripts, n_junctions)`:

- **rows** ↔ `catalog.transcripts.index`;
- **columns** ↔ `catalog.junctions.index` (deduplicated across the catalog);
- **`[i, j] = True`** iff transcript *i* contains junction *j*.

For the three transcripts in the figure:

| transcript | ① 201–299 (E1–E2) | ② 401–499 (E2–E3) | ③ 201–499 (skip E2) |
|---|:---:|:---:|:---:|
| **tx1** — E1·E2·E3 | 1 | 1 | 0 |
| **tx2** — E1·E3 | 0 | 0 | 1 |
| **tx3** — E1·E2 | 1 | 0 | 0 |

Row lookups read CSR directly and column lookups use a lazily cached CSC
transpose, so both queries are O(degree):

```python
catalog.get_junctions("tx1")               # ['chr1:201-299:+', 'chr1:401-499:+']
catalog.txs_containing("chr1:201-299:+")   # ['tx1', 'tx3']
```

## Next

- [Splicing events](events.md) — local inclusion / exclusion patterns over junctions.
- [Splice graphs & bubbles](splice-graphs.md) — per-gene graph representation.
