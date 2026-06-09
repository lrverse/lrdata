# Junctions &amp; the `tx2junctions` matrix

![Junctions and the tx2junctions matrix](../_static/img/tx2junctions.svg)

In a [`TranscriptCatalog`][lrdata.TranscriptCatalog], **exons** are the segments
kept in the mature mRNA, and a **junction** is an intron removed by splicing —
the link between two consecutive exons, identified by its genomic coordinates
(`chrom:intron_start-intron_end:strand`). A junction is *derived* from exon
adjacency; it is not a feature in the GTF.

`tx2junctions` is a boolean sparse matrix of shape `(n_transcripts, n_junctions)`:

- **rows** = transcripts (`catalog.transcripts.index`)
- **columns** = every *distinct* junction in the catalog
  (`catalog.junctions.index`) — one shared set, deduplicated across all
  transcripts
- **`[i, j] = True`** means transcript *i* is built using junction *j*

In the figure, three transcripts of one gene yield three distinct junctions:

| transcript | ① 201–299 (E1–E2) | ② 401–499 (E2–E3) | ③ 201–499 (skip E2) |
|---|:---:|:---:|:---:|
| **tx1** — E1·E2·E3 | 1 | 1 | 0 |
| **tx2** — E1·E3 | 0 | 0 | 1 |
| **tx3** — E1·E2 | 1 | 0 | 0 |

`tx1` itself has only two junctions; the third column exists because `tx2`'s
exon-skipping junction belongs to the shared column set. Reading a **row** gives
a transcript's splicing fingerprint; reading a **column** shows which
transcripts share a splice site.

Because each transcript uses only a handful of the genome-wide junctions, the
matrix is overwhelmingly zero and is stored as a `scipy.sparse` CSR matrix —
`142552 × 285032` for the demo catalog, yet only a few MB on disk.

```python
# which junctions does a transcript use?
catalog.get_junctions("tx1")          # ['chr1:201-299:+', 'chr1:401-499:+']

# which transcripts share a given junction? (slice the column)
j = catalog.junctions.index.get_loc("chr1:201-299:+")
catalog.transcripts.index[catalog.tx2junctions[:, j].nonzero()[0]]
```
