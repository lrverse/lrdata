# Junctions & the `tx2junctions` matrix

![Junctions and the tx2junctions matrix](../_static/img/tx2junctions.svg)

In a [`TranscriptCatalog`][lrdata.TranscriptCatalog], **exons** are the segments
kept in the mature mRNA, and a **junction** is an intron removed by splicing —
the link between two consecutive exons, identified by its genomic coordinates
(`chrom:intron_start-intron_end:strand`, 1-based inclusive intronic
coordinates). A junction is *derived* from exon adjacency; it is not a feature
in the GTF. Transcripts that share an intron share one junction row, whose
`gene_ids_all` lists every gene using it (`gene_id` is the first).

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
`142552 × 285032` for the SiT CBS2 demo catalog, with 700,321 non-zeros.

```python
# which junctions does a transcript use?
catalog.get_junctions("tx1")          # ['chr1:201-299:+', 'chr1:401-499:+']

# which transcripts share a given junction? (a column of the matrix)
catalog.txs_containing("chr1:201-299:+")   # ['tx1', 'tx3']
```
