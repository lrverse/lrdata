# Splice graphs & bubbles

![A per-gene splice graph and one bubble](../_static/img/splice-graph.svg)

[`build_splice_graph()`][lrdata.TranscriptCatalog] builds one gene's splicing
graph (Heber et al. 2002) and enumerates its ASTALAVISTA alternative-splicing
bubbles (Sammeth et al. 2008, matching Bioconductor `SplicingGraphs`), using
only pandas tables. Requires a stranded (`+` / `−`) gene with non-overlapping
exons (`ValueError` otherwise).

## Graph & bubble model

- **Sites** (`1 … n` in transcription order on either strand): every unique
  `exon_start` and `exon_end` of the gene's transcripts; a start and end at the
  same coordinate remain distinct sites. Virtual root `R` (site `0`) and leaf
  `L` (site `n + 1`) anchor transcript termini (`include_termini=False` omits
  both).
- **Edges** connect consecutive sites along annotated transcripts: `exon`
  (start → end), `intron` (end → start), or `terminal` (from `R` / to `L`).
- **Bubbles** are `(source, sink)` pairs traversed by ≥ 2 transcripts with no
  intermediate site shared by all of them. Only annotated transcript paths form
  variants.

## AS codes & types

Internal bubble sites are numbered `1 … k` along transcription with `-`
(`exon_start`) or `^` (`exon_end`); an empty path is `0`, a first site from `R`
uses `[`, and a last site into `L` uses `]`. Variants are sorted and
comma-joined. `ld.BUBBLE_TYPES` maps the seven simple codes; all others (≥ 3
variants, compound patterns, or staggered termini) are labeled `COMPLEX`:

| AS code | `type` | meaning |
|---|---|---|
| `0,1-2^` | `SE` | skipped exon |
| `1^,2^` | `A5SS` | alternative 5′ splice site (donor) |
| `1-,2-` | `A3SS` | alternative 3′ splice site (acceptor) |
| `0,1^2-` | `RI` | retained intron |
| `1-2^,3-4^` | `MX` | mutually exclusive exons |
| `1[2^,3[4^` | `AFE` | alternative first exons |
| `1-2],3-4]` | `ALE` | alternative last exons |

```python
sg = cat.build_splice_graph("G1", include_termini=True)
simple = sg.bubbles[sg.bubbles["type"] != "COMPLEX"]
internal = cat.build_splice_graph("G1", include_termini=False).bubbles
```

## Worked example & object layout

For the two-isoform cassette-exon gene (`tx1` includes `300–400`, `tx2` skips
it):

```text
<SpliceGraph gene='G1' sites=8 edges=8 bubbles=1>

sg.sites                        sg.edges
site_id   pos        kind       source  target      kind      tx_ids
0        <NA>           R            0       1  terminal  [tx1, tx2]
1         100  exon_start            1       2      exon  [tx1, tx2]
2         200    exon_end            2       3    intron       [tx1]
3         300  exon_start            2       5    intron       [tx2]
4         400    exon_end            3       4      exon       [tx1]
5         500  exon_start            4       5    intron       [tx1]
6         600    exon_end            5       6      exon  [tx1, tx2]
7        <NA>           L            6       7  terminal  [tx1, tx2]

sg.tx_paths                     sg.bubbles
tx1  [0, 1, 2, 3, 4, 5, 6, 7]   source  sink  d  ascode  type  paths         transcripts
tx2  [0, 1, 2, 5, 6, 7]              2     5  2  0,1-2^  SE    [[], [3, 4]]  [[tx2], [tx1]]
```

`sg` exposes `gene_id`, `strand`, `sites`, `edges`, `tx_paths`, and `bubbles`
(`d` = variant count; `paths` and `transcripts` follow `ascode` order).
`sg.edges` feeds directly into graph libraries, e.g.
`networkx.from_pandas_edgelist(sg.edges, create_using=networkx.DiGraph, edge_attr=True)`.

## `detect_events()` vs `build_splice_graph()`

| | `detect_events()` | `build_splice_graph()` |
|---|---|---|
| scope | local, genome-wide | global, per-gene |
| unit | pairwise SUPPA2 alternatives | complete bubble with all variants |
| labels | `SE A5SS A3SS RI MX AF AL` | `SE A5SS A3SS RI MX AFE ALE COMPLEX` |
| use case | quantification (PSI / ΔPSI) | structural inspection / traversal |

## References

- Heber S, Alekseyev M, Sze S-H, Tang H, Pevzner PA. *Bioinformatics* 18 Suppl 1:S181–S188 (2002).
- Sammeth M, Foissac S, Guigó R. *PLoS Comput Biol* 4(8):e1000147 (2008).
- Pagès H, Bindreither D, Carlson M, Morgan M. *SplicingGraphs* (Bioconductor).

## Next

- [Splicing events](events.md) — local SUPPA2 counterpart.
- [Junctions & `tx2junctions`](junctions.md) — edges as a sparse matrix.
