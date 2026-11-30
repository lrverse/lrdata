# Splice graphs & bubbles

![A per-gene splice graph and one bubble](../_static/img/splice-graph.svg)

Where [splicing events](events.md) give a *local* view (one junction pair at a
time), a **splicing graph** gives the *global* view of a gene's isoforms at once.
[`build_splice_graph()`][lrdata.TranscriptCatalog] builds the graph of
Heber et al. (2002) and finds its alternative-splicing **bubbles** as
ASTALAVISTA defines them (Sammeth et al. 2008), the way Bioconductor's
SplicingGraphs implements that definition. The result is a set of plain
tables; nothing beyond pandas is needed.

## The model

- **Sites** are the nodes: every exon start and exon end of the gene's
  transcripts, *in transcription order* — an `exon_start` is an acceptor or a
  transcript start, an `exon_end` a donor or a transcript end. A start and an
  end at one coordinate are two sites, so a one-base exon is no special case.
  Sites are numbered `1 … n` along transcription, on either strand.
- A virtual **root `R`** (site `0`) precedes every transcript's first site
  and a virtual **leaf `L`** (site `n + 1`) follows its last, so transcripts
  that start or end at different places still share a source and a sink.
  `include_termini=False` leaves both out.
- A **transcript** is the path `R → start → end → start → … → end → L`.
  **Edges** join consecutive sites of a transcript: an **exon** edge
  (start → end), an **intron** edge (end → start), or a **terminal** edge
  from `R` or to `L`.
- A **bubble** is a pair of sites `(source, sink)` that at least two
  transcripts pass through, with no site in between shared by all of them.
  Its **variants** are the distinct site chains those transcripts take from
  source to sink. Only annotated transcripts define variants — a path that
  exists in the graph but in no transcript is not one.

## AS codes and types

Each bubble carries its **AS code**. The sites its variants use are numbered
`1 … k` along transcription; a variant is written as those numbers, each
followed by `-` (exon start) or `^` (exon end); a variant with no site is
`0`. In a bubble that opens at `R` the first symbol of a variant becomes `[`,
in one that closes at `L` the last becomes `]`. Variants are sorted and
joined by commas. Because everything is read along transcription, the code
of a layout does not depend on its strand.

`type` names the seven simple codes; every other bubble is `COMPLEX`:

| AS code | `type` | reads as |
|---|---|---|
| `0,1-2^` | `SE` | one variant has an exon the other skips |
| `1^,2^` | `A5SS` | two alternative exon ends (donors) |
| `1-,2-` | `A3SS` | two alternative exon starts (acceptors) |
| `0,1^2-` | `RI` | one variant splices an intron the other retains |
| `1-2^,3-4^` | `MX` | two mutually exclusive exons |
| `1[2^,3[4^` | `AFE` | two alternative first exons |
| `1-2],3-4]` | `ALE` | two alternative last exons |

A bubble is `COMPLEX` when it has three or more variants, or two that differ
by more than one of these patterns. Bubbles nest: two cassette exons that
are skipped independently give two `SE` bubbles *and* the `COMPLEX` bubble
around both. Transcripts that merely start or end at different coordinates
make bubbles at `R` / `L` whose codes are not in the table, so on a real
annotation most bubbles are `COMPLEX` (about four in five on GENCODE vM24
chr19). Select what you need:

```python
simple = sg.bubbles[sg.bubbles["type"] != "COMPLEX"]
internal = cat.build_splice_graph("G1", include_termini=False).bubbles
```

## Worked example

The two-isoform gene from the [events example](events.md) — `tx1` through the
middle exon, `tx2` skipping it — builds to:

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

sg.tx_paths
tx1    [0, 1, 2, 3, 4, 5, 6, 7]
tx2          [0, 1, 2, 5, 6, 7]

sg.bubbles
source  sink  d  ascode type         paths     transcripts
     2     5  2  0,1-2^   SE  [[], [3, 4]]  [[tx2], [tx1]]
```

The single bubble runs from site 2 (E1's end, position 200) to site 5 (E3's
start, position 500). `tx2` takes no site in between (`0`); `tx1` takes
sites 3 and 4, the start and end of the middle exon (`1-2^`).

## The object

```python
sg = cat.build_splice_graph("G1", include_termini=True)
sg.gene_id, sg.strand
sg.sites       # index site_id: pos, kind
sg.edges       # source, target, kind, tx_ids
sg.tx_paths    # tx_id → list of site ids
sg.bubbles     # source, sink, d, ascode, type, paths, transcripts
```

In `bubbles`, `d` is the number of variants, and `paths` and `transcripts`
hold one entry per variant in the order of `ascode`: the site ids between
source and sink, and the transcripts taking them. The `source` / `target`
columns of `edges` are what graph libraries expect, e.g.
`networkx.from_pandas_edgelist(sg.edges, create_using=networkx.DiGraph, edge_attr=True)`.

## Two complementary views

The splicing graph and [`detect_events()`](events.md) describe the same
alternative splicing for **different purposes**:

| | `detect_events()` | `build_splice_graph()` |
|---|---|---|
| view | local, **genome-wide** | structural, **per-gene** |
| output | flat table of events with junction sets | sites, edges, paths and bubbles |
| unit | a *pair* of alternatives, as SUPPA2 lists them | a *complete* bubble with all its variants |
| labels | `SE A5SS A3SS RI MX AF AL` | `SE A5SS A3SS RI MX AFE ALE COMPLEX` |
| built for | **quantification** (PSI / ΔPSI) | **structural inspection** — traverse, or draw with your own tools |

Every named bubble is an event SUPPA2 reports with the same type at the same
sites (`AFE` / `ALE` there are `AF` / `AL`). The converse does not hold: a
bubble with three variants contains several pairwise events and is `COMPLEX`
here. Use `detect_events()` when you need events to count reads on, and the
graph when you need to see how a gene's isoforms relate.

## References

- Heber S, Alekseyev M, Sze S-H, Tang H, Pevzner PA. Splicing graphs and EST
  assembly problem. *Bioinformatics* 18 Suppl 1:S181–S188 (2002).
- Sammeth M, Foissac S, Guigó R. A general definition and nomenclature for
  alternative splicing events. *PLoS Comput Biol* 4(8):e1000147 (2008).
- Pagès H, Bindreither D, Carlson M, Morgan M. SplicingGraphs. Bioconductor.

## Next

- [Splicing events](events.md) — the local, SUPPA2-defined counterpart.
- [Junctions & `tx2junctions`](junctions.md) — the edges, as a matrix.
