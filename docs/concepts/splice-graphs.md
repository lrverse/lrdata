# Splice graphs & bubbles

![A per-gene splice graph and one bubble](../_static/img/splice-graph.svg)

Where [splicing events](events.md) give a *local* view (one junction pair at a
time), a **splice graph** gives the *global* view of a gene's isoforms at once.
[`build_splice_graph()`][lrdata.TranscriptCatalog] builds the classical
representation (Heber et al. 2002) and finds its alternative-splicing
**bubbles**. It needs networkx, the optional `graph` extra
(`pip install -e ".[graph]"` from a clone); without it the call raises
`ImportError` naming the extra.

## The model

- **Nodes** are splice sites — donor and acceptor positions, as
  `("site", pos)` — plus terminal sentinels `("TSS", pos)` and `("PAS", pos)`
  for transcript starts and ends (omitted with `include_termini=False`).
- **Edges** connect consecutive sites along a transcript: an **exon** edge
  (within an exonic block) or an **intron** edge (a splice from donor to
  acceptor).
- A **bubble** is a `(source, sink)` pair with **≥ 2 distinct paths** between
  them — i.e. a local alternative-splicing choice.

## Worked example

The two-isoform gene from the [events example](events.md) — `tx1` through the
middle exon, `tx2` skipping it — builds to:

```text
<SpliceGraph gene='G1' nodes=6 edges=6 bubbles=1>
nodes: [('TSS', 100), ('site', 200), ('site', 300), ('site', 400), ('site', 500), ('PAS', 600)]
  bubble type=SE source=('site', 200) sink=('site', 500) n_paths=2 path_tx=[['tx1'], ['tx2']]
```

The single bubble runs from `site 200` (E1's donor) to `site 500` (E3's
acceptor): one path goes `200 → 300 → 400 → 500` *through* the middle exon
(`tx1`), the other goes `200 → 500` directly (`tx2`).

## The objects

```python
sg = cat.build_splice_graph("G1", include_termini=True, max_paths_per_bubble=8)
sg.gene_id        # "G1"
sg.graph          # a networkx.DiGraph
sg.bubbles        # list[Bubble]

b = sg.bubbles[0]
b.source, b.sink          # ('site', 200), ('site', 500)
b.paths                   # the ≥2 node paths (at most max_paths_per_bubble)
b.path_transcripts        # [['tx1'], ['tx2']]
b.type                    # one of: SE A5SS A3SS MX RI ALE AFE COMPLEX
```

## Two complementary views

The splice graph and [`detect_events()`](events.md) describe the same
alternative splicing for **different purposes**:

| | `detect_events()` | `build_splice_graph()` |
|---|---|---|
| view | local, **genome-wide** | structural, **per-gene** |
| output | flat table of events | a graph + typed bubbles |
| built for | **quantification** (PSI / ΔPSI) | **structural inspection** — traverse, or draw with your own tools |

On a clean locus the two agree on the label — here both call it `SE`. Bubble
typing is a *coarse, geometry-based* label: a bubble with more than two paths,
or irregular geometry, is `COMPLEX` (the local-event view has no equivalent),
and a bubble that opens at a `TSS` node is `AFE`, one that closes at a `PAS`
node `ALE`, whatever lies inside it. When you need standardized, comparable
event calls, prefer `detect_events()`; when you need to traverse or draw a
gene's isoform structure, use the splice graph.

!!! note "Distinguishing skips from retained introns"
    A skipped exon and a retained intron are *identical* by inner-node count
    (both `{0, 2}`). The classifier tells them apart by the **edge kind** of
    the straight path: a single intron edge ⇒ exon skip (`SE`), a single exon
    edge ⇒ intron retention (`RI`).

## Next

- [Splicing events](events.md) — the local, SUPPA2-defined counterpart.
- [Junctions & `tx2junctions`](junctions.md) — the edges, as a matrix.
