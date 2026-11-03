# The `LongData` data model

![lrdata schema](../_static/img/lrdata_schema.svg)

[`LongData`][lrdata.LongData] is a thin subclass of
[`mudata.MuData`](https://mudata.readthedocs.io/). The defining idea: in
long-read single-cell transcriptomics every modality is a **different feature
view of the *same* cells** — gene-level counts, transcript/isoform counts,
junction counts, short-read genes, editing sites — so they all share one cell
axis. lrdata makes that shared axis a hard invariant and gives the structural
annotation a first-class home.

## One cell axis, many feature views

A plain `MuData` is built for multi-omics, where modalities may describe
*different* cells (e.g. RNA vs ATAC on disjoint barcodes), so it tolerates
non-matching `obs`. `LongData` is the opposite: it **requires every modality to
share an identical cell set**.

That invariant is enforced by `AlignedModDict` (the `.mod` container). When you
construct from a dict, or assign a modality:

- if its `obs_names` differ from the existing modalities' as a *set*, it
  **raises** `ValueError`, reporting how many barcodes are missing on each side;
- if only the *order* differs, it is reordered to match (the first modality
  when constructing, an existing one when assigning);
- the global indices are refreshed once.

In-place edits bypass assignment (`del ldata.mod[key]`, AnnData's
`_inplace_subset_obs`). `ldata.update()` refreshes the indices and re-checks
the invariant, raising if the edit broke it; `align_to` (below) repairs the
order.

```python
import anndata as ad
import lrdata as ld

gene       = ad.AnnData(...)   # cells × genes
transcript = ad.AnnData(...)   # same cells × isoforms
junction   = ad.AnnData(...)   # same cells × junctions

ldata = ld.LongData({"gene": gene, "transcript": transcript, "junction": junction})
```

!!! note "Why a subclass and not a convention"
    The shared-cell invariant catches a whole class of barcode-misalignment
    bugs at assignment time instead of letting them surface as silently wrong
    cross-modality comparisons later.

### Promoting an existing `MuData`

`LongData(mdata)` takes a `MuData` in place of a modality dict. This path is
stricter than assignment: the modalities must **already** carry their cells in
the same order, and promotion raises if they do not. It will not reorder them
for you.

The difference comes from what promotion carries across. `obs`, `obsm`, `obsp`
and the `obsmap` index all come over from the source unchanged, and every one
of them is positional. Reordering a modality on the way in would leave those
pointing at the rows its cells used to occupy — a silent corruption of exactly
the bookkeeping the invariant exists to protect. Assignment has no such
baggage: it rebuilds the global indices afterwards, so it can reorder safely.

Reindex the source first when its modalities disagree:

```python
ref = mdata.mod["gene"].obs_names
for key in mdata.mod:
    mdata.mod[key] = mdata.mod[key][ref].copy()

ldata = ld.LongData(mdata)
```

## Three additions over `MuData`

| | what | where it lives |
|---|---|---|
| **1. Shared cell axis** | identical `obs_names` across modalities | `AlignedModDict` (`.mod`) |
| **2. Structural catalog** | a [`TranscriptCatalog`](catalog.md) of genes / transcripts / exons / junctions / … | a first-class `.catalog` slot, **outside** `uns` |
| **3. BAM provenance** | which cell came from which BAM | `obs[sample_col]` + an `uns["bams"]` table |

The catalog sits outside `uns` because it is *structural* annotation, not
per-cell data — and so it earns a typed accessor and validation of its own.

BAM provenance is a small `uns["bams"]` table (columns `sample_col`,
`sample_name`, `path`) keyed to cells via `obs[sample_col]`. lrdata only
**records** this provenance — it never opens a BAM.

```python
ldata.catalog = ld.TranscriptCatalog.from_gtf("annotation.gtf")
ldata.add_bam("/data/sample_A.bam", sample_name="A")
```

## Container methods

Beyond the MuData surface, four primitives cover what downstream code
otherwise re-implements:

```python
ldata.require("transcript")     # modality, or ValueError naming what exists
sub = ldata.subset_obs(mask)    # cells-only subset (mask, positions, or names)
ldata.align_to("gene")          # repair: reorder every modality to a reference
ldata.mirror_catalog_columns("transcript", ["sqanti_category"])
```

`subset_obs` copies modalities and global annotations but carries the
catalog **by reference** — annotation is unaffected by cell subsetting —
and keeps the full `uns["bams"]` table, matching view semantics.
`align_to` works below the assignment invariant (which refuses to act on
an already-broken container) and re-establishes it on the way out.

## The lrdata / scLR boundary

lrdata is *only the container*: the data structure, its invariants, IO, and the
structural derivations of the catalog (junctions, events, splice graphs).
Analysis — BAM reading, normalization, statistics, plotting — belongs to
downstream tools such as scLR, which operate on a `LongData` through their own
functions. To attach an accessor without subclassing, decorate a class with
`@ld.register_lrdata_namespace("x")` (exposed as `ldata.x`; its `__init__` must
be `(self, ldata: LongData)`) or `@ld.register_catalog_namespace("x")`
(`cat.x`; `(self, cat: TranscriptCatalog)`).

A real object looks like this:

```text
LongData object with n_obs x n_vars = 2500 x 199442
  5 modalities
    gene:        2500 x 22276
    transcript:  2500 x 33097
    junction:    2500 x 110286
    gene_sr:     2500 x 31053
    editing:     2500 x 2730
  catalog: present
```

## Next

- [The transcript catalog](catalog.md) — the structural annotation.
- [Coordinate conventions](coordinates.md) — how positions are encoded.
- Reading & writing is via `read_h5lr` / `write_h5lr` (and the Zarr variants);
  `lrdata.concat` stacks several `LongData` along cells (union of features,
  sample keys read from `obs["sample_name"]`), merging their catalogs and
  `uns["bams"]`.
