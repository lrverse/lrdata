# The `LongData` data model

![lrdata schema](../_static/img/lrdata_schema.svg)

[`LongData`][lrdata.LongData] subclasses
[`mudata.MuData`](https://mudata.readthedocs.io/) for the long-read single-cell
setting, where every modality — genes, transcripts, junctions, short-read genes,
editing sites — is a different feature view of the **same cells**.

## Shared cell-axis invariant

Unlike plain `MuData`, which allows disjoint cell barcodes across modalities,
`LongData` enforces an identical, duplicate-free `obs_names` set across every
modality. `AlignedModDict` (`.mod`) checks this invariant on all dict mutations
(`__setitem__`, `__delitem__`, `pop`, `popitem`, `clear`, `update`,
`setdefault`, `|=`):

- mismatched cell sets or duplicate barcodes raise `ValueError` and roll back
  the mutation atomically;
- matching cells in a different order are reordered to match existing
  modalities (or the first modality at construction);
- global indices (`obs`, `var`, `obsmap`, `varmap`) refresh once, removing
  stale bookkeeping on modality deletion. If global `varm` or `varp` is
  non-empty and a mutation adds or replaces a modality, `update_var` raises
  `ValueError` rather than silently dropping it.

In-place edits on a child `AnnData` (e.g. `_inplace_subset_obs`) bypass
`AlignedModDict`. Call `ldata.update()` to validate and refresh indices, or
`ldata.align_to(ref)` to repair cell ordering across all modalities and global
`obs` / `obsm` / `obsp`.

### Promoting a `MuData`

`LongData(mdata)` promotes an existing `MuData` strictly: all modalities must
**already** have cells in identical order, because `obs`, `obsm`, `obsp`, and
`obsmap` are carried over positionally. Reindex misaligned modalities first:

```python
ref = mdata.mod["gene"].obs_names
for key in mdata.mod:
    mdata.mod[key] = mdata.mod[key][ref].copy()

ldata = ld.LongData(mdata)
```

## Additions over `MuData`

| addition | what it holds | where it lives |
|---|---|---|
| **Shared cell axis** | identical `obs_names` across modalities | `AlignedModDict` (`.mod`) |
| **Structural catalog** | [`TranscriptCatalog`](catalog.md) of genes / transcripts / exons / junctions / events | `.catalog` slot (outside `uns`) |
| **BAM provenance** | cell-to-BAM mapping (`sample_col`, `sample_name`, `path`) | `obs[sample_col]` + `uns["bams"]` |

```python
ldata.catalog = ld.TranscriptCatalog.from_gtf("annotation.gtf.gz")
ldata.add_bam("/data/sample_A.bam", sample_name="A")
ldata.update_bam_path("A", "/archive/sample_A.bam")
```

`lrdata` only records BAM provenance (`ldata.bams` returns `uns["bams"]` by
reference) — it never opens a BAM file.

## Container methods

```python
ldata.require("transcript")                              # modality or ValueError listing available ones
sub = ldata.subset_obs(mask)                             # cells-only copy (mask, positions, or names)
ldata.align_to("gene")                                   # reorder modalities & global obs/obsm/obsp
ldata.mirror_catalog_columns("transcript", ["biotype"])  # map scalar catalog columns onto mod.var
ldata.mirror_catalog_columns("gene_nuclear", ["name"], table="genes")
```

- `subset_obs` copies modalities and global `obs` / `obsm` / `obsp` directly
  (preserving integer dtypes and sparse pairwise matrices), shares `.catalog`
  by reference, and keeps `uns["bams"]`.
- `mirror_catalog_columns` maps `gene` / `gene_sr` → `genes`, `transcript` →
  `transcripts`, `junction` → `junctions`, `event` → `events` by default
  (override via `table=`), and rejects tuple-valued sequence columns that
  `AnnData.var` cannot serialize.

## Concatenation & I/O

[`lrdata.concat`][lrdata.concat] stacks `LongData` objects along cells
(defaults: `join="outer"`, `label="sample_name"`, `index_unique="-"`),
merging catalogs via [`merge_catalogs`][lrdata.merge_catalogs] and combining
`uns["bams"]`. Modalities sharing feature IDs across distinct modalities (e.g.
`gene` and `gene_sr`) concatenate directly when `merge=None` and global
`varm` / `varp` are empty; merging global `var` / `varm` / `varp` requires
globally unique `var_names`.

Persist via `write_h5lr` / `read_h5lr` or `write_zarr` / `read_zarr`
(`read_catalog=False` skips `/catalog`, and `read_catalog(store)` reads only
`/catalog`). `write_h5mu` raises `TypeError` to prevent silently dropping
`.catalog`.

## Scope & extensions

`lrdata` stops at the container, invariants, I/O, and structural catalog
derivations. Analysis, BAM reading, and plotting live in downstream packages.
Attach accessors without subclassing via `@ld.register_lrdata_namespace("x")`
(`ldata.x`, `__init__(self, ldata)`) or `@ld.register_catalog_namespace("x")`
(`cat.x`, `__init__(self, cat)`); `ld.ExtensionNamespace` is re-exported for
typing.

```text
LongData object with n_obs x n_vars = 2500 x 199442
  obs: 'sample_name'
  uns: 'bams'
  5 modalities
    gene:        2500 x 22276
    transcript:  2500 x 33097
    junction:    2500 x 110286
    gene_sr:     2500 x 31053
    editing:     2500 x 2730
  catalog: present (55,385 genes, 142,552 transcripts, 285,032 junctions)
  bams: 1 row
```

## Next

- [The transcript catalog](catalog.md) — relational structural annotation.
- [Coordinate conventions](coordinates.md) — 1-based inclusive rules.
