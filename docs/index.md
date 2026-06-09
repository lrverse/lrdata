# lrdata

<img src="_static/img/lrdata_schema.svg" alt="lrdata schema" align="right" width="320" markdown>

`lrdata` is a lightweight wrapper around [MuData](https://mudata.readthedocs.io/)
that adds the few data-structure features long-read single-cell transcriptomics
needs, while staying fully compatible with the
[scverse](https://scverse.org/) ecosystem
([AnnData](https://anndata.readthedocs.io/), MuData,
[Scanpy](https://scanpy.readthedocs.io/)).

Each modality is a different **feature view of the same cells** — gene-,
transcript-, and junction-level counts — so `lrdata` enforces a shared cell axis
across modalities and gives the transcript annotation a first-class home.

`lrdata` adds exactly three structural features on top of `MuData`:

1. **Shared cell-axis enforcement** across modalities.
2. A first-class [`TranscriptCatalog`][lrdata.TranscriptCatalog] slot
   (genes / transcripts / exons / junctions / events), stored outside `uns`.
3. Optional **cell-to-BAM provenance** via `obs[sample_col]` + `uns["bams"]`.

## Installation

```bash
pip install lrdata
```

## Quickstart

```python
import anndata as ad
import lrdata as ld

gene = ad.AnnData(...)
transcript = ad.AnnData(...)
junction = ad.AnnData(...)

ldata = ld.LongData(
    {"gene": gene, "transcript": transcript, "junction": junction},
    bam_path="/data/sample_A.bam",
)

# the catalog is a structural object, not an analysis output:
ldata.catalog = ld.TranscriptCatalog.from_gtf("annotation.gtf")

ld.write_h5lr("sample_A.h5lr", ldata)
ldata2 = ld.read_h5lr("sample_A.h5lr")
```

## File format

`.h5lr` is a MuData-like HDF5 layout with an extra top-level `/catalog` group;
the root carries `encoding-type = "lrdata"`. Modality groups remain
`encoding-type = "anndata"`, so each modality is still readable by plain
`anndata` / `mudata`. A Zarr store with the same layout is available via
`ld.write_zarr` / `ld.read_zarr`.

## API reference

The full API is auto-generated from docstrings — see the **API reference**
section in the navigation, starting with [`LongData`][lrdata.LongData] and
[`TranscriptCatalog`][lrdata.TranscriptCatalog].
