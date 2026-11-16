# lrdata

<img src="_static/img/lrdata_logo.svg#only-light" alt="lrdata logo" align="right" width="280" markdown>
<img src="_static/img/lrdata_logo_dark.svg#only-dark" alt="lrdata logo" align="right" width="280" markdown>

`lrdata` provides [`LongData`][lrdata.LongData], a
[MuData](https://mudata.readthedocs.io/) subclass for long-read single-cell
transcriptomics in the [scverse](https://scverse.org/) ecosystem. It keeps
every MuData slot and method and adds three things:

1. **Shared cell-axis enforcement** — every modality (gene, transcript,
   junction, … counts) holds the same cells in the same order.
2. A first-class [`TranscriptCatalog`][lrdata.TranscriptCatalog] slot
   (genes / transcripts / exons / junctions / events), stored outside `uns`.
3. Optional **cell-to-BAM provenance** via `obs[sample_col]` + `uns["bams"]`.

lrdata is the container only: it does no plotting and never reads a BAM.

## Installation

`lrdata` is not on PyPI. Install it from GitHub (Python ≥ 3.11):

```bash
pip install git+https://github.com/jefferyUstc/lrdata
```

or from a clone, adding the optional `graph` extra (networkx) for
[splice graphs](concepts/splice-graphs.md):

```bash
git clone https://github.com/jefferyUstc/lrdata
cd lrdata
pip install -e ".[graph]"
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
    bam_path="/data/sample_A.bam",   # tags every cell sample_name="sample_A"
)

# the catalog is a structural object, not an analysis output:
ldata.catalog = ld.TranscriptCatalog.from_gtf("annotation.gtf")

ld.write_h5lr("sample_A.h5lr", ldata)
ldata2 = ld.read_h5lr("sample_A.h5lr")
```

## File format

`.h5lr` is the `.h5mu` HDF5 layout plus a top-level `/catalog` group (written
when a catalog is set); the root carries `encoding-type = "lrdata"` and BAM
provenance stays an ordinary `/uns/bams` table. Modality groups keep
`encoding-type = "anndata"`, so one modality reads without lrdata —
`mudata.read_h5ad("sample_A.h5lr", "gene")`. `ld.write_zarr` /
`ld.read_zarr` store the same layout in Zarr.

## API reference

The full API is auto-generated from docstrings — see the **API reference**
section in the navigation, starting with [`LongData`][lrdata.LongData] and
[`TranscriptCatalog`][lrdata.TranscriptCatalog].
