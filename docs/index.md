# lrdata

<img src="_static/img/lrdata_logo.svg#only-light" alt="lrdata logo" align="right" width="280" markdown>
<img src="_static/img/lrdata_logo_dark.svg#only-dark" alt="lrdata logo" align="right" width="280" markdown>

`lrdata` provides [`LongData`][lrdata.LongData], a
[MuData](https://mudata.readthedocs.io/) subclass (`axis=0`) for long-read
single-cell transcriptomics in the [scverse](https://scverse.org/) ecosystem.
It keeps every MuData slot and method and adds three things:

1. **Shared cell-axis enforcement** — every modality (gene, transcript,
   junction, … counts) holds the exact same cells in the same order.
2. A first-class [`TranscriptCatalog`][lrdata.TranscriptCatalog] slot
   (`genes`, `transcripts`, `exons`, `junctions`, optional `cds` / `utr` /
   `events`), stored outside `uns`.
3. Optional **cell-to-BAM provenance** via `obs[sample_col]` + `uns["bams"]`.

`lrdata` is the container only: it does no plotting and never opens a BAM.

## Installation

Install from GitHub (Python ≥ 3.11):

```bash
pip install git+https://github.com/jefferyUstc/lrdata
```

or editable from a clone:

```bash
git clone https://github.com/jefferyUstc/lrdata
cd lrdata
pip install -e .
```

## Quickstart

```python
import anndata as ad
import lrdata as ld

ldata = ld.LongData(
    {"gene": ad.AnnData(...), "transcript": ad.AnnData(...), "junction": ad.AnnData(...)},
    bam_path="/data/sample_A.bam",   # tags cells obs["sample_name"] = "sample_A"
)
ldata.catalog = ld.TranscriptCatalog.from_gtf("annotation.gtf.gz")

ld.write_h5lr("sample_A.h5lr", ldata)
ldata2 = ld.read_h5lr("sample_A.h5lr")
```

## File format

`.h5lr` uses the `.h5mu` HDF5 layout plus a top-level `/catalog` group (when a
catalog is set), with root `encoding-type = "lrdata"` and BAM provenance in
`/uns/bams`. Modality groups keep `encoding-type = "anndata"`, so individual
modalities read without `lrdata` via `mudata.read_h5ad("sample_A.h5lr", "gene")`.

- [`read_h5lr`][lrdata.read_h5lr]`(..., read_catalog=False)` skips `/catalog`
  for fast matrix inspection; [`read_catalog`][lrdata.read_catalog]`(path)`
  loads only `/catalog` without reading matrices.
- [`write_zarr`][lrdata.write_zarr] / [`read_zarr`][lrdata.read_zarr] store the
  same layout in Zarr (v2 or v3).
- `ldata.write_h5mu(...)` is intentionally disabled (`TypeError`) so `.catalog`
  cannot be silently dropped; use `ldata.write_h5lr(...)` (alias
  `ldata.write(...)`) or `ldata.write_zarr(...)`.

## API reference

Auto-generated from docstrings under **API reference** in the navigation,
starting with [`LongData`][lrdata.LongData],
[`TranscriptCatalog`][lrdata.TranscriptCatalog], and [`concat`][lrdata.concat].
