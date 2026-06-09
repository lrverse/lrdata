[![PyPI](https://img.shields.io/pypi/v/lrdata.svg)](https://pypi.org/project/lrdata)
[![License](https://img.shields.io/badge/license-MIT-blue.svg)](https://github.com/jefferyUstc/lrdata/blob/main/LICENSE)
[![Python](https://img.shields.io/badge/python-3.11%2B-blue.svg)](https://pypi.org/project/lrdata)

<img
  src="docs/_static/img/lrdata_schema.svg"
  class="dark-light" align="right" width="350" alt="lrdata schema"
/>

# lrdata — MuData for long-read single-cell transcriptomics

`lrdata` is a lightweight wrapper around `MuData` that adds the few data-structure
features long-read single-cell transcriptomics needs, while staying fully
compatible with the [scverse ecosystem](https://scverse.org/).

Each modality is a different **feature view of the same cells** — gene-,
transcript-, and junction-level counts — so `lrdata` enforces a shared cell axis
across modalities and gives the transcript annotation a first-class home.

`lrdata` adds exactly three structural features on top of `MuData`:

1. **Shared cell-axis enforcement** across modalities.
2. A first-class **`TranscriptCatalog`** slot (genes / transcripts / exons /
   junctions / events), stored outside `uns`.
3. Optional **cell-to-BAM provenance** via `obs[sample_col]` + `uns["bams"]`.

## Installation

1. Install the latest release of `lrdata` from Pypi:

```bash
pip install lrdata
```

2. Install the latest development version:

```bash
pip install git+https://github.com/jefferyUstc/lrdata.git@main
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


