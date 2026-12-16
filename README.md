[![PyPI](https://img.shields.io/pypi/v/lrdata-python.svg)](https://pypi.org/project/lrdata-python/)
[![Tests](https://github.com/lrverse/lrdata/actions/workflows/tests.yml/badge.svg)](https://github.com/lrverse/lrdata/actions/workflows/tests.yml)
[![Docs](https://readthedocs.org/projects/lrdata/badge/?version=latest)](https://lrdata.readthedocs.io/)
[![License](https://img.shields.io/badge/license-MIT-blue.svg)](https://github.com/lrverse/lrdata/blob/main/LICENSE)
[![Python](https://img.shields.io/badge/python-3.11%2B-blue.svg)](https://github.com/lrverse/lrdata/blob/main/pyproject.toml)

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/lrverse/lrdata/main/docs/_static/img/lrdata_logo_dark.svg">
  <img src="https://raw.githubusercontent.com/lrverse/lrdata/main/docs/_static/img/lrdata_logo.svg" align="right" width="280" alt="lrdata logo">
</picture>

# lrdata — MuData for long-read single-cell transcriptomics

`lrdata` provides `LongData`, a `mudata.MuData` subclass for long-read
single-cell transcriptomics. It keeps every MuData slot and method and adds
three things:

1. **Shared cell-axis enforcement** — every modality (gene, transcript,
   junction, … counts) holds the same cells in the same order.
2. A first-class **`TranscriptCatalog`** slot (genes / transcripts / exons /
   junctions / events), stored outside `uns`.
3. Optional **cell-to-BAM provenance** via `obs[sample_col]` + `uns["bams"]`.

## Installation

Requires Python ≥ 3.11. Install from PyPI:

```bash
pip install lrdata-python
```

Or install the latest development version from GitHub:

```bash
pip install git+https://github.com/lrverse/lrdata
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

## Documentation

Full concept guides and API reference are available at [lrdata.readthedocs.io](https://lrdata.readthedocs.io/).
