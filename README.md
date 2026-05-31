# lrdata

`mudata.MuData`-based data container for long-read single-cell transcriptomics data.

`lrdata` adds exactly three structural features on top of `MuData` that long-read transcriptomics needs:

1. Shared cell-axis enforcement across modalities.
2. A first-class `TranscriptCatalog` slot for genes/transcripts/exons/
   junctions/events.
3. Optional cell-to-BAM provenance via `obs[sample_col]` + `uns["bams"]`.

## Install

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

# catalog is a structural object, not an analysis output:
ldata.catalog = ld.TranscriptCatalog.from_gtf("annotation.gtf")

ld.write_h5lr("sample_A.h5lr", ldata)
ldata2 = ld.read_h5lr("sample_A.h5lr")
```

## File format

`.h5lr` is a MuData-like HDF5 layout with an extra top-level `/catalog` group. Root `encoding-type = "lrdata"`.
