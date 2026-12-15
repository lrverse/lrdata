# From GTF to the catalog

![From a flat GTF to catalog tables](../_static/img/from-gtf.svg)

[`TranscriptCatalog.from_gtf`][lrdata.TranscriptCatalog] reshapes a flat
GTF or GFF3 file (plain or `.gz`) into the linked tables of
[the catalog](catalog.md).

```python
cat = ld.TranscriptCatalog.from_gtf("annotation.gtf.gz")
```

## Feature mapping

| input feature | target table |
|---|---|
| GTF `gene`; GFF3 top-level `*gene` (`gene`, `ncRNA_gene`, `pseudogene`, …) | `genes` |
| any ID referenced by `exon` rows (`transcript_id` in GTF, `Parent` in GFF3) | `transcripts` |
| `exon` | `exons` |
| `CDS` | `cds` |
| `five_prime_utr` / `three_prime_utr` (`five_prime_UTR` / `three_prime_UTR`, `5UTR` / `3UTR`) | `utr` |

Format is detected per row from attribute syntax (`key "value"` for GTF,
`key=value` for GFF3). Parsing stops at `##FASTA` or any line starting with `>`.

**Transcripts are defined by `exon` ownership**, not by a hardcoded feature-type
list:

- metadata comes from the matching GTF `transcript` row or GFF3 `ID` record
  (any SO type: `mRNA`, `lnc_RNA`, `pseudogenic_transcript`, …); GTF transcripts
  without a `transcript` row are synthesized from their exons;
- multi-parent GFF3 child rows (`Parent=tx1,tx2`) apply to every listed parent;
- GFF3 transcripts resolve their gene by walking `Parent` links (a gene whose
  exons hang directly off it acts as its own transcript);
- records with no exons (`TF_binding_site`, `polyA_site`, CDS-only `mRNA`) are
  not added to `transcripts`.

Known GFF3 namespace prefixes (`gene:`, `transcript:`, `mRNA:`, `CDS:`,
`exon:`, `protein:`, `pseudogene:`, `ncRNA:`, `lnc_rna:`, case-insensitive) are
stripped and percent-encoded attribute values are unescaped, while coordinate
and FlyBase IDs are left intact.

## Derived fields, fix-ups, warnings & errors

- **Derived:** `junctions` and `tx2junctions` from exon adjacency;
  `exon_number` (1 = 5′-most exon on either strand) from sorted exon
  coordinates; `transcripts.length` as **spliced exonic length**
  (`sum(end − start + 1)`).
- **Fixed up:** missing `gene` rows are synthesized from their transcripts;
  gene spans narrower than their transcripts are widened to cover them;
  `transcript_support_level` populates `support_level` when present.
- **Ignored:** other feature types and attributes outside id / name / biotype /
  support-level. Sequence-dependent annotations (e.g. splice motifs) attach
  downstream via `annotate_junctions(...)`; events come from
  [`detect_events()`](events.md).
- **Warns:** dropped exon / CDS / UTR rows with no valid parent transcript;
  exonless direct children of genes (counted by feature type); overlapping CDS
  rows within a transcript (kept as written, e.g. frameshifts or alternative
  starts).
- **Raises `ValueError`:** malformed lines (≠ 9 fields, non-integer or
  `start < 1` / `start > end` coordinates, with `path:line`); conflicting
  duplicate gene/transcript loci; zero valid exon rows; overlapping or touching
  exons within a transcript; children off their parent's chromosome or strand;
  duplicate GFF3 parent on one row; a transcript under multiple genes; missing
  required IDs. (Unsorted exon lines are valid and sorted per transcript.)

## Worked example

A three-exon transcript yields:

```text
--- genes ---        chrom  start  end strand
G1                    chr1    100  600      +

--- transcripts ---  gene_id chrom  start  end strand  length    name
tx1                       G1  chr1    100  600      +     303  G1-201

--- exons ---        tx_id  exon_number chrom  start  end strand
                       tx1            1  chr1    100  200      +
                       tx1            2  chr1    300  400      +
                       tx1            3  chr1    500  600      +
```

(`length` is spliced exonic length `101 + 101 + 101 = 303`; genomic span is
`600 − 100 + 1 = 501`.)

## Next

- [The transcript catalog](catalog.md) — table schema and accessors.
- [Coordinate conventions](coordinates.md) — 1-based inclusive rules.
- [Junctions & `tx2junctions`](junctions.md) — derived introns.
