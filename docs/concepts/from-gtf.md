# From GTF to the catalog

![From a flat GTF to catalog tables](../_static/img/from-gtf.svg)

[`TranscriptCatalog.from_gtf`][lrdata.TranscriptCatalog] turns a flat GTF/GFF
into the linked tables of [the catalog](catalog.md). A GTF is line-oriented —
nine tab-separated columns, one *feature* per line — and the gene → transcript →
exon hierarchy is encoded only **implicitly**, by repeating `gene_id` and
`transcript_id` in the attributes column. `from_gtf` reshapes that into a
normalized, indexed, relational form.

```python
cat = ld.TranscriptCatalog.from_gtf("annotation.gtf.gz")   # .gtf / .gff / .gz
```

## What it reads

| in the file | → table |
|---|---|
| GTF `gene` row; GFF3 top-level `*gene` record (`gene`, `ncRNA_gene`, `pseudogene`, …) | `genes` |
| every id that `exon` rows name — `transcript_id` in GTF, `Parent` in GFF3 | `transcripts` |
| `exon` | `exons` |
| `CDS` | `cds` |
| `five_prime_utr` / `three_prime_utr` (also `five_prime_UTR` / `three_prime_UTR`, `5UTR` / `3UTR`) | `utr` |

The two formats are told apart row by row from the attribute syntax — GTF
`key "value"`, GFF3 `key=value` — and gzipped files are read transparently.

**A transcript is whatever exon rows point to**, not a list of feature
names:

- its fields come from its own record — the GTF `transcript` row, or the GFF3
  record carrying that `ID`, whatever SO term types it (`mRNA`, `lnc_RNA`,
  `pseudogenic_transcript`, `V_gene_segment`, …);
- a GTF transcript with no `transcript` row (GTF 2.2 defines none) is built
  from its exon rows;
- a GFF3 exon row may list **several parents** (`Parent=tx1,tx2`), as FlyBase
  does for shared exons; it counts for each of them, and so do CDS and UTR
  rows;
- a GFF3 transcript belongs to the gene its `Parent` chain leads to, so a
  `miRNA` under a `primary_transcript` gets the gene above both; a gene whose
  exons hang directly off it is its own transcript;
- records that no exon row names — `TF_binding_site`, `polyA_site`, an
  `mRNA` that has only CDS rows — are not transcripts.

GFF3 namespace prefixes (`gene:` / `transcript:`) are stripped, so ids match
their GTF spelling, and reading stops where the annotation ends (`##FASTA`,
or a line starting with `>`).

## What it adds, fixes, and ignores

**Adds (derived):** `junctions` and `tx2junctions` are computed from exon
adjacency — they are **not** features in the GTF. See
[Junctions & `tx2junctions`](junctions.md). `exon_number` is the exon's rank
along transcription (1 = the 5′-most exon, on either strand), derived from
the coordinates; the attribute of that name is not read, because GFF3 has
none and GTF writers disagree on whether it counts along the genome or along
the transcript.

**Fixes up, robustly:**

- a missing `gene` line → the gene is built from its transcripts, taking
  their `gene_name` / `gene_type` (or `gene_biotype`) when present;
- a gene line narrower than its transcripts (an extended annotation adding
  isoforms beyond it) → the gene is widened to span them, since a gene's
  extent is the window read walks fetch;
- `novel = transcript_id.startswith("BambuTx")` flags Bambu-discovered
  isoforms; `id_base` is the id up to its first `.` (the version-stripped
  Ensembl id); `support_level` is captured when present.

**Warns:**

- exon / CDS / UTR rows that belong to no transcript are dropped, with their
  number: rows whose parent no exon row names, and GFF3 rows without a
  `Parent`;
- records directly under a gene that have no exon rows are counted by
  feature type, so an `mRNA` left out for want of exons is visible next to
  the `TF_binding_site`s that were never transcripts;
- transcripts whose CDS rows overlap are named. That is either several CDSs
  on one transcript (alternative start codons, as in the GFF3
  specification's own example) or a ribosomal frameshift (RefSeq writes
  those as two CDS rows sharing a base); the rows are kept as the file gives
  them.

**Ignores:** feature types outside the table above, and attributes beyond
id / name / biotype / support-level. Junction `motif` and `canonical` are left
as placeholders (`"unknown"` / `False`) because deciding them needs a genome
**FASTA**, which a GTF cannot provide. Splicing `events` are not parsed — call
[`detect_events()`](events.md) for those.

**Fails loud:** malformed lines (wrong field count, non-integer coordinates)
raise with the offending `path:line`; a file without a single exon row that
belongs to a transcript, overlapping exons within a transcript, a transcript
on another chromosome or strand than its gene, a GFF3 row listing one parent
twice, a transcript under several genes, and missing required ids raise too —
a file that can't form a valid structure is rejected rather than silently
mis-parsed. (Out-of-order exon lines are *not* an error: exons are sorted by
`start` per transcript before junctions are derived.)

## Worked example

A three-exon transcript GTF produces:

```text
--- genes ---        chrom  start  end strand
G1                    chr1    100  600      +

--- transcripts ---  gene_id chrom  start  end strand  length    name
tx1                       G1  chr1    100  600      +     501  G1-201

--- exons ---        tx_id  exon_number chrom  start  end strand
                       tx1            1  chr1    100  200      +
                       tx1            2  chr1    300  400      +
                       tx1            3  chr1    500  600      +
```

(`length` is the genomic span `end − start + 1`, not the spliced mRNA length.)

## Next

- [The transcript catalog](catalog.md) — the object these tables form.
- [Coordinate conventions](coordinates.md) — GTF is 1-based inclusive, and so
  are the catalog tables.
- [Junctions & `tx2junctions`](junctions.md) — what gets derived.
