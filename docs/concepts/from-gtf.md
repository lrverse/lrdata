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

| feature line | → table |
|---|---|
| any top-level `*gene` (`gene`, `ncRNA_gene`, `pseudogene`, …) | `genes` |
| `transcript` / `mRNA` — and, in GFF3, any other `ID` + `Parent` child of a gene (`lnc_RNA`, `miRNA`, `pseudogenic_transcript`, …) | `transcripts` |
| `exon` | `exons` |
| `CDS` | `cds` |
| `five_prime_utr` / `three_prime_utr` (also `five_prime_UTR` / `three_prime_UTR`, `5UTR` / `3UTR`) | `utr` |

Gene- and transcript-level records are recognised **structurally** rather
than by an SO-term whitelist — matching literal names would silently drop
every non-coding transcript. GFF3 namespace prefixes (`gene:` /
`transcript:`) are stripped, so ids match their GTF spelling. Both
attribute syntaxes are supported — GTF `key "value"` and GFF3
`key=value` — and gzipped files are read transparently.

## What it adds, fixes, and ignores

**Adds (derived):** `junctions` and `tx2junctions` are computed from exon
adjacency — they are **not** features in the GTF. See
[Junctions & `tx2junctions`](junctions.md).

**Fixes up, robustly:**

- a missing `gene` line → the gene is built from its transcripts, taking
  their `gene_name` / `gene_type` (or `gene_biotype`) when present;
- a gene line narrower than its transcripts (an extended annotation adding
  isoforms beyond it) → the gene is widened to span them, since a gene's
  extent is the window read walks fetch;
- a missing `exon_number` → exons are auto-numbered in file order;
- `novel = transcript_id.startswith("BambuTx")` flags Bambu-discovered
  isoforms; `id_base` is the id up to its first `.` (the version-stripped
  Ensembl id); `support_level` is captured when present.

**Ignores:** feature types outside the table above, and attributes beyond
id / name / biotype / support-level. Transcript-level lines are required:
exon/CDS/UTR rows whose parent never resolves to one are dropped with a
warning stating how many (a file with no transcript lines at all raises).
Junction `motif` and `canonical` are left
as placeholders (`"unknown"` / `False`) because deciding them needs a genome
**FASTA**, which a GTF cannot provide. Splicing `events` are not parsed — call
[`detect_events()`](events.md) for those.

**Fails loud:** malformed lines (wrong field count, non-integer coordinates)
raise with the offending `path:line`; overlapping exons within a transcript,
a transcript on another chromosome or strand than its gene, and missing
required ids raise too — a GTF that can't form a valid structure is rejected
rather than silently mis-parsed. (Out-of-order exon lines are *not* an error:
exons are sorted by `start` per transcript before junctions are derived.)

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
