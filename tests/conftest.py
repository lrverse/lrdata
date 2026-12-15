"""Shared fixtures for the lrdata test suite."""

from __future__ import annotations

import textwrap

import numpy as np
import pandas as pd
import pytest
import scipy.sparse as sp
from anndata import AnnData

from lrdata import LongData, TranscriptCatalog


@pytest.fixture
def cell_names():
    return [f"c{i}" for i in range(6)]


@pytest.fixture
def gene_adata(cell_names):
    return AnnData(
        X=sp.csr_matrix(np.eye(len(cell_names), 4)),
        obs=pd.DataFrame(index=cell_names),
        var=pd.DataFrame(index=[f"g{j}" for j in range(4)]),
    )


@pytest.fixture
def transcript_adata(cell_names):
    return AnnData(
        X=sp.csr_matrix(np.eye(len(cell_names), 5)),
        obs=pd.DataFrame(index=cell_names),
        var=pd.DataFrame(index=[f"t{j}" for j in range(5)]),
    )


@pytest.fixture
def junction_adata(cell_names):
    return AnnData(
        X=sp.csr_matrix(np.ones((len(cell_names), 2))),
        obs=pd.DataFrame(index=cell_names),
        var=pd.DataFrame(index=[f"j{j}" for j in range(2)]),
    )


@pytest.fixture
def ldata(gene_adata, transcript_adata):
    return LongData({"gene": gene_adata, "transcript": transcript_adata})


@pytest.fixture
def minimal_catalog():
    """Catalog with 1 gene, 2 transcripts (single SE configuration)."""
    genes = pd.DataFrame(
        [{
            "chrom": "chr1", "start": 100, "end": 800,
            "strand": "+", "biotype": "", "name": "G1",
        }],
        index=pd.Index(["gene1"], name="gene_id"),
    )
    transcripts = pd.DataFrame(
        [
            {
                "gene_id": "gene1", "chrom": "chr1", "start": 100, "end": 800,
                "strand": "+", "biotype": "", "length": 303, "name": "",
                "support_level": "",
            },
            {
                "gene_id": "gene1", "chrom": "chr1", "start": 100, "end": 800,
                "strand": "+", "biotype": "", "length": 202, "name": "",
                "support_level": "",
            },
        ],
        index=pd.Index(["tx1", "tx2"], name="tx_id"),
    )
    # tx1: exon1 [100-200], exon2 [400-500], exon3 [700-800] — SE include
    # tx2: exon1 [100-200], exon3 [700-800] — SE exclude
    exons = pd.DataFrame([
        {"tx_id": "tx1", "exon_number": 1, "chrom": "chr1",
         "start": 100, "end": 200, "strand": "+"},
        {"tx_id": "tx1", "exon_number": 2, "chrom": "chr1",
         "start": 400, "end": 500, "strand": "+"},
        {"tx_id": "tx1", "exon_number": 3, "chrom": "chr1",
         "start": 700, "end": 800, "strand": "+"},
        {"tx_id": "tx2", "exon_number": 1, "chrom": "chr1",
         "start": 100, "end": 200, "strand": "+"},
        {"tx_id": "tx2", "exon_number": 2, "chrom": "chr1",
         "start": 700, "end": 800, "strand": "+"},
    ])
    # Junctions: tx1 has [201-399] and [501-699]; tx2 has [201-699]
    j_data = [
        {"chrom": "chr1", "start": 201, "end": 399, "strand": "+",
         "gene_id": "gene1", "gene_ids_all": ("gene1",),
         "donor_site": 201, "acceptor_site": 399},
        {"chrom": "chr1", "start": 501, "end": 699, "strand": "+",
         "gene_id": "gene1", "gene_ids_all": ("gene1",),
         "donor_site": 501, "acceptor_site": 699},
        {"chrom": "chr1", "start": 201, "end": 699, "strand": "+",
         "gene_id": "gene1", "gene_ids_all": ("gene1",),
         "donor_site": 201, "acceptor_site": 699},
    ]
    junctions = pd.DataFrame(
        j_data,
        index=pd.Index(
            ["chr1:201-399:+", "chr1:501-699:+", "chr1:201-699:+"],
            name="junction_id",
        ),
    )
    junctions["donor_site"] = junctions["donor_site"].astype("Int64")
    junctions["acceptor_site"] = junctions["acceptor_site"].astype("Int64")
    # tx1 uses j0 + j1; tx2 uses j2.
    tx2junctions = sp.csr_matrix(
        np.array([
            [True, True, False],
            [False, False, True],
        ])
    )
    return TranscriptCatalog(
        genes=genes,
        transcripts=transcripts,
        exons=exons,
        junctions=junctions,
        tx2junctions=tx2junctions,
    )


@pytest.fixture
def make_catalog():
    """Factory for small single-gene catalogs used by merge/concat tests.

    ``tx``    : ``{tx_id: (start, end)}`` (one exon each, gene ``g1``);
    ``junc``  : ``{junction_id: (start, end)}``;
    ``links`` : ``{tx_id: [junction_id, ...]}``.
    """
    def _build(tx, junc=None, links=None, *, gene_id="g1", gene_span=(1, 10000)):
        junc = junc or {}
        links = links or {}
        genes = pd.DataFrame(
            [{"chrom": "chr1", "start": gene_span[0], "end": gene_span[1], "strand": "+",
              "biotype": "", "name": gene_id.upper()}],
            index=pd.Index([gene_id], name="gene_id"),
        )
        transcripts = pd.DataFrame(
            [{"gene_id": gene_id, "chrom": "chr1", "start": s, "end": e,
              "strand": "+", "biotype": "", "length": e - s + 1, "name": "",
              "support_level": ""}
             for s, e in tx.values()],
            index=pd.Index(list(tx), name="tx_id"),
        )
        exons = pd.DataFrame(
            [{"tx_id": t, "exon_number": 1, "chrom": "chr1",
              "start": s, "end": e, "strand": "+"}
             for t, (s, e) in tx.items()]
        )
        if junc:
            junctions = pd.DataFrame(
                [{"chrom": "chr1", "start": s, "end": e, "strand": "+",
                  "gene_id": gene_id, "gene_ids_all": (gene_id,),
                  "donor_site": s, "acceptor_site": e}
                 for s, e in junc.values()],
                index=pd.Index(list(junc), name="junction_id"),
            )
            junctions["donor_site"] = junctions["donor_site"].astype("Int64")
            junctions["acceptor_site"] = junctions["acceptor_site"].astype("Int64")
        else:
            junctions = pd.DataFrame(
                {
                    "chrom": pd.Series([], dtype="object"),
                    "start": pd.Series([], dtype="int64"),
                    "end": pd.Series([], dtype="int64"),
                    "strand": pd.Series([], dtype="object"),
                    "gene_id": pd.Series([], dtype="object"),
                    "gene_ids_all": pd.Series([], dtype="object"),
                    "donor_site": pd.Series([], dtype="Int64"),
                    "acceptor_site": pd.Series([], dtype="Int64"),
                },
                index=pd.Index([], dtype="object", name="junction_id"),
            )
        jpos = {j: i for i, j in enumerate(junc)}
        rows, cols = [], []
        for i, t in enumerate(tx):
            for j in links.get(t, []):
                rows.append(i)
                cols.append(jpos[j])
        m = sp.csr_matrix(
            (np.ones(len(rows), bool), (rows, cols)),
            shape=(len(tx), len(junc)),
        )
        return TranscriptCatalog(
            genes=genes, transcripts=transcripts, exons=exons,
            junctions=junctions, tx2junctions=m,
        )

    return _build


@pytest.fixture
def assert_catalogs_equal():
    """Table-by-table catalog equality, strict on dtype and row order."""
    def _check(a, b):
        pd.testing.assert_frame_equal(a.genes, b.genes)
        pd.testing.assert_frame_equal(a.transcripts, b.transcripts)
        pd.testing.assert_frame_equal(a.exons, b.exons)
        pd.testing.assert_frame_equal(a.junctions, b.junctions)
        assert a.tx2junctions.shape == b.tx2junctions.shape
        assert (a.tx2junctions != b.tx2junctions).nnz == 0
        for attr in ("cds", "utr", "events"):
            x, y = getattr(a, attr), getattr(b, attr)
            assert (x is None) == (y is None)
            if x is not None:
                pd.testing.assert_frame_equal(x, y)

    return _check


@pytest.fixture
def gtf_file(tmp_path):
    """Write (dedented) GTF / GFF3 text to a file and return its path."""
    def _write(text, name="test.gtf"):
        path = tmp_path / name
        path.write_text(textwrap.dedent(text))
        return path

    return _write


@pytest.fixture
def gene_catalog(gtf_file):
    """Catalog of one gene ``G`` built through a GTF from exon lists.

    ``txs`` is ``{tx_id: [(start, end), ...]}`` in 1-based inclusive
    coordinates; the file carries no gene line, so the gene is built from
    its transcripts.
    """
    def _build(txs, *, strand="+", chrom="chr1"):
        lines = []
        for tx, exons in txs.items():
            attrs = f'gene_id "G"; transcript_id "{tx}";'
            lo, hi = min(s for s, _ in exons), max(e for _, e in exons)
            lines.append(f"{chrom}\tt\ttranscript\t{lo}\t{hi}\t.\t{strand}\t.\t{attrs}")
            lines += [f"{chrom}\tt\texon\t{s}\t{e}\t.\t{strand}\t.\t{attrs}" for s, e in exons]
        return TranscriptCatalog.from_gtf(gtf_file("\n".join(lines) + "\n"))

    return _build
