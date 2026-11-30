"""Tests for ``lrdata._core.options``: ``LongData`` runs under its own ``pull_on_update=False``."""

from __future__ import annotations

import warnings

import mudata

from lrdata import LongData


def test_construction_and_update_do_not_warn(gene_adata, transcript_adata):
    with warnings.catch_warnings():
        warnings.simplefilter("error", FutureWarning)
        ldata = LongData({"gene": gene_adata, "transcript": transcript_adata})
        ldata.update()


def test_a_global_pull_on_update_neither_applies_nor_changes(gene_adata, transcript_adata):
    gene_adata.obs["qc"] = 1.0
    with mudata.set_options(pull_on_update=True):
        ldata = LongData({"gene": gene_adata, "transcript": transcript_adata})
        ldata.update()
        assert "gene:qc" not in ldata.obs.columns
        assert "gene:qc" in mudata.MuData({"gene": gene_adata}).obs.columns
