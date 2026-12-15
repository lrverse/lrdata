"""Tests for ``lrdata._core.options``: ``LongData`` runs under its own ``pull_on_update=False``."""

from __future__ import annotations

import types
import warnings
from contextlib import contextmanager

import mudata

from lrdata import LongData
from lrdata._core.options import _quiet_mudata


def test_construction_and_update_do_not_warn(gene_adata, transcript_adata):
    with warnings.catch_warnings():
        warnings.simplefilter("error", FutureWarning)
        ldata = LongData({"gene": gene_adata, "transcript": transcript_adata})
        ldata.update()


def test_a_global_pull_on_update_neither_applies_nor_changes(gene_adata, transcript_adata):
    gene_adata.obs["qc"] = 1.0
    ctx = (
        mudata.settings.override(pull_on_update=True)
        if hasattr(mudata, "settings")
        else mudata.set_options(pull_on_update=True)
    )
    with ctx:
        ldata = LongData({"gene": gene_adata, "transcript": transcript_adata})
        ldata.update()
        assert "gene:qc" not in ldata.obs.columns
        assert "gene:qc" in mudata.MuData({"gene": gene_adata}).obs.columns


def test_quiet_mudata_supports_mudata_04_settings_override(monkeypatch):
    seen = []

    @contextmanager
    def fake_override(**kwargs):
        seen.append(kwargs)
        yield

    monkeypatch.setattr(mudata, "settings", types.SimpleNamespace(override=fake_override), raising=False)
    with _quiet_mudata():
        pass
    assert seen == [{"pull_on_update": False}]
