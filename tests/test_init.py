"""Tests for ``lrdata/__init__.py``: the extension-namespace decorators."""

from __future__ import annotations

import pytest

from lrdata import LongData, TranscriptCatalog, register_catalog_namespace, register_lrdata_namespace

_NAME = "lrdata_test_namespace"


@pytest.fixture
def unregister():
    yield
    for cls in (LongData, TranscriptCatalog):
        if _NAME in vars(cls):
            delattr(cls, _NAME)


def test_lrdata_namespace_is_a_cached_accessor(unregister, ldata):
    @register_lrdata_namespace(_NAME)
    class Namespace:
        def __init__(self, ldata: LongData):
            self.ldata = ldata

    ns = getattr(ldata, _NAME)
    assert ns.ldata is ldata
    assert getattr(ldata, _NAME) is ns
    assert getattr(ldata[:2], _NAME).ldata.n_obs == 2


def test_catalog_namespace_is_a_cached_accessor(unregister, minimal_catalog):
    @register_catalog_namespace(_NAME)
    class Namespace:
        def __init__(self, cat: TranscriptCatalog):
            self.cat = cat

    ns = getattr(minimal_catalog, _NAME)
    assert ns.cat is minimal_catalog
    assert getattr(minimal_catalog, _NAME) is ns
