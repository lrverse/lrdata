"""Tests for ``lrdata/__init__.py``: public exports and extension namespaces."""

from __future__ import annotations

import subprocess
import sys

import pytest

import lrdata
from lrdata import (
    BUBBLE_TYPES,
    EVENT_TYPES,
    ExtensionNamespace,
    LongData,
    SpliceGraph,
    TranscriptCatalog,
    read_catalog,
    register_catalog_namespace,
    register_lrdata_namespace,
)

_NAME = "lrdata_test_namespace"


@pytest.fixture
def unregister():
    yield
    for cls in (LongData, TranscriptCatalog):
        if _NAME in vars(cls):
            delattr(cls, _NAME)


def test_public_exports_and_clean_import():
    assert set(lrdata.__all__) >= {
        "LongData", "TranscriptCatalog", "SpliceGraph", "BUBBLE_TYPES",
        "EVENT_TYPES", "ExtensionNamespace", "read_catalog",
    }
    assert isinstance(EVENT_TYPES, tuple)
    assert isinstance(BUBBLE_TYPES, dict)
    assert callable(read_catalog)
    assert ExtensionNamespace is not None
    assert SpliceGraph is not None
    assert "make_register_namespace_decorator" not in dir(lrdata)

    proc = subprocess.run(
        [sys.executable, "-W", "error::DeprecationWarning", "-c", "import lrdata"],
        capture_output=True, text=True, check=False,
    )
    assert proc.returncode == 0, proc.stderr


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
