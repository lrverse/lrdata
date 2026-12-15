"""Public API for the ``lrdata`` package."""

from __future__ import annotations

import inspect as _inspect

from scverse_misc import ExtensionNamespace
from scverse_misc import (
    make_register_namespace_decorator as _make_register_namespace_decorator,
)

from ._core.catalog import TranscriptCatalog, merge_catalogs
from ._core.concat import concat
from ._core.events import EVENT_TYPES
from ._core.io import read_catalog, read_h5lr, read_zarr, write_h5lr, write_zarr
from ._core.longdata import LongData
from ._core.splice_graph import BUBBLE_TYPES, SpliceGraph
from ._version import __version__


def _make_ns_decorator(cls: type, instance_name: str, decorator_name: str):
    params = _inspect.signature(_make_register_namespace_decorator).parameters
    if (
        "decorator_name" in params
        and params["decorator_name"].default is _inspect.Parameter.empty
    ):
        return _make_register_namespace_decorator(
            cls, instance_name, decorator_name, "numpy",
        )
    return _make_register_namespace_decorator(cls, instance_name)


register_lrdata_namespace = _make_ns_decorator(
    LongData, "ldata", "register_lrdata_namespace",
)
register_catalog_namespace = _make_ns_decorator(
    TranscriptCatalog, "cat", "register_catalog_namespace",
)

register_lrdata_namespace.__doc__ = """Register an accessor namespace on ``LongData``.

Parameters
----------
namespace
    Namespace name exposed as ``ldata.<namespace>``.

Returns
-------
Callable
    Class decorator for a ``LongData`` extension namespace.
"""

register_catalog_namespace.__doc__ = """Register an accessor namespace on ``TranscriptCatalog``.

Parameters
----------
namespace
    Namespace name exposed as ``cat.<namespace>``.

Returns
-------
Callable
    Class decorator for a ``TranscriptCatalog`` extension namespace.
"""

__all__ = [
    "BUBBLE_TYPES",
    "EVENT_TYPES",
    "ExtensionNamespace",
    "LongData",
    "SpliceGraph",
    "TranscriptCatalog",
    "__version__",
    "concat",
    "merge_catalogs",
    "read_catalog",
    "read_h5lr",
    "read_zarr",
    "register_catalog_namespace",
    "register_lrdata_namespace",
    "write_h5lr",
    "write_zarr",
]
