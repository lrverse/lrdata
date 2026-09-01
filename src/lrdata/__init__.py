"""Public API for the ``lrdata`` package."""

from __future__ import annotations

from scverse_misc import make_register_namespace_decorator

from ._core.catalog import TranscriptCatalog, merge_catalogs
from ._core.concat import concat
from ._core.events import EVENT_TYPES
from ._core.io import read_h5lr, read_zarr, write_h5lr, write_zarr
from ._core.longdata import LongData
from ._version import __version__

register_lrdata_namespace = make_register_namespace_decorator(
    LongData,
    "ldata",
    "register_lrdata_namespace",
    "numpy",
)
register_catalog_namespace = make_register_namespace_decorator(
    TranscriptCatalog,
    "cat",
    "register_catalog_namespace",
    "numpy",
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
    "LongData",
    "TranscriptCatalog",
    "EVENT_TYPES",
    "merge_catalogs",
    "concat",
    "read_h5lr",
    "write_h5lr",
    "read_zarr",
    "write_zarr",
    "register_lrdata_namespace",
    "register_catalog_namespace",
    "__version__",
]
