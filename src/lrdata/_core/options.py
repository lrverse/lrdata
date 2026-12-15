"""Scoped option helpers for internal ``MuData`` calls.

``mudata`` 0.3.x exposes ``mudata.set_options(pull_on_update=False)`` and warns
when the deprecated default is left active; ``mudata`` 0.4+ replaced it with
``mudata.settings.override(pull_on_update=False)``. ``lrdata`` scopes
``pull_on_update=False`` locally across both versions without mutating global
user settings.
"""

from __future__ import annotations

from contextlib import contextmanager

import mudata


@contextmanager
def _quiet_mudata():
    """Run a block with ``pull_on_update=False`` on both ``mudata`` 0.3.x and 0.4+."""
    if hasattr(mudata, "settings"):
        with mudata.settings.override(pull_on_update=False):
            yield
    else:
        with mudata.set_options(pull_on_update=False):
            yield
