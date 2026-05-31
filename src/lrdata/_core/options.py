"""Scoped option helpers for internal ``MuData`` calls.

``mudata`` 0.3.x emits a ``FutureWarning`` whenever its
``pull_on_update`` option is left at the deprecated default. ``lrdata``
prefers the 0.4 behavior (no implicit modality → global column pull)
because every internal call site already manages global annotations
explicitly. The helper below scopes the option locally so importing
``lrdata`` never mutates a user's global ``mudata`` settings.
"""

from __future__ import annotations

from contextlib import contextmanager

import mudata


@contextmanager
def _quiet_mudata():
    """Run a block with ``mudata.set_options(pull_on_update=False)``.

    Used internally around every ``MuData.__init__``/``update`` call we
    invoke.
    """
    with mudata.set_options(pull_on_update=False):
        yield
