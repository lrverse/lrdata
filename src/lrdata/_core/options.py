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

    Applied at the only two points that reach MuData's option —
    :meth:`LongData.__init__` and :meth:`LongData.update` — so callers
    never have to know the option exists. Anything that mutates a
    container ends in one of those two, which is what makes the
    preference above hold for user code as well as for ours.
    """
    with mudata.set_options(pull_on_update=False):
        yield
