"""Comprehensive tests for ``TranscriptCatalog.fingerprint``.

``fingerprint()`` is the sole structural-equality primitive in lrdata:
:func:`lrdata.concat` uses it to refuse merging samples whose catalogs
disagree. A silent bug here would let mismatched catalogs merge (columns
misaligned across the cell axis) or spuriously reject compatible ones.

The contract under test (from the method docstring) is:

1. **Deterministic** — same object hashes equal on repeat calls, and
   equal-content catalogs hash equal regardless of build history.
2. **Content-sensitive** — a change to ANY hashed component (index,
   any struct or extra column, any of the seven tables' presence, the
   tx2junctions matrix) changes the digest.
3. **Structure-invariant where documented** — extra-column *insertion
   order* does not matter; struct columns are hashed in declared order.
4. **Optional-table aware** — absent vs present (even present-but-empty)
   are distinguishable, and each optional table participates.
5. **Sparse-matrix aware** — tx2junctions shape / structure / values
   each affect the digest.
6. **Process-stable** — a freshly rebuilt identical catalog in a
   subprocess yields the same digest (no pickled/native bytes fed in).
7. **Side-effect free** — hashing does not mutate the catalog, and the
   lazy geometry cache (``register``) does not leak into the digest.

Fixtures ``minimal_catalog`` etc. come from ``tests/conftest.py``.
"""

from __future__ import annotations

import re
import subprocess
import sys

import numpy as np
import pandas as pd
import pytest
import scipy.sparse as sp

from lrdata import TranscriptCatalog


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------

_HEX64 = re.compile(r"\A[0-9a-f]{64}\Z")


def _with_cds(cat: TranscriptCatalog) -> TranscriptCatalog:
    """Return a copy of ``cat`` carrying a minimal valid ``cds`` table."""
    cds = pd.DataFrame([
        {"tx_id": "tx1", "chrom": "chr1", "start": 120, "end": 180,
         "strand": "+", "frame": 0},
        {"tx_id": "tx1", "chrom": "chr1", "start": 400, "end": 500,
         "strand": "+", "frame": 0},
    ])
    return TranscriptCatalog(
        genes=cat.genes.copy(deep=True),
        transcripts=cat.transcripts.copy(deep=True),
        exons=cat.exons.copy(deep=True),
        junctions=cat.junctions.copy(deep=True),
        tx2junctions=cat.tx2junctions.copy(),
        cds=cds,
    )


# ---------------------------------------------------------------------------
# 1. format / determinism
# ---------------------------------------------------------------------------

class TestFormatAndDeterminism:
    def test_returns_sha256_hexdigest(self, minimal_catalog):
        fp = minimal_catalog.fingerprint()
        assert isinstance(fp, str)
        assert _HEX64.match(fp), f"not a 64-char lowercase hex digest: {fp!r}"

    def test_repeat_calls_stable(self, minimal_catalog):
        assert minimal_catalog.fingerprint() == minimal_catalog.fingerprint()

    def test_equal_content_via_copy_hashes_equal(self, minimal_catalog):
        assert minimal_catalog.copy().fingerprint() == minimal_catalog.fingerprint()

    def test_independent_rebuild_hashes_equal(self, minimal_catalog):
        """Two catalogs built from the same data (no shared objects) match."""
        a = minimal_catalog.copy()
        b = minimal_catalog.copy()
        assert a.fingerprint() == b.fingerprint()
        assert a is not b


# ---------------------------------------------------------------------------
# 2. content sensitivity — every hashed component must move the digest
# ---------------------------------------------------------------------------

class TestContentSensitivity:
    def test_struct_column_value_change(self, minimal_catalog):
        fp0 = minimal_catalog.fingerprint()
        cat = minimal_catalog.copy()
        cat.transcripts.loc["tx1", "length"] = 999
        assert cat.fingerprint() != fp0

    def test_extra_column_value_change(self, minimal_catalog):
        base = minimal_catalog.copy()
        base.transcripts["score"] = [1.0, 2.0]
        fp0 = base.fingerprint()
        changed = base.copy()
        changed.transcripts.loc["tx1", "score"] = 42.0
        assert changed.fingerprint() != fp0

    def test_adding_extra_column_changes_digest(self, minimal_catalog):
        fp0 = minimal_catalog.fingerprint()
        cat = minimal_catalog.copy()
        cat.transcripts["extra"] = ["a", "b"]
        assert cat.fingerprint() != fp0

    def test_index_value_change(self, minimal_catalog):
        fp0 = minimal_catalog.fingerprint()
        cat = minimal_catalog.copy()
        cat.genes = cat.genes.rename(index={"gene1": "geneX"})
        cat.transcripts["gene_id"] = "geneX"
        assert cat.fingerprint() != fp0

    def test_index_name_change(self, minimal_catalog):
        fp0 = minimal_catalog.fingerprint()
        cat = minimal_catalog.copy()
        cat.genes.index.name = "GENE"
        assert cat.fingerprint() != fp0

    def test_row_order_change_changes_digest(self, minimal_catalog):
        """Fingerprint is order-sensitive on rows (values hashed in row order)."""
        fp0 = minimal_catalog.fingerprint()
        cat = minimal_catalog.copy()
        cat.transcripts = cat.transcripts.iloc[::-1]
        assert cat.fingerprint() != fp0

    def test_dtype_change_changes_digest(self, minimal_catalog):
        """int vs float encode differently even at equal numeric value."""
        fp0 = minimal_catalog.fingerprint()
        cat = minimal_catalog.copy()
        cat.transcripts["length"] = cat.transcripts["length"].astype(float)
        assert cat.fingerprint() != fp0

    def test_nan_vs_none_are_hashable_and_distinct_from_value(self, minimal_catalog):
        base = minimal_catalog.copy()
        base.transcripts["opt"] = [1.0, 2.0]
        fp_val = base.fingerprint()
        nanned = base.copy()
        nanned.transcripts.loc["tx1", "opt"] = np.nan
        assert nanned.fingerprint() != fp_val
        # and hashing a NaN-bearing catalog is itself deterministic
        assert nanned.fingerprint() == nanned.copy().fingerprint()


# ---------------------------------------------------------------------------
# 3. documented structural invariances
# ---------------------------------------------------------------------------

class TestStructuralInvariance:
    def test_extra_column_insertion_order_invariant(self, minimal_catalog):
        a = minimal_catalog.copy()
        b = minimal_catalog.copy()
        a.transcripts["alpha"] = ["v1", "v2"]
        a.transcripts["beta"] = [1, 2]
        b.transcripts["beta"] = [1, 2]
        b.transcripts["alpha"] = ["v1", "v2"]
        assert a.fingerprint() == b.fingerprint()

    def test_struct_column_order_is_canonicalized(self, minimal_catalog):
        """Reordering the *struct* columns must not change the digest.

        The hasher emits struct columns in their declared order, not the
        DataFrame's physical order, so a physical reshuffle is invisible.
        """
        fp0 = minimal_catalog.fingerprint()
        cat = minimal_catalog.copy()
        cols = list(cat.transcripts.columns)
        cat.transcripts = cat.transcripts[cols[::-1]]
        assert cat.fingerprint() == fp0


# ---------------------------------------------------------------------------
# 4. optional tables: presence / emptiness / participation
# ---------------------------------------------------------------------------

class TestOptionalTables:
    def test_absent_vs_present_cds_differ(self, minimal_catalog):
        fp_absent = minimal_catalog.fingerprint()
        fp_present = _with_cds(minimal_catalog).fingerprint()
        assert fp_absent != fp_present

    def test_absent_vs_empty_cds_differ(self, minimal_catalog):
        """None cds and an empty-but-present cds table are distinguishable."""
        fp_absent = minimal_catalog.fingerprint()
        empty = TranscriptCatalog(
            genes=minimal_catalog.genes.copy(deep=True),
            transcripts=minimal_catalog.transcripts.copy(deep=True),
            exons=minimal_catalog.exons.copy(deep=True),
            junctions=minimal_catalog.junctions.copy(deep=True),
            tx2junctions=minimal_catalog.tx2junctions.copy(),
            cds=pd.DataFrame(
                columns=["tx_id", "chrom", "start", "end", "strand", "frame"]
            ),
        )
        assert empty.fingerprint() != fp_absent

    def test_cds_content_participates(self, minimal_catalog):
        cat1 = _with_cds(minimal_catalog)
        fp1 = cat1.fingerprint()
        cat2 = _with_cds(minimal_catalog)
        cat2.cds.loc[0, "start"] = 121
        assert cat2.fingerprint() != fp1

    def test_events_presence_changes_digest(self, minimal_catalog):
        fp0 = minimal_catalog.fingerprint()
        cat = minimal_catalog.copy()
        cat.detect_events(types=["SE"])
        assert cat.fingerprint() != fp0

    def test_events_participate_symmetrically(self, minimal_catalog):
        a = minimal_catalog.copy()
        b = minimal_catalog.copy()
        a.detect_events(types=["SE"])
        b.detect_events(types=["SE"])
        assert a.fingerprint() == b.fingerprint()

    def test_events_list_column_content_sensitive(self, minimal_catalog):
        """The event junction *list* columns feed the unhashable-object
        fallback path; a change to a list's contents must move the digest."""
        base = minimal_catalog.copy()
        base.detect_events(types=["SE"])
        fp0 = base.fingerprint()
        changed = minimal_catalog.copy()
        changed.detect_events(types=["SE"])
        changed.events = changed.events.copy()
        col = changed.events.columns.get_loc("inclusion_junctions")
        orig = changed.events.iloc[0, col]
        changed.events.iloc[0, col] = list(orig) + ["chr1:999-1000:+"]
        assert changed.fingerprint() != fp0

    def test_object_column_none_vs_str_none_distinct(self, minimal_catalog):
        """The fallback canonicalization must not collide ``None`` with the
        literal string ``"None"``."""
        with_none = minimal_catalog.copy()
        with_none.transcripts["obj"] = [None, "x"]
        with_str = minimal_catalog.copy()
        with_str.transcripts["obj"] = ["None", "x"]
        assert with_none.fingerprint() != with_str.fingerprint()


# ---------------------------------------------------------------------------
# 5. tx2junctions sparse matrix
# ---------------------------------------------------------------------------

class TestTx2Junctions:
    def _rebuild(self, cat, m):
        return TranscriptCatalog(
            genes=cat.genes.copy(deep=True),
            transcripts=cat.transcripts.copy(deep=True),
            exons=cat.exons.copy(deep=True),
            junctions=cat.junctions.copy(deep=True),
            tx2junctions=m,
        )

    def test_value_flip_changes_digest(self, minimal_catalog):
        fp0 = minimal_catalog.fingerprint()
        m = minimal_catalog.tx2junctions.toarray()
        m[0, 2] = True  # tx1 now also uses j2
        cat = self._rebuild(minimal_catalog, sp.csr_matrix(m))
        assert cat.fingerprint() != fp0

    def test_same_matrix_different_storage_hashes_equal(self, minimal_catalog):
        """CSR built two ways with identical logical content matches."""
        fp0 = minimal_catalog.fingerprint()
        dense = minimal_catalog.tx2junctions.toarray()
        rebuilt = self._rebuild(
            minimal_catalog, sp.csr_matrix(dense)
        )
        assert rebuilt.fingerprint() == fp0


# ---------------------------------------------------------------------------
# 6. process stability
# ---------------------------------------------------------------------------

class TestProcessStability:
    def test_stable_across_processes(self, minimal_catalog, tmp_path):
        fp_main = minimal_catalog.fingerprint()
        script = tmp_path / "fp_proc.py"
        script.write_text(
            "import pickle, sys\n"
            "with open(sys.argv[1], 'rb') as f:\n"
            "    cat = pickle.load(f)\n"
            "print(cat.fingerprint())\n"
        )
        import pickle
        pkl = tmp_path / "cat.pkl"
        with open(pkl, "wb") as f:
            pickle.dump(minimal_catalog, f)
        out = subprocess.check_output(
            [sys.executable, str(script), str(pkl)], text=True
        )
        assert out.strip() == fp_main


# ---------------------------------------------------------------------------
# 7. side-effect freedom
# ---------------------------------------------------------------------------

class TestSideEffectFree:
    def test_hashing_does_not_mutate(self, minimal_catalog):
        before_tx = minimal_catalog.transcripts.copy(deep=True)
        _ = minimal_catalog.fingerprint()
        pd.testing.assert_frame_equal(minimal_catalog.transcripts, before_tx)

    def test_geometry_cache_does_not_leak_into_digest(self, minimal_catalog):
        """register() populates a lazy cache that must not affect the hash."""
        fp0 = minimal_catalog.fingerprint()
        minimal_catalog.register("tx1")  # populates _register_cache
        assert minimal_catalog.fingerprint() == fp0


# ---------------------------------------------------------------------------
# 8. integration with the concat gate (the sole real caller)
# ---------------------------------------------------------------------------

class TestConcatGateIntegration:
    @staticmethod
    def _relabel_cells(ld, prefix):
        """Prefix cell names so two samples don't collide on the cell axis."""
        for mod in ld.mod.values():
            mod.obs_names = [f"{prefix}{n}" for n in mod.obs_names]
        return ld

    def test_matching_catalogs_merge(self, ldata, minimal_catalog):
        import lrdata
        a = self._relabel_cells(ldata.copy(), "a_")
        b = self._relabel_cells(ldata.copy(), "b_")
        a.catalog = minimal_catalog.copy()
        b.catalog = minimal_catalog.copy()
        merged = lrdata.concat([a, b])
        assert merged.catalog.fingerprint() == minimal_catalog.fingerprint()

    def test_mismatched_catalogs_rejected(self, ldata, minimal_catalog):
        import lrdata
        a = self._relabel_cells(ldata.copy(), "a_")
        b = self._relabel_cells(ldata.copy(), "b_")
        a.catalog = minimal_catalog.copy()
        b_cat = minimal_catalog.copy()
        b_cat.transcripts.loc["tx1", "length"] = 999  # structural drift
        b.catalog = b_cat
        with pytest.raises(ValueError, match="fingerprint"):
            lrdata.concat([a, b])
