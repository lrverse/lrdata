"""The :class:`LongData` container.

A small :class:`mudata.MuData` subclass that adds exactly three
data-structure features long-read transcriptomics needs:

1. Shared cell-axis enforcement across modalities.
2. A first-class :class:`TranscriptCatalog` slot (outside ``uns``).
3. Optional cell-to-BAM provenance via ``obs[sample_col]`` and
   ``uns["bams"]``.

Everything else belongs to scLR: analysis, plotting, BAM reading,
normalization, and statistical tests. This class never reads a BAM file.
"""

from __future__ import annotations

import os
from collections.abc import Iterable, Mapping
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from anndata import AnnData
from mudata import MuData
from mudata._core.mudata import ModDict

from .catalog import TranscriptCatalog
from .options import _quiet_mudata

_REQUIRED_BAM_COLUMNS: tuple[str, ...] = ("sample_col", "sample_name", "path")

_CATALOG_TABLE_FOR_MOD: dict[str, str] = {
    "gene": "genes",
    "transcript": "transcripts",
    "junction": "junctions",
}


def _assert_modalities_aligned(
    mod: Mapping[str, AnnData], *, context: str, hint: str = "",
) -> None:
    """Raise unless every modality carries the same cells in the same order.

    The single implementation of the shared-cell invariant. ``LongData``
    pairs cells across modalities **by row position**, which ``MuData``
    itself does not require — MuData records an ``obsmap`` instead. The
    invariant is what lets that lookup be skipped, so it has to be
    checked wherever it could have been broken rather than assumed.
    """
    items = [(k, v) for k, v in mod.items() if isinstance(v, AnnData)]
    if len(items) < 2:
        return
    ref_name, ref_ad = items[0]
    ref = ref_ad.obs_names
    for name, ad in items[1:]:
        if ad.obs_names.equals(ref):
            continue
        ref_set, cur_set = set(ref), set(ad.obs_names)
        if ref_set != cur_set:
            only_ref = sorted(ref_set - cur_set)
            only_cur = sorted(cur_set - ref_set)
            raise ValueError(
                f"{context}: modality {name!r} obs_names disagree with "
                f"{ref_name!r} — {len(only_ref)} only in {ref_name} "
                f"(e.g. {only_ref[:3]!r}), {len(only_cur)} only in {name} "
                f"(e.g. {only_cur[:3]!r}). LongData requires shared cells "
                f"across modalities.{hint}"
            )
        first = next(
            i for i, (a, b) in enumerate(zip(ref, ad.obs_names)) if a != b
        )
        raise ValueError(
            f"{context}: modality {name!r} holds the same cells as "
            f"{ref_name!r} but in a different order (first difference at "
            f"row {first}: {ref[first]!r} vs {ad.obs_names[first]!r}). "
            f"LongData pairs cells across modalities by position, so the "
            f"order has to match.{hint}"
        )


class AlignedModDict(ModDict):
    """Modality mapping that enforces ``LongData`` shared-cell invariants.

    Assignments validate cell alignment against the existing modalities,
    reorder when only the order differs, and refresh MuData's global
    indices once under ``pull_on_update=False``.
    """

    def __init__(self, owner: "LongData") -> None:
        super().__init__()
        object.__setattr__(self, "_owner", owner)

    def __setitem__(self, key: str, value: Any) -> None:
        if not isinstance(value, AnnData):
            raise TypeError(
                f"LongData modality value must be AnnData, got "
                f"{type(value).__name__}."
            )
        existing = {k: v for k, v in dict.items(self) if k != key}
        if existing:
            # The incoming value is reordered to match an existing modality,
            # so that modality has to be trustworthy. Picking one out of a
            # set that already disagrees would drag a correct assignment
            # into a stale order — silently, and with the choice decided by
            # dictionary order.
            _assert_modalities_aligned(
                existing,
                context=f"cannot assign modality {key!r}",
                hint=" Repair the container before assigning into it.",
            )
            ref_name, ref_ad = next(iter(existing.items()))
            ref = list(ref_ad.obs_names)
            ref_set = set(ref)
            cur_set = set(value.obs_names)
            if cur_set != ref_set:
                only_in_ref = ref_set - cur_set
                only_in_cur = cur_set - ref_set
                raise ValueError(
                    f"Modality {key!r} obs_names disagree with existing "
                    f"modality {ref_name!r}: {len(only_in_ref)} only in "
                    f"{ref_name}, {len(only_in_cur)} only in {key}. "
                    f"Fix upstream barcodes before assignment."
                )
            if list(value.obs_names) != ref:
                value = value[ref].copy()
        dict.__setitem__(self, key, value)
        owner = object.__getattribute__(self, "_owner")
        owner.update()


class LongData(MuData):
    """``MuData`` subclass for long-read single-cell transcriptomics.

    Parameters
    ----------
    data
        ``Mapping[str, AnnData]`` to construct from a modality dict,
        ``MuData`` / ``LongData`` to promote / view, or ``None`` for
        an empty container.
    catalog
        Optional :class:`TranscriptCatalog`. Stored on a top-level
        ``_catalog`` slot, not inside ``uns``. When promoting a
        ``MuData`` / ``LongData``, the source's catalog is preserved
        (all global annotations are) unless this argument overrides it.
    bam_path
        Optional BAM file path. When provided, populates
        ``obs[sample_col]`` for every cell with ``sample_name`` and
        adds a row to ``uns["bams"]``.
    sample_name
        Sample identifier for BAM provenance. Defaults to the BAM
        basename without its final extension when ``bam_path`` is
        provided.
    sample_col
        Column name on ``obs`` and on ``uns["bams"]`` for the
        sample-name mapping. Default ``"sample_name"``.
    as_view
        Internal: ``True`` only from :meth:`__getitem__` to construct
        sliced views.
    index
        Internal: slice index passed through to ``MuData._init_as_view``.
    **kwargs
        Forwarded to ``MuData.__init__`` for the ``_init_from_dict_``
        reconstruction path used by ``mudata.concat`` and direct I/O.

    Raises
    ------
    TypeError
        Modality value is not ``AnnData`` (raised by the underlying
        ``MuData`` constructor); ``catalog`` is not a
        :class:`TranscriptCatalog`.
    ValueError
        Modalities have mismatching cell sets; promotion from a
        ``MuData`` whose modalities do not share cells, or share them
        in a different order; BAM kwargs supplied on an empty object;
        BAM table fails validation.
    """

    def __init__(
        self,
        data: Mapping[str, AnnData] | MuData | None = None,
        *,
        catalog: TranscriptCatalog | None = None,
        bam_path: str | os.PathLike[str] | None = None,
        sample_name: str | None = None,
        sample_col: str = "sample_name",
        as_view: bool = False,
        index=None,
        **kwargs,
    ) -> None:
        if as_view:
            if data is None:
                raise ValueError("as_view=True requires a parent LongData.")
            with _quiet_mudata():
                super().__init__(data, as_view=True, index=index)
            self._catalog = getattr(data, "_catalog", None)
            return

        src_catalog: TranscriptCatalog | None = None

        if isinstance(data, MuData) and not kwargs:
            self._validate_shared_cells(data.mod)
            src_catalog = getattr(data, "_catalog", None)
            with _quiet_mudata():
                super().__init__(
                    data={k: v for k, v in data.mod.items()},
                    obs=data.obs.copy(),
                    var=data.var.copy(),
                    uns=dict(data.uns),
                    obsm=dict(data.obsm),
                    varm=dict(data.varm),
                    obsp=dict(data.obsp),
                    varp=dict(data.varp),
                    obsmap=dict(data.obsmap),
                    varmap=dict(data.varmap),
                    axis=getattr(data, "_axis", 0),
                )
        elif isinstance(data, Mapping) and not kwargs:
            aligned = self._align_cells_in_dict(dict(data))
            with _quiet_mudata():
                super().__init__(aligned)
        else:
            with _quiet_mudata():
                super().__init__(data, as_view=False, index=index, **kwargs)

        aligned_mod = AlignedModDict(self)
        dict.update(aligned_mod, self._mod)
        self._mod = aligned_mod

        self._catalog = None
        effective_catalog = catalog if catalog is not None else src_catalog
        if effective_catalog is not None:
            self.catalog = effective_catalog

        if "bams" in self.uns:
            _validate_bams(self)

        if sample_name is None and bam_path is None:
            return

        if self.n_obs == 0:
            raise ValueError(
                "Cannot annotate BAM provenance on an empty LongData "
                "(passed sample_name or bam_path with no cells)."
            )

        if sample_name is None:
            sample_name = Path(os.fspath(bam_path)).stem

        # single-sample construction: the whole object is `sample_name`.
        self._assign_sample(
            sample_col=sample_col,
            sample_name=sample_name,
            cells=None,
            overwrite=False,
        )
        if bam_path is not None:
            self.uns["bams"] = _combine_bams(
                [self.uns.get("bams"),
                 _bam_row(sample_col, sample_name, os.fspath(bam_path))]
            )

        _validate_bams(self)

    @staticmethod
    def _align_cells_in_dict(
        mod: dict[str, AnnData],
    ) -> dict[str, AnnData]:
        """Validate set equality and reorder per the first modality.

        Mutates and returns ``mod`` for ergonomic chaining.
        """
        if not mod:
            return mod
        items = list(mod.items())
        for name, ad in items:
            if not isinstance(ad, AnnData):
                raise TypeError(
                    f"LongData modality {name!r} must be AnnData, got "
                    f"{type(ad).__name__}."
                )

        sizes = [(name, ad.n_obs) for name, ad in items]
        n_empty = sum(1 for _, n in sizes if n == 0)
        if 0 < n_empty < len(sizes):
            offenders = [name for name, n in sizes if n == 0]
            non_empty = [(name, n) for name, n in sizes if n > 0]
            raise ValueError(
                f"Modalities {offenders!r} are empty while others have "
                f"cells (e.g. {non_empty[0][0]!r}: {non_empty[0][1]} cells). "
                f"Every modality in LongData must contain the same cells."
            )
        ref_name, ref_ad = items[0]
        ref = list(ref_ad.obs_names)
        ref_set = set(ref)
        if not ref:
            return mod
        for name, ad in items[1:]:
            cur = list(ad.obs_names)
            cur_set = set(cur)
            if cur_set != ref_set:
                only_in_ref = sorted(ref_set - cur_set)
                only_in_cur = sorted(cur_set - ref_set)
                raise ValueError(
                    f"Modality {name!r} obs_names disagree with "
                    f"{ref_name!r}: {len(only_in_ref)} only in "
                    f"{ref_name} (e.g. {only_in_ref[:3]!r}), "
                    f"{len(only_in_cur)} only in {name} "
                    f"(e.g. {only_in_cur[:3]!r}). Fix upstream barcodes "
                    f"before constructing LongData."
                )
            if cur != ref:
                mod[name] = ad[ref].copy()
        return mod

    @staticmethod
    def _validate_shared_cells(
        mod: Mapping[str, AnnData],
    ) -> None:
        """Verify a source ``MuData`` satisfies the invariant, cells and order.

        Used on the ``LongData(MuData)`` promotion path. Unlike the mapping
        path this **rejects** a misordered source rather than reordering it:
        the promotion carries the source's ``obs`` / ``obsm`` / ``obsp`` /
        ``obsmap`` across unchanged, and reordering the modalities under
        them would leave that bookkeeping pointing at the wrong rows.
        MuData is free to hold modalities in any order — it resolves them
        through ``obsmap`` — so this is LongData's own requirement to state.
        """
        _assert_modalities_aligned(
            mod,
            context="cannot promote MuData to LongData",
            hint=(
                " Reindex the source modalities to a common cell order "
                "first, e.g. mdata.mod[k] = mdata.mod[k][ref_names].copy()."
            ),
        )

    def update(self, *args, **kwargs) -> None:
        """Refresh MuData's global indices, then re-check the invariant.

        The refresh runs under ``pull_on_update=False``. That is the
        semantics ``LongData`` is built on — every call site sets global
        annotations explicitly, so an implicit modality → global pull
        would overwrite them — and scoping it here rather than at each
        caller is what makes it true for ``ldata.update()`` too, not only
        for the paths that remembered to ask for it.

        ``update()`` is the documented step after any low-level ``.mod``
        mutation, and it is the only place ``LongData`` can notice one:
        ``AnnData._inplace_subset_obs`` — which ``sclr.pp.filter_cells``
        calls per modality — never reaches
        :meth:`AlignedModDict.__setitem__`. Rebuilding the indices without
        checking would bless a misalignment instead of reporting it.

        The check is inert until ``__init__`` has installed the
        :class:`AlignedModDict`, so it does not fire on partially-built
        containers or on views.
        """
        with _quiet_mudata():
            super().update(*args, **kwargs)
        mod = getattr(self, "_mod", None)
        if isinstance(mod, AlignedModDict):
            _assert_modalities_aligned(
                dict(mod),
                context="LongData modalities are out of alignment",
                hint=(
                    " A modality was mutated in place without going through "
                    "ldata.mod[...] = ...; re-assign it to repair."
                ),
            )

    @property
    def catalog(self) -> TranscriptCatalog | None:
        """The :class:`TranscriptCatalog`, or ``None`` if unset."""
        return self._catalog

    @catalog.setter
    def catalog(self, value: TranscriptCatalog | None) -> None:
        if value is None:
            self._catalog = None
            return
        if not isinstance(value, TranscriptCatalog):
            raise TypeError(
                f"catalog must be a TranscriptCatalog instance or None, "
                f"got {type(value).__name__}."
            )
        self._catalog = value

    @property
    def bams(self) -> pd.DataFrame | None:
        """The BAM-provenance table from ``uns["bams"]`` (reference, not copy).

        Returns ``None`` when no table is set. Mutations through this
        reference bypass validation; for validated changes use the
        setter or :meth:`add_bam` / :meth:`update_bam_path`.
        """
        return self.uns.get("bams")

    @bams.setter
    def bams(self, value: pd.DataFrame | None) -> None:
        if value is None:
            self.uns.pop("bams", None)
            return
        _check_bams_table(value, obs_columns=self.obs.columns)
        self.uns["bams"] = value

    def add_bam(
        self,
        path: str | os.PathLike[str],
        *,
        sample_name: str,
        sample_col: str = "sample_name",
        cells: Iterable[str] | None = None,
        overwrite: bool = False,
    ) -> None:
        """Register a BAM file and tag cells with its ``sample_name``.

        Parameters
        ----------
        path
            BAM file path.
        sample_name
            Sample identifier this BAM corresponds to. Stored in
            ``obs[sample_col]`` for the affected cells and in the
            ``sample_name`` column of ``uns["bams"]``.
        sample_col
            Column name on ``obs`` and on ``uns["bams"]``. Default
            ``"sample_name"``.
        cells
            Which cells this sample owns:

            * ``None`` (default) — **all** cells are tagged
              ``sample_name``;
            * an iterable of ``obs_names`` — only those cells are tagged;
            * an empty iterable — **no** cell is tagged; the
              ``uns["bams"]`` row is registered on its own (for
              provenance whose cells are tagged elsewhere, e.g.
              externally or after a subset).
        overwrite
            Allow overwriting a tagged cell's pre-existing
            ``obs[sample_col]`` value when it differs from
            ``sample_name``. Default ``False``.

        Raises
        ------
        ValueError
            ``cells`` references unknown ``obs_names``; a tagged cell
            already has a different ``obs[sample_col]`` value without
            ``overwrite=True``; an existing ``(sample_col, sample_name)``
            row in ``uns["bams"]`` points to a different ``path`` (use
            :meth:`update_bam_path` to rewrite it).
        """
        path_str = os.fspath(path)

        # validate first (pure; may raise; nothing mutated yet)
        new_bams = _combine_bams(
            [self.uns.get("bams"), _bam_row(sample_col, sample_name, path_str)]
        )
        # then commit: the obs assignment re-checks and mutates obs; the
        # bams table is swapped in last, where it can no longer raise.
        self._assign_sample(
            sample_col=sample_col,
            sample_name=sample_name,
            cells=cells,
            overwrite=overwrite,
        )
        self.uns["bams"] = new_bams

        _validate_bams(self)

    def update_bam_path(
        self,
        sample_name: str,
        path: str | os.PathLike[str],
        *,
        sample_col: str = "sample_name",
    ) -> None:
        """Rewrite the ``path`` for an existing ``(sample_col, sample_name)``.

        Raises
        ------
        ValueError
            ``sample_col`` is absent from ``obs``; ``uns["bams"]`` lacks
            (or has more than one) row for the pair. A row whose sample
            currently tags no cell is still updatable — views and
            subsets keep the full table.
        """
        if sample_col not in self.obs.columns:
            raise ValueError(
                f"update_bam_path: obs has no column {sample_col!r}. "
                f"Use add_bam(...) for the first registration."
            )
        bams = self.uns.get("bams")
        if bams is None:
            raise ValueError(
                "update_bam_path: uns['bams'] is empty. Use add_bam(...) "
                "for the first registration."
            )
        mask = (bams["sample_col"] == sample_col) & (
            bams["sample_name"] == sample_name
        )
        n_matches = int(mask.sum())
        if n_matches == 0:
            raise ValueError(
                f"update_bam_path: uns['bams'] has no row for "
                f"(sample_col={sample_col!r}, sample_name={sample_name!r}). "
                f"Use add_bam(...) for the first registration."
            )
        if n_matches > 1:
            raise ValueError(
                f"update_bam_path: uns['bams'] has {n_matches} rows for "
                f"(sample_col={sample_col!r}, sample_name={sample_name!r}); "
                f"the (sample_col, sample_name) key must be unique."
            )
        bams.loc[mask, "path"] = os.fspath(path)
        _validate_bams(self)

    def __getitem__(self, index):
        if isinstance(index, str):
            return self._mod[index]
        return type(self)(self, as_view=True, index=index)

    def require(self, name: str) -> AnnData:
        """The modality by name, or a ``ValueError`` naming what is present.

        ``ldata[name]`` raises a bare ``KeyError``; this is the lookup
        for code whose caller should be told what the container holds.
        """
        if name not in self._mod:
            raise ValueError(
                f"modality {name!r} not present in this LongData "
                f"(have: {sorted(self._mod.keys())})."
            )
        return self._mod[name]

    def subset_obs(self, index) -> "LongData":
        """A new :class:`LongData` holding only the selected cells.

        *index* is anything AnnData-style obs indexing accepts (boolean
        mask, positions, obs_names). Modalities and global annotations
        are copied; the catalog is carried by **reference** — it
        describes the annotation, which subsetting cells does not change
        — and ``uns`` (including ``bams``) keeps its full tables.
        """
        if isinstance(index, str):
            raise TypeError(
                "subset_obs selects cells; a modality name goes to "
                "ldata[name]."
            )
        view = self[index]
        view._catalog = None
        out = view.copy()
        out.catalog = self._catalog
        return out

    def align_to(self, reference: str) -> None:
        """Reorder every modality to ``mod[reference]``'s cell order.

        The repair primitive for a container whose invariant was broken
        by a low-level edit: assignment-time validation refuses to act in
        that state (and would pick an arbitrary reference), so this works
        below it — every modality's cell *set* is validated first, then
        the misordered ones are reordered, then the invariant is
        re-established through :meth:`update`.

        Raises
        ------
        ValueError
            *reference* is absent, or a modality's cells differ from the
            reference's as a set — a data problem reordering cannot fix.
        """
        ref_ad = self.require(reference)
        ref = list(ref_ad.obs_names)
        ref_set = set(ref)
        for name, ad in dict.items(self._mod):
            cur_set = set(ad.obs_names)
            if cur_set != ref_set:
                raise ValueError(
                    f"align_to: modality {name!r} has "
                    f"{len(cur_set - ref_set)} cell(s) not in "
                    f"{reference!r} and {len(ref_set - cur_set)} missing; "
                    f"repair barcodes upstream first."
                )
        for name, ad in list(dict.items(self._mod)):
            if list(ad.obs_names) != ref:
                dict.__setitem__(self._mod, name, ad[ref].copy())
        self.update()

    def mirror_catalog_columns(
        self, modality: str, columns: Iterable[str],
    ) -> None:
        """Copy catalog annotation columns onto a modality's ``var``.

        The catalog and modality ``var`` are separate stores: tools that
        annotate the catalog do not touch ``var``, and filters that read
        ``var`` cannot see the catalog. This is the bridge — columns are
        reindexed by ``var_names``, so features absent from the catalog
        get NaN.
        """
        table_name = _CATALOG_TABLE_FOR_MOD.get(modality)
        if table_name is None:
            raise ValueError(
                f"mirror_catalog_columns: no catalog table backs modality "
                f"{modality!r} (have: {sorted(_CATALOG_TABLE_FOR_MOD)})."
            )
        if self._catalog is None:
            raise ValueError(
                "mirror_catalog_columns: this LongData has no catalog."
            )
        ad = self.require(modality)
        table = getattr(self._catalog, table_name)
        cols = list(columns)
        missing = [c for c in cols if c not in table.columns]
        if missing:
            raise ValueError(
                f"mirror_catalog_columns: column(s) {missing!r} not in "
                f"catalog.{table_name}."
            )
        for col in cols:
            ad.var[col] = table[col].reindex(ad.var_names)

    def copy(self, filename=None) -> "LongData":
        """Return a deep copy.

        Modalities are deep-copied via :meth:`AnnData.copy`. The
        catalog is deep-copied via :meth:`TranscriptCatalog.copy`.
        Global annotations follow the underlying ``MuData.copy``
        semantics.
        """
        base = super().copy(filename=filename)
        new = type(self)(base)
        if self._catalog is not None:
            new.catalog = self._catalog.copy()
        return new

    def __repr__(self) -> str:
        lines = [
            f"LongData object with n_obs x n_vars = {self.n_obs} x "
            f"{self.n_vars}",
            f"  {len(self._mod)} modalit"
            f"{'y' if len(self._mod) == 1 else 'ies'}",
        ]
        if self._mod:
            name_pad = max(len(name) for name in self._mod) + 1
            for name, ad in self._mod.items():
                lines.append(
                    f"    {name + ':':<{name_pad + 1}} "
                    f"{ad.n_obs} x {ad.n_vars}"
                )
        lines.append(
            f"  catalog: {'present' if self._catalog is not None else 'absent'}"
        )
        if "bams" in self.uns and isinstance(self.uns["bams"], pd.DataFrame):
            lines.append(
                f"  bams: {len(self.uns['bams'])} row"
                f"{'' if len(self.uns['bams']) == 1 else 's'}"
            )
        return "\n".join(lines)

    def _assign_sample(
        self,
        *,
        sample_col: str,
        sample_name: str,
        cells: Iterable[str] | None,
        overwrite: bool,
    ) -> None:
        """Tag cells with ``sample_name`` in ``obs[sample_col]``.

        The single obs-side primitive shared by construction and
        :meth:`add_bam`. ``cells=None`` tags **all** cells (single-sample
        semantics); an explicit iterable tags only those cells; an empty
        iterable tags none (the column is still ensured, so a
        ``uns["bams"]`` row referencing ``sample_col`` validates). All
        checks run before any mutation, so a rejected call leaves ``obs``
        untouched.

        Raises
        ------
        ValueError
            ``cells`` references unknown ``obs_names``; a target cell
            already carries a different non-missing value while
            ``overwrite`` is ``False``.
        """
        targets = self.obs.index if cells is None else pd.Index(list(cells))
        if cells is not None:
            missing = targets.difference(self.obs.index)
            if len(missing):
                raise ValueError(
                    f"add_bam: {len(missing)} cell(s) not in obs.index "
                    f"(e.g. {list(missing[:3])!r})."
                )
        if sample_col not in self.obs.columns:
            self.obs[sample_col] = pd.Series(
                [pd.NA] * self.n_obs, index=self.obs.index, dtype="object",
            )
        existing = self.obs.loc[targets, sample_col]
        conflict = existing.notna() & (existing != sample_name)
        if conflict.any() and not overwrite:
            bad = list(existing[conflict].index[:3])
            raise ValueError(
                f"obs[{sample_col!r}] already tags {int(conflict.sum())} "
                f"cell(s) with a value other than {sample_name!r} "
                f"(e.g. {bad!r}); pass overwrite=True (or clear "
                f"obs[{sample_col!r}]) to override."
            )
        self.obs.loc[targets, sample_col] = sample_name

def _bam_row(sample_col: str, sample_name: str, path: str) -> pd.DataFrame:
    """One canonical ``uns["bams"]`` row as a 1-row DataFrame."""
    return pd.DataFrame(
        [{"sample_col": sample_col, "sample_name": sample_name, "path": path}],
        columns=list(_REQUIRED_BAM_COLUMNS),
    )


def _combine_bams(
    tables: "list[pd.DataFrame | None]",
) -> pd.DataFrame | None:
    """Combine BAM tables, enforcing ``(sample_col, sample_name) → one path``.

    The single integrity rule for ``uns["bams"]``, shared by every path
    that grows the table:

    - construction and :meth:`LongData.add_bam` pass
      ``[existing_table, one_new_row]`` (the incremental case);
    - :func:`lrdata.concat` passes the per-input tables (the batch case).

    Rows with the same key **and** identical ``path`` are de-duplicated;
    the same key with two different paths raises, reporting every
    conflicting key at once. **Pure** — no input is mutated. Returns
    ``None`` when every input is ``None`` / empty. Key order follows first
    appearance, so an incremental add appends after the existing rows.

    Raises
    ------
    ValueError
        A ``(sample_col, sample_name)`` key maps to more than one path.
    """
    present = [t for t in tables if t is not None and len(t)]
    if not present:
        return None
    all_rows = pd.concat(present, ignore_index=True)
    grouped = all_rows.groupby(
        ["sample_col", "sample_name"], as_index=False, sort=False,
    )["path"].agg(lambda paths: list(dict.fromkeys(paths)))
    bad = grouped[grouped["path"].apply(len) > 1]
    if not bad.empty:
        conflicts = [
            {"sample_col": r["sample_col"], "sample_name": r["sample_name"],
             "paths": r["path"]}
            for r in bad.head(3).to_dict(orient="records")
        ]
        raise ValueError(
            f"conflicting BAM paths: {len(bad)} (sample_col, sample_name) "
            f"key(s) map to more than one path; a key must map to exactly "
            f"one path (e.g. {conflicts!r}). Reconcile them (e.g. "
            f"update_bam_path) before combining."
        )
    grouped["path"] = grouped["path"].apply(lambda paths: paths[0])
    return grouped[list(_REQUIRED_BAM_COLUMNS)].reset_index(drop=True)


def _check_bams_table(bams, *, obs_columns) -> None:
    """Validate a candidate BAM table against the named ``obs`` columns.

    Pure function — does not touch any ``LongData`` instance. Used both
    by :func:`_validate_bams` (validates ``ldata.uns["bams"]``) and by
    the :attr:`LongData.bams` setter (validates a candidate before
    assignment so a failure does not leak partial state).
    """
    if not isinstance(bams, pd.DataFrame):
        raise TypeError(
            f"bams must be a pandas DataFrame, got {type(bams).__name__}."
        )
    missing_cols = [c for c in _REQUIRED_BAM_COLUMNS if c not in bams.columns]
    if missing_cols:
        raise ValueError(
            f"bams is missing required column(s) {missing_cols!r}. "
            f"Required: {list(_REQUIRED_BAM_COLUMNS)!r}."
        )
    keys = bams[["sample_col", "sample_name"]]
    dup_mask = keys.duplicated(keep=False)
    if dup_mask.any():
        sample = bams.loc[dup_mask, ["sample_col", "sample_name"]].head(3)
        raise ValueError(
            f"bams has duplicate (sample_col, sample_name) keys "
            f"(e.g. {sample.to_dict(orient='records')!r}); the pair "
            f"must be unique."
        )
    named_cols = set(bams["sample_col"].unique())
    obs_set = set(obs_columns)
    missing_on_obs = sorted(named_cols - obs_set)
    if missing_on_obs:
        raise ValueError(
            f"bams references sample_col(s) {missing_on_obs!r} absent "
            f"from obs (obs has {sorted(obs_set)!r})."
        )


def _validate_bams(ldata: "LongData") -> None:
    """Validate ``ldata.uns["bams"]`` (no-op if absent).

    Called from every entry point that introduces or mutates the BAM
    table: constructor (BAM kwargs path or promoted with ``uns["bams"]``
    already present), :attr:`bams` setter, :meth:`add_bam`,
    :meth:`update_bam_path`, ``read_h5lr``/``read_zarr``, and
    ``lrdata.concat``.

    Validation rules:

    - When present, ``uns["bams"]`` must be a ``pd.DataFrame``.
    - Required columns: ``sample_col``, ``sample_name``, ``path``.
    - ``(sample_col, sample_name)`` pairs must be unique.
    - Every ``sample_col`` value named by ``uns["bams"]`` must exist on
      ``obs.columns``.
    - Rows in ``uns["bams"]`` need not match any current cell (views
      and subsets keep the full table).
    - Non-missing values in ``obs[sample_col]`` need not have a
      matching row (partial provenance and mixed-input ``concat`` are
      legal).
    - BAM-consuming tools raise at use time when requested cells lack
      matching rows.
    """
    bams = ldata.uns.get("bams")
    if bams is None:
        return
    _check_bams_table(bams, obs_columns=ldata.obs.columns)
