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


class AlignedModDict(ModDict):
    """Modality mapping that enforces ``LongData`` shared-cell invariants.

    Assignments validate cell alignment against existing modalities, reorder
    silently when only the order differs, and refresh MuData's global indices
    once under ``pull_on_update=False``.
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
        with _quiet_mudata():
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
        ``_catalog`` slot, not inside ``uns``.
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
        ``MuData`` with non-shared cells; BAM kwargs supplied on an
        empty object; BAM table fails validation.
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

        self._populate_sample_col(sample_col, sample_name)

        if bam_path is not None:
            self._append_or_validate_bam_row(
                sample_col=sample_col,
                sample_name=sample_name,
                path=os.fspath(bam_path),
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
        """Verify that every modality in a source ``MuData`` shares cells.

        Used on the ``LongData(MuData)`` promotion path.
        """
        items = list(mod.items())
        if not items:
            return
        ref_name, ref_ad = items[0]
        ref_set = set(ref_ad.obs_names)
        for name, ad in items[1:]:
            cur_set = set(ad.obs_names)
            if cur_set != ref_set:
                only_in_ref = sorted(ref_set - cur_set)
                only_in_cur = sorted(cur_set - ref_set)
                raise ValueError(
                    f"Cannot promote MuData to LongData: modality "
                    f"{name!r} obs_names disagree with {ref_name!r} "
                    f"({len(only_in_ref)} only in {ref_name}, "
                    f"{len(only_in_cur)} only in {name}). LongData "
                    f"requires shared cells across modalities; the "
                    f"source MuData (e.g. axis=-1) does not satisfy "
                    f"this invariant."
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
            Optional iterable of ``obs_names``. When provided, only
            those cells receive the ``sample_name`` tag. When ``None``
            and ``sample_col`` is absent, all cells receive the tag.
            When ``None`` and ``sample_col`` is present, the table is
            updated but cell tags are left untouched (the method then
            verifies that at least one cell already has
            ``obs[sample_col] == sample_name``).
        overwrite
            Allow overwriting a cell's pre-existing
            ``obs[sample_col]`` value when it differs from
            ``sample_name``. Default ``False``.

        Raises
        ------
        ValueError
            ``cells`` references unknown ``obs_names``; an existing
            ``obs[sample_col]`` value would be silently overwritten
            without ``overwrite=True``; ``cells=None`` and
            ``sample_col`` exists but no cell matches ``sample_name``;
            an existing ``(sample_col, sample_name)`` row points to a
            different ``path``.
        """
        path_str = os.fspath(path)
        cells_list = None if cells is None else list(cells)

        bams = self.uns.get("bams")
        bam_row_already_present = False
        if bams is not None:
            mask = (bams["sample_col"] == sample_col) & (
                bams["sample_name"] == sample_name
            )
            if mask.any():
                existing_paths = list(bams.loc[mask, "path"].unique())
                if existing_paths == [path_str]:
                    bam_row_already_present = True
                else:
                    raise ValueError(
                        f"add_bam: uns['bams'] already has a row for "
                        f"(sample_col={sample_col!r}, "
                        f"sample_name={sample_name!r}) with path(s) "
                        f"{existing_paths!r}, different from requested "
                        f"{path_str!r}. Call update_bam_path(...) to "
                        f"rewrite the path."
                    )
        if cells_list is not None:
            missing = [c for c in cells_list if c not in self.obs.index]
            if missing:
                raise ValueError(
                    f"add_bam: {len(missing)} cell(s) not in obs.index "
                    f"(e.g. {missing[:3]!r})."
                )
        if sample_col in self.obs.columns:
            if cells_list is None:
                matches = (self.obs[sample_col] == sample_name).sum()
                if matches == 0:
                    raise ValueError(
                        f"add_bam: sample_col {sample_col!r} exists but "
                        f"no cells have obs[{sample_col!r}] == "
                        f"{sample_name!r}. Pass cells=[...] to assign "
                        f"specific cells."
                    )
            else:
                existing = self.obs.loc[cells_list, sample_col]
                non_missing = existing.notna()
                conflict = non_missing & (existing != sample_name)
                if conflict.any() and not overwrite:
                    bad = list(existing[conflict].index)[:3]
                    raise ValueError(
                        f"add_bam: {int(conflict.sum())} cell(s) already "
                        f"have obs[{sample_col!r}] != {sample_name!r} "
                        f"(e.g. {bad!r}). Pass overwrite=True to override."
                    )

        if sample_col not in self.obs.columns:
            if cells_list is None:
                self.obs[sample_col] = pd.Series(
                    [sample_name] * self.n_obs,
                    index=self.obs.index,
                    dtype="object",
                )
            else:
                self.obs[sample_col] = pd.Series(
                    [pd.NA] * self.n_obs,
                    index=self.obs.index,
                    dtype="object",
                )
                self.obs.loc[cells_list, sample_col] = sample_name
        elif cells_list is not None:
            self.obs.loc[cells_list, sample_col] = sample_name

        if not bam_row_already_present:
            new_row = pd.DataFrame(
                [{
                    "sample_col": sample_col,
                    "sample_name": sample_name,
                    "path": path_str,
                }],
                columns=list(_REQUIRED_BAM_COLUMNS),
            )
            if bams is None:
                self.uns["bams"] = new_row
            else:
                self.uns["bams"] = pd.concat(
                    [bams, new_row], ignore_index=True,
                )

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
            ``sample_col`` is absent from ``obs``; no cell has
            ``obs[sample_col] == sample_name``; ``uns["bams"]`` lacks
            (or has more than one) row for the pair.
        """
        if sample_col not in self.obs.columns:
            raise ValueError(
                f"update_bam_path: obs has no column {sample_col!r}. "
                f"Use add_bam(...) for the first registration."
            )
        if (self.obs[sample_col] == sample_name).sum() == 0:
            raise ValueError(
                f"update_bam_path: no cell has obs[{sample_col!r}] == "
                f"{sample_name!r}."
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

    def copy(self, filename=None) -> "LongData":
        """Return a deep copy.

        Modalities are deep-copied via :meth:`AnnData.copy`. The
        catalog is deep-copied via :meth:`TranscriptCatalog.copy`.
        Global annotations follow the underlying ``MuData.copy``
        semantics.
        """
        base = super().copy(filename=filename)
        with _quiet_mudata():
            new = type(self)(base)
        if self._catalog is not None:
            new.catalog = self._catalog.copy()
        return new

    @classmethod
    def _from_mudata(
        cls,
        mdata: MuData,
        *,
        catalog: TranscriptCatalog | None = None,
    ) -> "LongData":
        """Promote a ``MuData`` (from ``mudata.concat`` / I/O) to ``LongData``.

        Preserves all global annotations (``obs``, ``var``, ``obsm``,
        ``varm``, ``obsp``, ``varp``, ``uns``, ``obsmap``, ``varmap``)
        and attaches the catalog when one is supplied. When the source
        is already a ``LongData`` with a catalog, that catalog is
        preserved unless an explicit ``catalog`` argument overrides it.
        """
        ldata = cls(mdata)
        if catalog is not None:
            ldata.catalog = catalog
        return ldata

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

    def _populate_sample_col(
        self, sample_col: str, sample_name: str,
    ) -> None:
        """Create or fill obs[sample_col] for single-sample initialization.

        If the column exists, non-missing values must equal
        ``sample_name``; missing values get filled.
        """
        if sample_col not in self.obs.columns:
            self.obs[sample_col] = pd.Series(
                [sample_name] * self.n_obs,
                index=self.obs.index,
                dtype="object",
            )
            return
        col = self.obs[sample_col]
        non_missing = col.notna()
        bad = non_missing & (col != sample_name)
        if bad.any():
            n_bad = int(bad.sum())
            sample = list(col[bad].unique())[:3]
            raise ValueError(
                f"obs[{sample_col!r}] already contains {n_bad} cell(s) "
                f"with value(s) other than {sample_name!r} "
                f"(e.g. {sample!r}). Pass overwrite=True on add_bam or "
                f"clear the column first."
            )
        if (~non_missing).any():
            self.obs.loc[~non_missing, sample_col] = sample_name

    def _append_or_validate_bam_row(
        self,
        *,
        sample_col: str,
        sample_name: str,
        path: str,
    ) -> None:
        """Append a row to ``uns["bams"]`` unless the same row already exists."""
        new_row = {
            "sample_col": sample_col,
            "sample_name": sample_name,
            "path": path,
        }
        bams = self.uns.get("bams")
        if bams is None:
            self.uns["bams"] = pd.DataFrame(
                [new_row], columns=list(_REQUIRED_BAM_COLUMNS),
            )
            return
        mask = (bams["sample_col"] == sample_col) & (
            bams["sample_name"] == sample_name
        )
        if mask.any():
            existing_paths = list(bams.loc[mask, "path"].unique())
            if existing_paths == [path]:
                return
            raise ValueError(
                f"add_bam: uns['bams'] already has a row for "
                f"(sample_col={sample_col!r}, sample_name={sample_name!r}) "
                f"with path(s) {existing_paths!r}, different from "
                f"requested {path!r}. Call update_bam_path(...) to "
                f"rewrite the path."
            )
        self.uns["bams"] = pd.concat(
            [bams, pd.DataFrame([new_row], columns=list(_REQUIRED_BAM_COLUMNS))],
            ignore_index=True,
        )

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
