"""Auto-generate the API-reference pages by walking the ``lrdata`` source tree.

Run automatically at build time by the ``mkdocs-gen-files`` plugin. For every
public module under ``src/lrdata`` it emits a virtual ``reference/<...>.md`` page
containing a single mkdocstrings ``:::`` directive, and writes a
``reference/SUMMARY.md`` consumed by ``mkdocs-literate-nav`` to build the nav.

Objects are documented exactly once, at their definition site (the ``_core``
submodules), so there are no duplicate anchors. Private modules (``_version``)
and package ``__init__`` files are skipped; the curated public surface lives on
the hand-written home page.
"""

from __future__ import annotations

from pathlib import Path

import mkdocs_gen_files

SRC = Path(__file__).resolve().parent.parent / "src"

nav = mkdocs_gen_files.Nav()

for path in sorted(SRC.rglob("*.py")):
    module_path = path.relative_to(SRC).with_suffix("")
    parts = list(module_path.parts)

    # Skip hidden dirs / Jupyter checkpoints (e.g. ``.ipynb_checkpoints``).
    if any(p.startswith(".") for p in parts):
        continue
    # Skip package __init__ files and dunder modules — objects are documented
    # at their definition site, not re-exported on a package page.
    if parts[-1] in ("__init__", "__main__"):
        continue
    # Skip private modules (e.g. ``_version``); keep the ``_core`` package dir.
    if any(p.startswith("_") and p != "_core" for p in parts):
        continue

    identifier = ".".join(parts)
    doc_path = Path("reference", *parts).with_suffix(".md")
    # Display the module without the private ``_core`` segment in the nav.
    nav_parts = [p for p in parts if p != "_core"]
    nav[tuple(nav_parts)] = Path(*parts).with_suffix(".md").as_posix()

    with mkdocs_gen_files.open(doc_path, "w") as fd:
        fd.write(f"::: {identifier}\n")

    mkdocs_gen_files.set_edit_path(doc_path, path.relative_to(SRC.parent))

with mkdocs_gen_files.open("reference/SUMMARY.md", "w") as summary:
    summary.writelines(nav.build_literate_nav())
