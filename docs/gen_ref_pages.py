"""Auto-generate API-reference pages by walking ``src/lrdata``.

Run at build time by ``mkdocs-gen-files``. Emits one ``reference/<...>.md`` page
per module under ``src/lrdata`` that defines at least one public symbol, plus
``reference/SUMMARY.md`` for ``mkdocs-literate-nav``.

Objects are documented once at their definition site (the ``_core`` submodules)
so there are no duplicate anchors; package ``__init__`` files, private modules
(``_tables``, ``_version``), and helper-only modules (e.g. ``options``) are
skipped.
"""

from __future__ import annotations

import ast
from pathlib import Path

import mkdocs_gen_files

SRC = Path(__file__).resolve().parent.parent / "src"


def _has_public_api(path: Path) -> bool:
    tree = ast.parse(path.read_text(encoding="utf-8"))
    for node in tree.body:
        if isinstance(node, (ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)):
            if not node.name.startswith("_"):
                return True
        elif isinstance(node, ast.Assign):
            if any(
                isinstance(t, ast.Name) and not t.id.startswith("_")
                for t in node.targets
            ):
                return True
        elif isinstance(node, ast.AnnAssign):
            if isinstance(node.target, ast.Name) and not node.target.id.startswith("_"):
                return True
    return False


nav = mkdocs_gen_files.Nav()

for path in sorted(SRC.rglob("*.py")):
    module_path = path.relative_to(SRC).with_suffix("")
    parts = list(module_path.parts)

    if any(p.startswith(".") for p in parts):
        continue
    if parts[-1] in ("__init__", "__main__"):
        continue
    if any(p.startswith("_") and p != "_core" for p in parts):
        continue
    if not _has_public_api(path):
        continue

    identifier = ".".join(parts)
    doc_path = Path("reference", *parts).with_suffix(".md")
    nav_parts = [p for p in parts if p != "_core"]
    nav[tuple(nav_parts)] = Path(*parts).with_suffix(".md").as_posix()

    with mkdocs_gen_files.open(doc_path, "w") as fd:
        fd.write(f"::: {identifier}\n")

    mkdocs_gen_files.set_edit_path(doc_path, path.relative_to(SRC.parent))

with mkdocs_gen_files.open("reference/SUMMARY.md", "w") as summary:
    summary.writelines(nav.build_literate_nav())
