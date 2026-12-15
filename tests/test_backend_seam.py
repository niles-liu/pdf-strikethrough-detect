"""The package reads PDFs with PDFium (pypdfium2) and pypdf: no module of it imports PyMuPDF, and
its metadata does not require it."""
import ast
import re
from pathlib import Path

import pytest

import pdf_strikethrough

GONE = {"pymupdf", "fitz", "pymupdf4llm", "pymupdfb"}
PACKAGE = Path(pdf_strikethrough.__file__).parent


def _imports(path):
    """The top-level names `path` imports: import statements and constant
    ``importlib.import_module`` / ``__import__`` calls."""
    tree = ast.parse(path.read_text(encoding="utf-8"))
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            yield from (a.name.split(".")[0] for a in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module and not node.level:
            yield node.module.split(".")[0]
        elif (isinstance(node, ast.Call) and node.args
              and isinstance(node.args[0], ast.Constant) and isinstance(node.args[0].value, str)
              and getattr(node.func, "attr", getattr(node.func, "id", None))
              in ("import_module", "__import__")):
            yield node.args[0].value.split(".")[0]


def test_no_module_imports_pymupdf():
    offenders = {str(p.relative_to(PACKAGE)): sorted(set(_imports(p)) & GONE)
                 for p in sorted(PACKAGE.rglob("*.py"))}
    assert {k: v for k, v in offenders.items() if v} == {}


def test_the_metadata_does_not_require_pymupdf():
    from importlib.metadata import PackageNotFoundError, metadata
    try:
        meta = metadata("pdf-strikethrough-detect")
    except PackageNotFoundError:
        pytest.skip("the package is not installed with metadata")
    if "markdown" in (meta.get_all("Provides-Extra") or []):
        pytest.skip("installed metadata predates 0.15.0 (reinstall to refresh it)")
    names = {re.match(r"[A-Za-z0-9._-]+", r).group(0).lower()
             for r in meta.get_all("Requires-Dist") or []}
    assert not names & GONE
