"""The PDF library is reached only through ``_backend.py``: no other module of the package imports
it, so swapping the library touches one module."""
import ast
from pathlib import Path

import pdf_strikethrough

LIBRARIES = {"pymupdf", "fitz", "pymupdf4llm"}
PACKAGE = Path(pdf_strikethrough.__file__).parent


def _imports(path):
    tree = ast.parse(path.read_text(encoding="utf-8"))
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            yield from (a.name.split(".")[0] for a in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module and not node.level:
            yield node.module.split(".")[0]


def test_only_the_backend_imports_the_pdf_library():
    offenders = {p.name: sorted(set(_imports(p)) & LIBRARIES)
                 for p in sorted(PACKAGE.glob("*.py")) if p.name != "_backend.py"}
    assert {k: v for k, v in offenders.items() if v} == {}


def test_the_backend_does():
    assert set(_imports(PACKAGE / "_backend.py")) & LIBRARIES
