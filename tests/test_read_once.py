"""The classify pass's pages handed to the detection pass (`detect._classify`, `_page(kept=)`), so
a page's PDFium reads are made once, within `detect._KEEP_READS`; output unchanged."""
import pymupdf
import pytest
from test_textlayer import _Pdf

import pdf_strikethrough as ps
from pdf_strikethrough import _backend, _graphics, _textlayer, detect


def _doc(n=4):
    """`n` pages of struck and plain text (a strike line through the first word of each)."""
    pages = [f"BT /H 12 Tf 72 700 Td (page{k} struck words here) Tj ET "
             f"0 0 0 RG 1 w 72 704 m 110 704 l S" for k in range(n)]
    return _Pdf().build(pages)


@pytest.fixture
def builds(monkeypatch):
    """Both switches on; counts the text layers and graphics walks built, by kind."""
    monkeypatch.setattr(_backend, "TEXT_LIBRARY", "pdfium")
    monkeypatch.setattr(_backend, "GRAPHICS_LIBRARY", "pdfium")
    counts = {"layer": 0, "graphics": 0}
    for cls, name in ((_textlayer.TextLayer, "layer"), (_graphics.PageGraphics, "graphics")):
        init = cls.__init__

        def counted(self, page, *a, _init=init, _name=name, **k):
            counts[_name] += 1
            _init(self, page, *a, **k)
        monkeypatch.setattr(cls, "__init__", counted)
    return counts


def _struck(r):
    return [(w["page"], w["text"]) for w in r["words"] if w.get("final")]


def test_detect_pdf_reads_each_page_once(builds):
    r = ps.detect_pdf(_doc())
    assert builds == {"layer": 4, "graphics": 4}
    assert _struck(r) == [(k, f"page{k}") for k in range(4)]


def test_strikethroughs_in_pdf_reads_each_page_once(builds):
    recs = ps.strikethroughs_in_pdf(_doc(), method="both")
    assert builds == {"layer": 4, "graphics": 4}
    assert [r["page"] for r in recs] == [0, 1, 2, 3]


def test_reads_past_the_limit_are_made_again(builds, monkeypatch):
    held = _backend.Page(pymupdf.open(stream=_doc(1), filetype="pdf")[0])
    held.words()
    held.paint_log()
    builds.update(layer=0, graphics=0)
    monkeypatch.setattr(detect, "_KEEP_READS", 2 * held.reads_held())    # room for two pages
    ps.detect_pdf(_doc())
    assert builds == {"layer": 6, "graphics": 6}


def test_output_is_the_same_kept_or_not(builds, monkeypatch):
    data = _doc()
    kept = ps.detect_pdf(data, include_markdown=True, page_words=True)
    monkeypatch.setattr(detect, "_KEEP_READS", 0)
    assert ps.detect_pdf(data, include_markdown=True, page_words=True) == kept
    assert _struck(kept) == [(k, f"page{k}") for k in range(4)]
    assert builds == {"layer": 12, "graphics": 12}


def test_mupdf_reads_keep_nothing(monkeypatch):
    monkeypatch.setattr(_backend, "TEXT_LIBRARY", "mupdf")
    monkeypatch.setattr(_backend, "GRAPHICS_LIBRARY", "mupdf")
    page = _backend.Page(pymupdf.open(stream=_doc(1), filetype="pdf")[0])
    page.words()
    page.paint_log()
    assert page.reads_held() == 0
    sources, kept = detect._classify(pymupdf.open(stream=_doc(), filetype="pdf"), range(4), 4)
    assert sources == {p: "native" for p in range(4)} and kept == {}


def test_classify_keeps_only_what_it_is_asked_to(builds):
    doc = pymupdf.open(stream=_doc(), filetype="pdf")
    sources, kept = detect._classify(doc, [0, 2], 4, keep=lambda s: s == "scanned")
    assert sources == {0: "native", 2: "native"} and kept == {}
    sources, kept = detect._classify(doc, [0, 2], 4)
    assert sorted(kept) == [0, 2]
    page = detect._page(doc, 2, 4, kept=kept)
    assert page is not None and sorted(kept) == [0]


def test_a_page_the_caller_adds_drops_what_was_kept(builds):
    # PyMuPDF cuts every page object loose when a page is added: the kept ones are not used
    doc = pymupdf.open(stream=_doc(), filetype="pdf")
    res = ps.detect_pdf(doc, progress=lambda done, *_: doc.new_page() if done == 1 else None)
    assert res["page_sources"] == ["native"] * 4 and res["page_count"] == 5
    assert _struck(res) == [(k, f"page{k}") for k in range(4)]
    assert builds == {"layer": 7, "graphics": 7}       # pages 1 to 3 read again
