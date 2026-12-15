"""A page's PDFium reads made once: the classify pass reads a page's image boxes alone and tells
whether it has text from a character or two (`_textlayer.surely_has_word_text`), reading its words
only when that cannot tell; the pages it did read are handed to the detection pass
(`detect._classify`, `_page(kept=)`) within `detect._KEEP_READS`. Output unchanged."""
import pytest
from test_textlayer import _Pdf

import pdf_strikethrough as ps
from pdf_strikethrough import _backend, _graphics, _textlayer, detect


def _doc(n=4):
    """`n` pages of struck and plain text (a strike line through the first word of each)."""
    pages = [f"BT /H 12 Tf 72 700 Td (page{k} struck words here) Tj ET "
             f"0 0 0 RG 1 w 72 704 m 110 704 l S" for k in range(n)]
    return _Pdf().build(pages)


def _unsure(monkeypatch):
    """The classify pass reads every page's words, as when a character or two cannot tell."""
    monkeypatch.setattr(_textlayer, "surely_has_word_text", lambda page: None)


@pytest.fixture
def builds(monkeypatch):
    """Counts the text layers and graphics walks built, by kind."""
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


def test_annot_reads_no_text_on_a_page_without_annotations(builds):
    assert ps.strikethroughs_in_pdf(_doc(), method="annot") == []
    assert builds == {"layer": 0, "graphics": 0}


def test_reads_past_the_limit_are_made_again(builds, monkeypatch):
    _unsure(monkeypatch)
    held = _backend.open_source(_doc(1))[0]
    held.words()
    builds.update(layer=0, graphics=0)
    monkeypatch.setattr(detect, "_KEEP_READS", 2 * held.reads_held())    # room for two pages
    ps.detect_pdf(_doc())
    assert builds == {"layer": 6, "graphics": 4}


def test_output_is_the_same_told_kept_or_not(builds, monkeypatch):
    data = _doc()
    told = ps.detect_pdf(data, include_markdown=True, page_words=True)
    _unsure(monkeypatch)
    kept = ps.detect_pdf(data, include_markdown=True, page_words=True)
    monkeypatch.setattr(detect, "_KEEP_READS", 0)
    assert ps.detect_pdf(data, include_markdown=True, page_words=True) == kept == told
    assert _struck(kept) == [(k, f"page{k}") for k in range(4)]
    assert builds == {"layer": 4 + 4 + 8, "graphics": 12}


def test_classify_keeps_only_what_it_is_asked_to(builds, monkeypatch):
    doc = _backend.open_source(_doc())
    assert detect._classify(doc, [0, 2]) == ({0: "native", 2: "native"}, {})
    assert builds == {"layer": 0, "graphics": 0}      # told from a character or two: nothing read
    _unsure(monkeypatch)
    sources, kept = detect._classify(doc, [0, 2], keep=lambda s: s == "scanned")
    assert sources == {0: "native", 2: "native"} and kept == {}
    sources, kept = detect._classify(doc, [0, 2])
    assert sorted(kept) == [0, 2]
    page = detect._page(doc, 2, kept=kept)
    assert page is not None and sorted(kept) == [0]


@pytest.mark.parametrize("content, told, source", [
    ("BT /H 12 Tf 72 700 Td (abc) Tj ET", True, "native"),
    ("BT /H 12 Tf 72 700 Td (   ) Tj ET", None, "blank"),
    ("BT /H 12 Tf 72 900 Td (abc) Tj ET", None, "blank"),           # wholly off the page
    ("BT /H 12 Tf 72 900 Td (xy) Tj ET BT /H 12 Tf 72 700 Td (abc) Tj ET", True, "native"),
    ("BT /H 12 Tf 72 700 Td ( \240 abc) Tj ET", True, "native"),  # past spaces and delimiters
    ("", None, "blank"),
])
def test_text_told_from_a_character_or_two(content, told, source):
    page = _backend.open_source(_Pdf().build([content]))[0]
    assert _textlayer.surely_has_word_text(page._painted_page()) is told
    assert detect.classify_page_source(page) == source
    if told:
        assert any(w[4].strip() for w in page.words())
