"""The 0.15.0 API: the package's own Document and Page, what each public function takes, the
TypeError a PyMuPDF object gets, the names and the method that were removed, and 'both' as vector
plus annotations. The PDFs are written by hand, so no PDF library builds them."""
import io
import pathlib
import re

import pytest

import pdf_strikethrough as st
from pdf_strikethrough import native

CATALOG = "<< /Type /Catalog /Pages 2 0 R >>"
FONT = "<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>"
# "deleted kept struck" in 12 pt Helvetica from x = 72 on the baseline y = 700: "deleted" spans
# about 72 to 111 and "struck" about 141 to 173. A drawn line strikes "deleted".
TEXT = "BT /F1 12 Tf 72 700 Td (deleted kept struck) Tj ET"
LINE = "0 0 0 RG 1 w 72 704 m 111 704 l S"


def _pdf(objects):
    """A PDF of `objects` ({number: body}, 1 the catalog) with a classic xref table."""
    out, offsets = b"%PDF-1.7\n", {}
    for number in sorted(objects):
        offsets[number] = len(out)
        out += f"{number} 0 obj\n{objects[number]}\nendobj\n".encode()
    size = max(objects) + 1
    xref = len(out)
    out += f"xref\n0 {size}\n0000000000 65535 f \n".encode()
    out += b"".join((f"{offsets[n]:010d} 00000 n \n" if n in offsets else
                     "0000000000 00000 f \n").encode() for n in range(1, size))
    out += f"trailer\n<< /Size {size} /Root 1 0 R >>\n".encode()
    return out + f"startxref\n{xref}\n%%EOF\n".encode()


def _stream(s):
    return f"<< /Length {len(s)} >>\nstream\n{s}\nendstream"


def _strikeout(x0, x1, author):
    """A /StrikeOut annotation over the text line from x0 to x1."""
    return (f"<< /Type /Annot /Subtype /StrikeOut /Rect [{x0} 697 {x1} 712] /QuadPoints "
            f"[{x0} 712 {x1} 712 {x0} 697 {x1} 697] /C [1 0 0] /T ({author}) /F 4 >>")


def _doc(pages=2, rotate=0, annots=False):
    """`pages` Letter pages, each showing TEXT with LINE through "deleted"; with `annots`, page
    0 also has /StrikeOut annotations over "deleted" and "struck"."""
    objects = {1: CATALOG, 9: FONT, 10: _stream(f"{TEXT}\n{LINE}")}
    kids = []
    for i in range(pages):
        extra = f" /Rotate {rotate}" if rotate else ""
        if annots and i == 0:
            objects[11], objects[12] = _strikeout(72, 111, "Ann"), _strikeout(141, 173, "Bo")
            extra += " /Annots [11 0 R 12 0 R]"
        objects[20 + i] = (f"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents 10 0 R"
                           f" /Resources << /Font << /F1 9 0 R >> >>{extra} >>")
        kids.append(f"{20 + i} 0 R")
    objects[2] = f"<< /Type /Pages /Kids [{' '.join(kids)}] /Count {pages} >>"
    return _pdf(objects)


class _Foreign:
    """Stands in for a library object: only its type's module is looked at."""

    page_count = 1

    def __init__(self, module):
        type(self).__module__ = module


def _pymupdf_like(kind):
    return type(kind, (_Foreign,), {})("pymupdf")


# ---- Document and Page -------------------------------------------------------------------------

@pytest.mark.parametrize("how", ["bytes", "bytearray", "path", "file"])
def test_open_pdf_returns_a_document(tmp_path, how):
    data = _doc(pages=3)
    path = tmp_path / "a.pdf"
    path.write_bytes(data)
    source = {"bytes": data, "bytearray": bytearray(data), "path": str(path),
              "file": io.BytesIO(data)}[how]
    with st.open_pdf(source) as doc:
        assert isinstance(doc, st.Document)
        assert doc.page_count == len(doc) == 3
        pages = list(doc)
        assert all(isinstance(p, st.Page) for p in pages)
        assert [p.number for p in pages] == [0, 1, 2]
        assert doc[-1].number == 2
        assert not doc.is_closed
    assert doc.is_closed


def test_document_indexing():
    with st.open_pdf(_doc(pages=2)) as doc:
        with pytest.raises(IndexError):
            doc[2]
        with pytest.raises(IndexError):
            doc[-3]
        with pytest.raises(TypeError):
            doc["0"]
        with pytest.raises(TypeError):
            doc[True]


def test_a_closed_document_and_its_pages_refuse():
    doc = st.open_pdf(_doc())
    page = doc[0]
    doc.close()
    doc.close()                        # a second close is a no-op
    assert "closed" in repr(doc)
    with pytest.raises(ValueError, match="document closed"):
        doc[0]
    with pytest.raises(ValueError, match="document closed"):
        page.rect
    with pytest.raises(ValueError, match="document closed"):
        st.classify_page_source(page)
    with pytest.raises(ValueError, match="document closed"):
        st.detect_pdf(doc)


def test_page_rect_is_the_displayed_box():
    with st.open_pdf(_doc(pages=1)) as doc:
        r = doc[0].rect
        assert (r.x0, r.y0, r.width, r.height) == (0, 0, 612, 792)
        assert tuple(r) == (0, 0, 612, 792)
    with st.open_pdf(_doc(pages=1, rotate=90)) as doc:
        r = doc[0].rect
        assert (r.width, r.height) == (792, 612)


def test_reprs():
    with st.open_pdf(_doc(pages=1)) as doc:
        assert repr(doc) == "<Document, 1 page>"
        assert repr(doc[0]) == "<Page 0 of <Document, 1 page>>"
    with st.open_pdf(_doc(pages=2)) as doc:
        assert repr(doc) == "<Document, 2 pages>"


def test_open_pdf_hands_back_a_document_it_is_given():
    with st.open_pdf(_doc()) as doc:
        assert st.open_pdf(doc) is doc


def test_functions_taking_a_source_take_a_document_and_leave_it_open(tmp_path):
    data = _doc()
    with st.open_pdf(data) as doc:
        assert st.detect_pdf(doc)["words"] == st.detect_pdf(data)["words"]
        assert st.strikethroughs_in_pdf(doc) == st.strikethroughs_in_pdf(data)
        assert st.native_doc_strikes(doc) == st.strikethroughs_in_pdf(data)
        assert [o["page"] for o in st.render_overlay(doc)] == [0, 1]
        assert len(st.save_overlays(doc, str(tmp_path / "ov"))) == 2
        assert not doc.is_closed


def test_page_functions_take_a_page():
    with st.open_pdf(_doc()) as doc:
        page = doc[1]
        assert st.classify_page_source(page) == "native"
        gray = st.render_page_gray(page, dpi=72)
        assert gray.shape == (792, 612) and gray.dtype.name == "uint8"
        recs = st.native_page_strikes(page, page.number)
        assert [(r["text"], r["page"], r["tier"]) for r in recs] == [("deleted", 1, "vector")]
        assert st.page_strikes(page, page.number) == recs
        assert st.native_annot_strikes(page, page.number) == []


# ---- what a PyMuPDF object, or anything else, gets ----------------------------------------------

@pytest.mark.parametrize("call", [
    st.open_pdf, st.detect_pdf, st.strikethroughs_in_pdf, st.native_doc_strikes,
    st.render_overlay, lambda d: st.save_overlays(d, "unused"), lambda d: st.dump_crops(d, "unused"),
], ids=["open_pdf", "detect_pdf", "strikethroughs_in_pdf", "native_doc_strikes",
        "render_overlay", "save_overlays", "dump_crops"])
@pytest.mark.parametrize("module", ["pymupdf", "fitz"])
def test_a_pymupdf_document_is_a_type_error(call, module):
    doc = type("Document", (_Foreign,), {})(module)
    with pytest.raises(TypeError, match=r"no longer takes a PyMuPDF document .*doc\.tobytes\(\)"):
        call(doc)


@pytest.mark.parametrize("call", [
    st.classify_page_source, st.render_page_gray, lambda p: st.page_strikes(p, 0),
    lambda p: st.native_page_strikes(p, 0), lambda p: st.native_annot_strikes(p, 0),
], ids=["classify_page_source", "render_page_gray", "page_strikes", "native_page_strikes",
        "native_annot_strikes"])
def test_a_pymupdf_page_is_a_type_error(call):
    with pytest.raises(TypeError, match=r"no longer takes a PyMuPDF page .*open_pdf\(doc\.tobytes"):
        call(_pymupdf_like("Page"))


def test_a_real_pymupdf_document_and_page_are_type_errors():
    pymupdf = pytest.importorskip("pymupdf")
    with pymupdf.open(stream=_doc(), filetype="pdf") as doc:
        with pytest.raises(TypeError, match="PyMuPDF document"):
            st.detect_pdf(doc)
        with pytest.raises(TypeError, match="PyMuPDF page"):
            st.classify_page_source(doc[0])
        assert st.detect_pdf(doc.tobytes())["page_count"] == 2      # what the message says to do


def test_other_objects_where_a_page_or_document_is_due():
    with pytest.raises(TypeError, match="expected a page .* not int"):
        st.classify_page_source(42)
    with pytest.raises(TypeError, match="expected a document .* not bytes"):
        st.native_doc_strikes(_doc())


# ---- removed names and the removed method ---------------------------------------------------------

@pytest.mark.parametrize("name,module", [
    ("clean_markdown", st), ("native_markdown", st), ("strip_struck_markdown", st),
    ("native_flag_strikes", st), ("native_markdown", native), ("strip_struck_markdown", native),
    ("native_flag_strikes", native),
])
def test_removed_names_say_what_replaces_them(name, module):
    assert name not in getattr(module, "__all__", ())
    assert not hasattr(module, name)
    with pytest.raises(AttributeError, match=rf"{name} was removed in 0\.15\.0; use "):
        getattr(module, name)


def test_an_unknown_name_is_a_plain_attribute_error():
    with pytest.raises(AttributeError, match="has no attribute 'nothing_here'"):
        st.nothing_here


def test_the_extras_are_gone():
    pyproject = pathlib.Path(__file__).resolve().parents[1] / "pyproject.toml"
    if not pyproject.exists():
        pytest.skip("pyproject.toml is not beside the tests")
    text = pyproject.read_text(encoding="utf-8")
    section = text.split("[project.optional-dependencies]", 1)[1].split("\n[", 1)[0]
    extras = re.findall(r"(?m)^([A-Za-z0-9_-]+)\s*=", section)
    assert extras and "markdown" not in extras and "torch" not in extras


@pytest.mark.parametrize("call", [
    lambda d: st.strikethroughs_in_pdf(d, method="flag"),
    lambda d: st.detect_pdf(d, method="flag"),
    lambda d: st.native_doc_strikes(st.open_pdf(d), method="flag"),
    lambda d: st.page_strikes(st.open_pdf(d)[0], 0, "flag"),
], ids=["strikethroughs_in_pdf", "detect_pdf", "native_doc_strikes", "page_strikes"])
def test_method_flag_was_removed(call):
    with pytest.raises(ValueError, match="method 'flag' was removed in 0.15.0; use 'vector', "
                                         "'annot' or 'both'"):
        call(_doc())


def test_method_flag_is_refused_before_the_file_is_read():
    with pytest.raises(ValueError, match="'flag' was removed"):
        st.strikethroughs_in_pdf(b"not a pdf", method="flag")


def test_an_unknown_method_still_lists_the_methods():
    with pytest.raises(ValueError, match="use one of vector, annot, both"):
        st.strikethroughs_in_pdf(_doc(), method="strokes")
    assert native.METHODS == ("vector", "annot", "both")


def test_cli_refuses_method_flag(tmp_path, capsys):
    from pdf_strikethrough import __main__ as cli
    path = tmp_path / "a.pdf"
    path.write_bytes(_doc())
    with pytest.raises(SystemExit) as e:
        cli.main(["detect", str(path), "--method", "flag"])
    assert e.value.code == 1                 # the CLI's usage error (2 means OCR required)
    assert "invalid choice: 'flag'" in capsys.readouterr().err


def test_words_is_no_longer_an_argument():
    with st.open_pdf(_doc()) as doc:
        page = doc[0]
        for call in (lambda: st.classify_page_source(page, words=[]),
                     lambda: st.page_strikes(page, 0, words=[]),
                     lambda: st.native_page_strikes(page, 0, words=[]),
                     lambda: st.native_annot_strikes(page, 0, words=[])):
            with pytest.raises(TypeError, match="unexpected keyword argument 'words'"):
                call()


# ---- 'both' is vector plus annotations ------------------------------------------------------------

def test_both_is_vector_plus_annotations():
    with st.open_pdf(_doc(pages=1, annots=True)) as doc:
        page = doc[0]
        vector = st.page_strikes(page, 0, "vector")
        annot = st.page_strikes(page, 0, "annot")
        both = st.page_strikes(page, 0, "both")
    assert {r["tier"] for r in vector} == {"vector"}
    assert sorted((r["text"], r["annot_author"]) for r in annot) == [("deleted", "Ann"),
                                                                     ("struck", "Bo")]
    # every vector record is kept, with the forensics of an annotation over the same word
    by_text = {r["text"]: r for r in both}
    for r in vector:
        assert by_text[r["text"]]["tier"] == "vector"
    assert by_text["deleted"]["annot_author"] == "Ann"
    # a word only an annotation strikes comes from it (unless its appearance is drawn too, as
    # the vector detector then reads it), with its author either way
    assert by_text["struck"]["annot_author"] == "Bo"
    assert set(by_text) == {"deleted", "struck"}
    assert all(r["tier"] in ("vector", "annot") for r in both)
    words = st.detect_pdf(_doc(pages=1, annots=True), method="both")["words"]
    assert sorted(w["text"] for w in words if w["final"]) == ["deleted", "struck"]
