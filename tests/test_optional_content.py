"""Optional content hidden when a document opens (`_optional_content`): left out of what PDFium
reads, as MuPDF leaves it out, by the PDF specification's rules (MuPDF departs from them for some
membership dictionaries and for /Intent; those cases pin the specification). Small PDFs written
byte by byte."""
import pypdfium2 as pdfium
import pypdfium2.raw as R
import pytest
from test_textlayer import FONTS, _Pdf

from pdf_strikethrough import _backend, _graphics, _optional_content, _textlayer

IMG = ("<< /Type /XObject /Subtype /Image /Width 1 /Height 1 /ColorSpace /DeviceGray "
       "/BitsPerComponent 8 {oc}/Length 1 >>\nstream\n\x80\nendstream")
END = b"\nendstream"


def _bar(word, y):
    """A bar and a word at height `y`."""
    return f"100 {y} 200 2 re f BT /H 10 Tf 320 {y} Td ({word}) Tj ET "


def _oc(name, inner, tag="OC"):
    """`inner` in a marked-content section tagged `tag` whose property list is `name`."""
    return f"/{tag} /{name} BDC {inner}EMC "


class _Layered:
    """A one-page PDF with optional content groups (G0, G1, ...: one per entry of `groups`, the
    entries their extra keys), named P0, P1, ... in the page's /Properties. In the bodies given,
    ``{g0}``, ``{g1}``, ... stand for the groups' references."""

    def __init__(self, groups=("", "")):
        self.pdf = _Pdf()
        self.g = {f"g{i}": f"{self.pdf.add(f'<< /Type /OCG /Name (G{i}) {extra}>>')} 0 R"
                  for i, extra in enumerate(groups)}
        self.font = self.pdf.add(FONTS["H"])

    def add(self, body):
        """Add an object (a dict body with ``{g0}`` placeholders); its reference."""
        return f"{self.pdf.add(body.format(**self.g))} 0 R"

    def stream(self, head, data):
        """Add a stream: `head` the dict's entries (with placeholders); its reference."""
        data = data.encode("latin-1")
        body = f"<< {head.format(**self.g)}/Length {len(data)} >>\nstream\n".encode()
        return f"{self.pdf.add(body + data + END)} 0 R"

    def form(self, content, oc=None, xobjects=""):
        oc = "" if oc is None else f"/OC {oc} "
        return self.stream(f"/Type /XObject /Subtype /Form /BBox [0 0 612 792] {oc}/Resources "
                           f"<< /Font << /H {self.font} 0 R >> {xobjects}>> ", content)

    def image(self, oc=None):
        return self.add(IMG.format(oc="" if oc is None else f"/OC {oc} "))

    def build(self, content, d="/OFF [{g0}]", props=None, xobjects="", page_extra="",
              listed=None):
        """The PDF: `d` the default configuration's entries, `props` extra /Properties
        entries (a value a dict body is added as an object), `listed` the groups /OCGs lists
        (default all)."""
        entries = {f"P{i}": ref for i, ref in enumerate(self.g.values())}
        for name, body in (props or {}).items():
            entries[name] = self.add(body) if body.startswith("<<") else body.format(**self.g)
        listed = list(self.g) if listed is None else listed
        catalog = (f"/OCProperties << /OCGs [{' '.join(self.g[k] for k in listed)}] "
                   f"/D << {d.format(**self.g)} >> >> ")
        return self.pdf.build([(content, page_extra)], fonts={"H": self.font},
                              xobjects=xobjects.format(**self.g),
                              props=" ".join(f"/{k} {v}" for k, v in entries.items()),
                              catalog=catalog)


def _read(data):
    """(words, paint log kinds, image boxes) PDFium reads from the page as MuPDF shows it."""
    copy = _optional_content.visible_copy(data)
    page = pdfium.PdfDocument(data if copy is None else copy)[0]
    if copy is not None:
        _optional_content.drop_hidden(page.raw)
    graphics = _graphics.PageGraphics(page)
    return ([w[4] for w in _textlayer.TextLayer(page).words()], [k for k, _ in graphics.log],
            graphics.images)


def _words(data):
    return _read(data)[0]


TWO = _oc("P0", _bar("aa", 700)) + _oc("P1", _bar("bb", 650)) + _bar("pg", 600)
ALL = ["aa", "bb", "pg"]
VIEW_OFF = "/Usage << /View << /ViewState /OFF >> >> "


@pytest.mark.parametrize("d, extra, words", [
    ("/OFF [{g1}]", "", ["aa", "pg"]),
    ("/BaseState /OFF /ON [{g0}]", "", ["aa", "pg"]),
    ("/BaseState /Unchanged /OFF [{g1}]", "", ["aa", "pg"]),
    ("/OFF []", "", ALL),
    ("", "", ALL),
    ("/AS [<< /Event /View /Category [/View] /OCGs [{g1}] >>]", VIEW_OFF, ["aa", "pg"]),
    ("/AS [<< /Event /Print /Category [/View] /OCGs [{g1}] >>]", VIEW_OFF, ALL),
    ("/AS [<< /Event /View /Category [/Zoom] /OCGs [{g1}] >>]", VIEW_OFF, ALL),
    # a group whose intent the configuration does not consider counts as ON (MuPDF: OFF)
    ("/OFF [{g1}]", "/Intent /Design ", ALL),
    ("/Intent /All /OFF [{g1}]", "/Intent /Design ", ["aa", "pg"]),
    ("/Intent [/View /Design] /OFF [{g1}]", "/Intent /Design ", ["aa", "pg"]),
    ("/OFF [{g1}]", "/Intent [/Design /View] ", ["aa", "pg"]),
])
def test_which_groups_the_default_configuration_hides(d, extra, words):
    doc = _Layered(groups=("", extra))
    got, log, _ = _read(doc.build(TWO, d=d))
    assert got == words
    assert len(log) == 2 * len(words)


def test_a_group_the_document_does_not_list_counts_as_on():
    assert _words(_Layered().build(TWO, d="/OFF [{g0} {g1}]", listed=["g0"])) == ["bb", "pg"]


@pytest.mark.parametrize("content, d, words", [
    (_oc("P0", _bar("aa", 700) + _oc("P1", _bar("bb", 650))), "/OFF [{g0}]", []),
    (_oc("P0", _bar("aa", 700) + _oc("P1", _bar("bb", 650))), "/OFF [{g1}]", ["aa"]),
    (_oc("P9", _bar("aa", 700)), "/OFF [{g0}]", ["aa"]),                 # not in /Properties
    (_oc("P0", _bar("aa", 700), tag="Span"), "/OFF [{g0}]", ["aa"]),     # not an /OC section
    ("/Span << /ActualText (x) >> BDC " + _oc("P0", _bar("aa", 700)) + "EMC ",
     "/OFF [{g0}]", []),
])
def test_marked_content_sections(content, d, words):
    assert _words(_Layered().build(content, d=d)) == words


def test_state_set_in_hidden_content_still_applies():
    """Hidden text still moves the text position, and a matrix or color set in hidden content
    applies after it, as MuPDF runs it."""
    content = ("BT /H 10 Tf 100 700 Td " + _oc("P0", "(hidden) Tj ") + "(seen) Tj ET "
               + _oc("P0", "2 0 0 2 0 0 cm 1 0 0 rg ") + "50 50 10 10 re f")
    copy = _optional_content.visible_copy(_Layered().build(content))
    page = pdfium.PdfDocument(copy)[0]
    assert _optional_content.drop_hidden(page.raw) == 1
    words = _textlayer.TextLayer(page).words()
    assert [w[4] for w in words] == ["seen"]
    assert round(words[0][0], 2) == 130.02          # 100 + the width of 'hidden'
    (drawing,) = _graphics.PageGraphics(page).drawings
    assert drawing["rect"] == (100, 672, 120, 692)
    assert drawing["fill"] == (1, 0, 0)


AB = "[{g0} {g1}]"          # G0 ON, G1 OFF below


@pytest.mark.parametrize("ocmd, shown", [
    ("/OCGs " + AB, True),                      # /P /AnyOn by default
    ("/OCGs [{g1}] /P /AnyOn", False),
    ("/OCGs " + AB + " /P /AllOn", False),      # MuPDF: shown
    ("/OCGs [{g0}] /P /AllOn", True),
    ("/OCGs " + AB + " /P /AnyOff", True),      # MuPDF: hidden
    ("/OCGs [{g0}] /P /AnyOff", False),
    ("/OCGs [{g1}] /P /AllOff", True),
    ("/OCGs " + AB + " /P /AllOff", False),
    ("/OCGs {g1}", False),                      # one group, not in an array
    ("", True),                                 # no groups: no effect
    ("/OCGs [null]", True),
    # a visibility expression wins over /OCGs and /P (MuPDF shows the content for any /VE)
    ("/OCGs [{g1}] /VE [/Not {g1}]", True),
    ("/OCGs [{g0}] /VE [/And {g0} {g1}]", False),
    ("/OCGs [{g1}] /VE [/Or {g0} {g1}]", True),
    ("/OCGs [{g1}] /VE [/And {g0} [/Not {g1}]]", True),
    ("/OCGs [{g0}] /VE [/Not {g0}]", False),
    ("/OCGs [{g1}] /VE [/Xor {g0}]", False),    # not valid: /OCGs and /P decide
    ("/OCGs [{g1}] /VE [/Not {g0} {g1}]", False),
])
def test_membership_dictionaries_follow_the_specification(ocmd, shown):
    doc = _Layered()
    data = doc.build(_oc("M", _bar("mm", 700)) + _bar("pg", 600), d="/OFF [{g1}]",
                     props={"M": f"<< /Type /OCMD {ocmd} >>"})
    assert _words(data) == (["mm", "pg"] if shown else ["pg"])


def test_a_membership_dictionary_can_hide_content_with_every_group_on():
    doc = _Layered()
    data = doc.build(_oc("M", _bar("mm", 700)) + _bar("pg", 600), d="",
                     props={"M": "<< /Type /OCMD /OCGs [{g0} {g1}] /P /AllOff >>"})
    assert _words(data) == ["pg"]


def test_hidden_xobjects_are_left_out():
    doc = _Layered()
    inner = doc.form("BT /H 10 Tf 0 20 Td (inner) Tj ET")
    hidden_form = doc.form("0 0 50 2 re f BT /H 10 Tf 0 0 Td (form) Tj ET /G Do", oc="{g0}",
                           xobjects=f"/XObject << /G {inner} >> ")
    shown_form = doc.form("BT /H 10 Tf 0 0 Td (shown) Tj ET", oc="{g1}")
    content = (_bar("pg", 700) + "q 1 0 0 1 100 300 cm /F0 Do Q q 1 0 0 1 100 200 cm /F1 Do Q "
               "q 50 0 0 50 300 400 cm /I0 Do Q q 50 0 0 50 300 100 cm /I1 Do Q")
    data = doc.build(content, d="/OFF [{g0}]", xobjects=(
        f"/F0 {hidden_form} /F1 {shown_form} /I0 {doc.image('{g0}')} /I1 {doc.image('{g1}')}"))
    words, log, images = _read(data)
    assert words == ["pg", "shown"]
    assert log == ["fill-path", "fill-text", "fill-text", "fill-image"]
    assert images == [(300, 642, 350, 692)]


def test_a_form_drawn_in_hidden_content_is_left_out_whole():
    doc = _Layered()
    inner = doc.form("BT /H 10 Tf 0 20 Td (inner) Tj ET")
    form = doc.form("0 0 50 2 re f BT /H 10 Tf 0 0 Td (form) Tj ET /G Do",
                    xobjects=f"/XObject << /G {inner} >> ")
    data = doc.build(_bar("pg", 700) + _oc("P0", "q 1 0 0 1 100 300 cm /F0 Do Q ")
                     + "q 1 0 0 1 100 200 cm /F0 Do Q", xobjects=f"/F0 {form}")
    assert _words(data) == ["pg", "form", "inner"]


def _square(doc, oc=None, ap_content="0 0 1 RG 0 5 m 100 5 l S", ap_props=""):
    ap = doc.stream("/Type /XObject /Subtype /Form /BBox [0 0 100 10] /Resources << /Font "
                    f"<< /H {doc.font} 0 R >> {ap_props}>> ", ap_content)
    oc = "" if oc is None else f"/OC {oc} "
    return doc.add(f"<< /Type /Annot /Subtype /Square /Rect [100 200 200 210] /F 4 {oc}"
                   f"/AP << /N {ap} >> >>")


def test_hidden_annotations_are_taken_out_of_the_copy():
    doc = _Layered()
    annots = [_square(doc, "{g0}"), _square(doc, "{g1}"), _square(doc)]
    data = doc.build(_bar("pg", 700), page_extra=f"/Annots [{' '.join(annots)}]")
    copy = _optional_content.visible_copy(data)
    page = pdfium.PdfDocument(copy)[0]
    assert R.FPDFPage_GetAnnotCount(page.raw) == 2
    assert R.FPDFPage_GetAnnotCount(pdfium.PdfDocument(data)[0].raw) == 3


def test_no_copy_when_nothing_is_hidden():
    assert _optional_content.visible_copy(_Pdf().build([_bar("pg", 700)])) is None
    doc = _Layered()
    assert _optional_content.visible_copy(doc.build(TWO, d="/OFF []")) is None
    assert _optional_content.visible_copy(b"%PDF-1.7\nnot a pdf") is None


def test_the_copy_is_an_update_that_keeps_the_original_bytes():
    data = _Layered().build(TWO)
    copy = _optional_content.visible_copy(data)
    assert copy.startswith(data) and len(copy) > len(data)


def test_the_copy_reads_a_file_path(tmp_path):
    data = _Layered().build(TWO)
    path = tmp_path / "layers.pdf"
    path.write_bytes(data)
    assert _optional_content.visible_copy(str(path)) == _optional_content.visible_copy(data)


def test_the_backend_leaves_hidden_content_out_as_mupdf_does(monkeypatch):
    """Both libraries read alike a page with a hidden section, a hidden form, a hidden image, a
    hidden annotation and an annotation whose appearance has a hidden section."""
    import pymupdf
    doc = _Layered()
    form = doc.form("0 0 50 2 re f BT /H 10 Tf 0 0 Td (form) Tj ET", oc="{g0}")
    annots = [_square(doc, "{g0}"),
              _square(doc, ap_content=_oc("Q", "0 0 1 RG 0 5 m 100 5 l S ")
                      + "BT /H 8 Tf 0 0 Td (note) Tj ET",
                      ap_props="/Properties << /Q {g0} >> ")]
    content = (TWO + "q 1 0 0 1 100 300 cm /F0 Do Q q 50 0 0 50 300 400 cm /I0 Do Q "
               "q 50 0 0 50 300 100 cm /I1 Do Q")
    data = doc.build(content, d="/OFF [{g0}]", page_extra=f"/Annots [{' '.join(annots)}]",
                     xobjects=f"/F0 {form} /I0 {doc.image('{g0}')} /I1 {doc.image('{g1}')}")
    seen = {}
    for lib in ("mupdf", "pdfium"):
        monkeypatch.setattr(_backend, "GRAPHICS_LIBRARY", lib)
        monkeypatch.setattr(_backend, "TEXT_LIBRARY", lib)
        page = _backend.Page(pymupdf.open(stream=data, filetype="pdf")[0])
        seen[lib] = ([k for k, _ in page.paint_log()], [w[4] for w in page.words()],
                     [tuple(round(v) for v in b) for b in page.image_boxes()],
                     len(page.drawings()))
    assert seen["pdfium"] == seen["mupdf"]
    assert seen["mupdf"] == (["fill-path", "fill-text", "fill-path", "fill-text", "fill-image",
                              "fill-text"], ["bb", "pg", "note"], [(300, 642, 350, 692)], 2)
