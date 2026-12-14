"""A page's StrikeOut annotations (`_annots`, read with pypdf) and its geometry
(`_graphics.frame`, `page_rect`, `to_frame`) as `_backend.Page` gives them with
GRAPHICS_LIBRARY "pdfium": PyMuPDF's values, measured on synthetic pages, pinned here on small
PDFs written byte by byte."""
import pypdfium2 as pdfium
import pytest
from test_graphics import _annotated
from test_optional_content import _bar, _Layered

from pdf_strikethrough import _backend, _graphics

QP = "/QuadPoints [100 712 150 712 100 700 150 700 200 612 260 612 200 600 260 600] "
QUADS = [(100, 80), (150, 80), (100, 92), (150, 92), (200, 180), (260, 180), (200, 192),
         (260, 192)]


def _strike(extra="", flags=4, rect=(100, 600, 260, 712)):
    return dict(sub="StrikeOut", rect=rect, flags=flags, ap="0 0 1 RG 0 5 m 10 5 l S",
                extra=extra)


@pytest.fixture
def pdfium_page(monkeypatch):
    """Open a PDF's first page with the backend reading it through PDFium and pypdf."""
    for switch in ("TEXT_LIBRARY", "GRAPHICS_LIBRARY", "DOCUMENT_LIBRARY"):
        monkeypatch.setattr(_backend, switch, "pdfium")
    return lambda data: _backend.open_source(data)[0]


def _one(page):
    (annot,) = page.annotations("StrikeOut")
    return annot


def test_a_strikeouts_fields(pdfium_page):
    page = pdfium_page(_annotated([_strike(
        QP + "/C [1 0 0] /T (Alice) /NM (id-1) /M (D:20240102030405Z) "
        "/CreationDate (D:20240101000000+01'00') /Contents (hello)")]))
    a = _one(page)
    assert not a.hidden
    assert a.vertices == QUADS
    assert tuple(a.rect) == (100, 80, 260, 192)
    assert a.info == {"title": "Alice", "creationDate": "D:20240101000000+01'00'",
                      "modDate": "D:20240102030405Z", "id": "id-1"}
    assert a.stroke == [1.0, 0.0, 0.0]


@pytest.mark.parametrize("page_extra", ["/CropBox [50 60 562 742]",
                                        "/Rotate 90 /CropBox [50 60 562 742]",
                                        "/Rotate 270 /CropBox [50 60 562 742]"])
def test_coordinates_are_unrotated_from_the_crop_box(pdfium_page, page_extra):
    a = _one(pdfium_page(_annotated([_strike(QP)], page_extra=page_extra)))
    assert a.vertices == [(x - 50, y - 50) for x, y in QUADS]
    assert tuple(a.rect) == (50, 30, 210, 142)


def test_on_a_rotated_page_coordinates_round_as_mupdfs_do(pdfium_page):
    """Through the displayed frame and back, in single precision: the last bit can differ from
    subtracting directly (65.94630432128906 here). Measured against MuPDF on 480 random points."""
    data = _annotated([_strike("/QuadPoints [46.5723 334.8455 0 0 0 0 0 0] ")],
                      page_extra="/Rotate 270 /CropBox [-19.374 7.631 606.0 718.238] "
                                 "/MediaBox [-100 -100 900 900]")
    assert _one(pdfium_page(data)).vertices[0] == (65.94631958007812, 383.3924865722656)


@pytest.mark.parametrize("c, stroke", [
    ("[0.5]", [0.5]), ("[0 0.5 1]", [0.0, 0.5, 1.0]), ("[0 0 0 1]", [0.0, 0.0, 0.0, 1.0]),
    ("[0.1 0.25 0.8]", [0.10000000149011612, 0.25, 0.800000011920929]),   # single precision
    ("[2 -1 0.5]", [2.0, -1.0, 0.5]), ("[1 2]", [1.0, 2.0]), ("[/a 0 0]", [0.0, 0.0, 0.0]),
    ("[]", []), ("(red)", []), (None, []),
])
def test_the_stroke_color_is_c_as_stored(pdfium_page, c, stroke):
    a = _one(pdfium_page(_annotated([_strike("" if c is None else f"/C {c} ")])))
    assert a.stroke == stroke


@pytest.mark.parametrize("t, title", [
    ("<FEFF00C9006C00E8006E0065>", "\xc9l\xe8ne"),      # UTF-16
    ("(\\311l\\350ne)", "\xc9l\xe8ne"),                 # PDFDocEncoding
    ("<EFBBBFC3896C>", "\xc9l"),                        # UTF-8
    ("<EFBBBFFF41>", "\udcffA"),                        # UTF-8, a byte that is not valid in it
    ("<8090A0>", "•’€"),
    ("(a\\(b\\)c\\n)", "a(b)c\n"),
    ("5", ""), ("/name", ""), ("[1]", ""),
])
def test_text_strings(pdfium_page, t, title):
    assert _one(pdfium_page(_annotated([_strike(f"/T {t} ")]))).info["title"] == title


@pytest.mark.parametrize("flags, hidden", [
    (2, True), (32, True), (34, True), (1, False), (0, False), (68, False), (128, False),
    ("2.0", True), ("4.0", False)])
def test_hidden_and_noview_hide_it(pdfium_page, flags, hidden):
    a = _one(pdfium_page(_annotated([_strike(QP, flags=flags)])))
    assert a.hidden is hidden
    if hidden:
        assert (a.vertices, a.rect, a.info, a.stroke) == ([], None, {}, None)


def test_a_strikeout_hidden_by_its_optional_content_is_hidden(pdfium_page):
    """It paints nothing, so it strikes nothing (MuPDF lists it as shown)."""
    doc = _Layered()
    ap = doc.stream("/Type /XObject /Subtype /Form /BBox [0 0 50 12] ", "0 0 1 RG 0 5 m 50 5 l S")
    annots = [doc.add(f"<< /Type /Annot /Subtype /StrikeOut /Rect [100 700 150 712] /F 4 "
                      f"/OC {g} /QuadPoints [100 712 150 712 100 700 150 700] /AP << /N {ap} >> >>")
              for g in ("{g0}", "{g1}")]
    data = doc.build(_bar("pg", 700), page_extra=f"/Annots [{' '.join(annots)}]")
    assert [a.hidden for a in pdfium_page(data).annotations("StrikeOut")] == [True, False]


@pytest.mark.parametrize("quads, vertices", [
    ("", []),
    ("/QuadPoints [100 712 150 712 100 700] ", [(100, 80), (150, 80), (100, 92)]),
    ("/QuadPoints [100 712 150 712 100 /x 150 700] ", [(100, 80), (150, 80), (100, 792),
                                                         (150, 92)]),
    ("/QuadPoints [100 712 150] ", [(100, 80)]),
    ("/QuadPoints 5 ", []),
])
def test_quadpoints_in_pairs(pdfium_page, quads, vertices):
    assert _one(pdfium_page(_annotated([_strike(quads)]))).vertices == vertices


def test_an_inverted_rect_is_normalized(pdfium_page):
    assert tuple(_one(pdfium_page(_annotated([_strike(rect=(260, 712, 100, 600))]))).rect) == (
        100, 80, 260, 192)


def test_only_the_subtype_asked_for(pdfium_page):
    page = pdfium_page(_annotated([dict(sub="Highlight", ap=""), _strike(QP),
                                   dict(sub="Underline", ap="")]))
    assert [a.vertices for a in page.annotations("StrikeOut")] == [QUADS]
    assert len(page.annotations("Highlight")) == 1


def test_no_annotations(pdfium_page):
    assert pdfium_page(_annotated([])).annotations("StrikeOut") == []


@pytest.mark.parametrize("turns, frame, rect", [
    (0, (100.0, 80.0, 160.0, 92.0), (0.0, 0.0, 512.0, 682.0)),
    (90, (590.0, 100.0, 602.0, 160.0), (0.0, 0.0, 682.0, 512.0)),
    (180, (352.0, 590.0, 412.0, 602.0), (0.0, 0.0, 512.0, 682.0)),
    (270, (80.0, 352.0, 92.0, 412.0), (0.0, 0.0, 682.0, 512.0)),
    (-90, (80.0, 352.0, 92.0, 412.0), (0.0, 0.0, 682.0, 512.0)),
    (450, (590.0, 100.0, 602.0, 160.0), (0.0, 0.0, 682.0, 512.0)),
])
def test_page_geometry(pdfium_page, turns, frame, rect):
    page = pdfium_page(_annotated([], page_extra=f"/Rotate {turns} /CropBox [50 60 562 742]"))
    assert tuple(page.to_page_frame(100, 80, 160, 92)) == frame
    assert tuple(page.rect) == rect


def test_page_geometry_in_single_precision():
    """Measured against MuPDF on 4,800 random boxes: exact."""
    data = _annotated([], page_extra="/Rotate 90 /CropBox [50.3 60.7 562.11 742.9]")
    page = pdfium.PdfDocument(data)[0]
    fr = _graphics.frame(page)
    assert _graphics.page_rect(fr) == (0.0, 0.0, 682.2000122070312, 511.80999755859375)
    assert _graphics.to_frame(fr, 1.1, 2.2, 3.3, 4.4) == (
        677.7999877929688, 1.100000023841858, 680.0, 3.299999952316284)


# What PyMuPDF 1.28.2 read of the page below (its strikeouts, rect and frame), pinned
_NONE = {"title": "", "creationDate": "", "modDate": "", "id": ""}
_READ_BY_MUPDF = (
    [(False, [(89.5, 68.75), (139.5, 68.75), (89.5, 80.75), (139.5, 80.75), (189.5, 168.75),
              (249.5, 168.75), (189.5, 180.75), (249.5, 180.75)], (89.5, 68.75, 249.5, 180.75),
      {"title": "\u00c9", "creationDate": "", "modDate": "D:2024", "id": "n1"},
      [0.10000000149011612, 0.25, 0.800000011920929]),
     (False, [(89.87000274658203, 68.6400146484375), (140.39999389648438, 68.6400146484375),
              (89.87000274658203, 80.25), (140.39999389648438, 80.25)], (89.0, 67.625, 141.25, 81.5),
      _NONE, [0.0, 0.0, 0.0, 1.0]),
     (True, [], None, {}, None),
     (False, [], (289.79998779296875, 359.8500061035156, 339.6000061035156, 380.04998779296875),
      _NONE, [])],
    (0.0, 0.0, 760.5, 589.625),
    (20.700000762939453, 559.5250244140625, 40.900001525878906, 579.3250122070312))


def test_the_backend_reads_strikeouts_and_geometry_as_mupdf_does(pdfium_page):
    data = _annotated([_strike(QP + "/C [0.1 0.25 0.8] /T <FEFF00C9> /NM (n1) /M (D:2024)"),
                       _strike("/QuadPoints [100.37 712.11 150.9 712.11 100.37 700.5 150.9 "
                               "700.5] /C [0 0 0 1] ", rect=(99.5, 699.25, 151.75, 713.125)),
                       _strike(QP, flags=32), _strike(rect=(300.3, 400.7, 350.1, 420.9))],
                      page_extra="/Rotate 270 /CropBox [10.5 20.25 600.125 780.75]")
    page = pdfium_page(data)
    seen = ([(a.hidden, a.vertices, None if a.rect is None else tuple(a.rect),
              a.info and {k: a.info[k] for k in ("title", "creationDate", "modDate", "id")},
              a.stroke)
             for a in page.annotations("StrikeOut")],
            tuple(page.rect), tuple(page.to_page_frame(10.3, 20.7, 30.1, 40.9)))
    assert seen == _READ_BY_MUPDF
