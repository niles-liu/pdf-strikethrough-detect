"""The PDFium graphics reader (`_graphics`): PyMuPDF's drawings, paint log, text trace and image
boxes, measured against PyMuPDF on synthetic pages, pinned here on small PDFs written byte by
byte."""
import math

import pypdfium2 as pdfium
import pypdfium2.raw as R
import pytest
from test_textlayer import FONTS, _Pdf

from pdf_strikethrough import _backend, _graphics, _textlayer, native

IMG = ("<< /Type /XObject /Subtype /Image /Width 2 /Height 2 /ColorSpace /DeviceGray "
       "/BitsPerComponent 8 /Length 4 >>\nstream\n\x00\xff\xff\x00\nendstream")


def _page(data, pno=0):
    return pdfium.PdfDocument(data)[pno]


def _read(content, **kw):
    return _graphics.PageGraphics(_page(_Pdf().build([content], **kw)))


def _form(pdf, content, matrix="1 0 0 1 0 0", extra=""):
    data = content.encode("latin-1")
    return pdf.add(f"<< /Type /XObject /Subtype /Form /BBox [0 0 612 792] /Matrix [{matrix}] "
                   f"{extra}/Length {len(data)} >>\nstream\n".encode() + data + b"\nendstream")


def _items(d):
    return [(it[0], *(tuple(round(v, 3) for v in x) for x in it[1:])) for it in d["items"]]


def test_a_filled_rect():
    g = _read("0 0 1 rg 100 600 200 2 re f")
    (d,) = g.drawings
    assert d["type"] == "f" and d["seqno"] == 0
    assert _items(d) == [("re", (100, 190, 300, 192))]
    assert tuple(d["rect"]) == (100, 190, 300, 192)
    assert d["fill"] == (0, 0, 1) and d["fill_opacity"] == 1
    assert d["color"] is None and d["width"] is None and d["stroke_opacity"] is None
    assert [k for k, _ in g.log] == ["fill-path"]


def test_fill_and_stroke_take_two_log_entries():
    g = _read("0 1 0 rg 1 0 0 RG 2 w 100 600 200 20 re B")
    (d,) = g.drawings
    assert d["type"] == "fs" and d["width"] == 2 and d["color"] == (1, 0, 0)
    assert g.log == [("fill-path", (100, 172, 300, 192)), ("stroke-path", (99, 171, 301, 193))]


@pytest.mark.parametrize("path, kinds", [
    ("100 600 m 300 600 l 300 602 l 100 602 l h", ["re"]),            # first edge horizontal
    ("300 602 m 100 602 l 100 600 l 300 600 l h", ["re"]),
    ("100 602 m 100 600 l 300 600 l 300 602 l h", ["l"] * 4),         # first edge vertical
    ("100 600 m 300 600 l 300 602 l 100 602 l", ["l"] * 3),           # not closed
    ("100 600 m 300 600 l 300 602 l 100 602 l 100 600 l", ["l"] * 4),  # back to start, not closed
    ("100 600 m 300 600 l 300 600 l 300 602 l 100 602 l h", ["re"]),  # a repeated point
    ("100 600 200 0 re", ["re"]),                                     # no height
    ("100 600 m 300 610 l 299 612 l 99 602 l h", ["l"] * 4),          # not axis-aligned
])
def test_when_a_subpath_is_a_rect(path, kinds):
    (d,) = _read(path + " f").drawings
    assert [it[0] for it in d["items"]] == kinds


def test_a_rect_under_a_rotation_is_four_lines_and_under_a_flip_a_rect():
    (d,) = _read("q 0.866 0.5 -0.5 0.866 300 300 cm 0 0 200 2 re f Q").drawings
    assert [it[0] for it in d["items"]] == ["l"] * 4
    assert _items(d)[-1][2] == _items(d)[0][1]          # the closing line ends at the start
    (d,) = _read("q 1 0 0 -1 0 792 cm 100 100 200 2 re f Q").drawings
    assert _items(d) == [("re", (100, 100, 300, 102))]


def test_a_line_to_the_current_point_is_dropped_unless_it_follows_the_moveto():
    (d,) = _read("2 w 100 500 m 100 500 l S").drawings
    assert _items(d) == [("l", (100, 292), (100, 292))]
    (d,) = _read("100 600 m 300 600 l 300 600 l 100 600 l h f").drawings
    assert _items(d) == [("l", (100, 192), (300, 192)), ("l", (300, 192), (100, 192))]


def test_a_closed_subpath_ends_with_its_closing_line():
    (d,) = _read("100 500 m 300 500 l 300 520 l s").drawings
    assert _items(d) == [("l", (100, 292), (300, 292)), ("l", (300, 292), (300, 272)),
                         ("l", (300, 272), (100, 292))]


def test_curves_keep_their_control_points_in_the_box():
    (d,) = _read("100 500 m 150 501 250 499 300 500 c S").drawings
    assert _items(d) == [("c", (100, 292), (150, 291), (250, 293), (300, 292))]
    assert tuple(d["rect"]) == (100, 291, 300, 293)


def test_v_and_y_curves():
    (d,) = _read("100 500 m 150 510 300 500 v 350 520 400 500 y S").drawings
    assert _items(d) == [("c", (100, 292), (100, 292), (150, 282), (300, 292)),
                         ("c", (300, 292), (350, 272), (400, 292), (400, 292))]


@pytest.mark.parametrize("cm, width", [("2 0 0 2 0 0", 2), ("3 0 0 1 0 0", math.sqrt(3)),
                                       ("1 0 1 1 0 0", 1)])
def test_width_scales_with_the_square_root_of_the_determinant(cm, width):
    (d,) = _read(f"q {cm} cm 1 w 50 250 m 150 250 l S Q").drawings
    assert d["width"] == pytest.approx(width, abs=1e-5)


def test_a_path_that_only_clips_is_not_a_drawing():
    assert [d["type"] for d in _read("q 100 600 50 50 re W n 80 610 200 2 re f Q").drawings] \
        == ["f"]
    assert [d["type"] for d in _read("q 100 600 50 50 re W S 80 610 200 2 re f Q").drawings] \
        == ["s", "f"]
    assert _read("100 500 m 300 500 l n").drawings == []


def test_opacity_and_colors_are_pdfiums_eight_bits():
    (d,) = _read("/A gs 0.5 g 1 0 0 RG 100 600 200 20 re B",
                 gstates="/A << /CA 0.3 /ca 0.6 >>").drawings
    assert d["fill"] == (128 / 255,) * 3 and d["fill_opacity"] == 153 / 255
    assert d["stroke_opacity"] == 77 / 255


def test_coordinates_are_relative_to_the_crop_box_and_unrotated():
    pdf = _Pdf()
    data = pdf.build([("100 600 200 2 re f", "/CropBox [50 100 562 742] /Rotate 90")])
    (d,) = _graphics.PageGraphics(_page(data)).drawings
    assert tuple(d["rect"]) == (50, 140, 250, 142)


def test_forms_are_read_where_they_are_drawn():
    pdf = _Pdf()
    inner = _form(pdf, "0 0 50 2 re f", "1 0 0 1 10 10")
    outer = _form(pdf, "/I Do 0 0 m 50 0 l S", "1 0 0 1 100 500",
                  extra=f"/Resources << /XObject << /I {inner} 0 R >> >> ")
    data = pdf.build(["q 1 0 0 1 0 -100 cm /F Do Q /F Do"], xobjects=f"/F {outer} 0 R")
    g = _graphics.PageGraphics(_page(data))
    assert [tuple(d["rect"]) for d in g.drawings] == [
        (110, 380, 160, 382), (100, 392, 150, 392), (110, 280, 160, 282), (100, 292, 150, 292)]
    assert [d["seqno"] for d in g.drawings] == [0, 1, 2, 3]


def test_text_and_drawings_share_one_count():
    content = ("BT /H 12 Tf 100 700 Td (Hello) Tj ET 100 702 m 140 702 l S "
               "BT /H 12 Tf 3 Tr 100 650 Td (Hidden) Tj ET "
               "BT /H 12 Tf 7 Tr 100 600 Td (Clip) Tj ET 1 Tr BT /H 12 Tf 100 550 Td (Out) Tj ET")
    data = _Pdf().build([content])
    page = _page(data)
    g = _graphics.PageGraphics(page)
    assert [k for k, _ in g.log] == ["fill-text", "stroke-path", "ignore-text", "stroke-text"]
    assert [d["seqno"] for d in g.drawings] == [1]
    trace = g.text_trace(_textlayer.TextLayer(page))
    assert [(s["seqno"], s["type"], s["opacity"]) for s in trace] == [(0, 0, 1), (2, 3, 1),
                                                                      (3, 1, 1)]
    assert "".join(chr(c[0]) for c in trace[0]["chars"]) == "Hello"
    x0, y0, x1, y1 = trace[0]["chars"][0][3]
    assert 99 < x0 < x1 < 110 and 78 < y0 < 92 < y1 < 96     # the baseline is at 92


def test_images_and_shadings_are_image_boxes():
    pdf = _Pdf()
    im = pdf.add(IMG.encode("latin-1"))
    sh = pdf.add("<< /ShadingType 2 /ColorSpace /DeviceRGB /Coords [0 0 100 0] /Function "
                 "<< /FunctionType 2 /Domain [0 1] /C0 [1 0 0] /C1 [0 0 1] /N 1 >> >>")
    content = ("q 100 0 0 50 200 400 cm /Im Do Q "
               "q 100 0 0 50 200 300 cm BI /W 2 /H 2 /CS /G /BPC 8 ID \x00\xff\xff\x00 EI Q "
               "q 100 600 200 20 re W n /Sh0 sh Q")
    data = pdf.build([content], xobjects=f"/Im {im} 0 R").replace(
        b"/Font <<", f"/Shading << /Sh0 {sh} 0 R >> /Font <<".encode())
    g = _graphics.PageGraphics(_page(data))
    assert [tuple(round(v, 3) for v in b) for b in g.images] == [
        (200, 342, 300, 392), (200, 442, 300, 492), (100, 172, 300, 192)]
    assert [k for k, _ in g.log] == ["fill-image", "fill-image", "fill-shade"]
    assert g.drawings == []


def test_a_shading_pattern_fill_reads_as_a_white_fill():
    """A known difference: MuPDF reports no drawing and an image box (a shading)."""
    pdf = _Pdf()
    sh = pdf.add("<< /ShadingType 2 /ColorSpace /DeviceRGB /Coords [0 0 100 0] /Function "
                 "<< /FunctionType 2 /Domain [0 1] /C0 [1 0 0] /C1 [0 0 1] /N 1 >> >>")
    pat = pdf.add(f"<< /PatternType 2 /Shading {sh} 0 R >>")
    data = pdf.build(["/Pattern cs /P0 scn 100 600 200 20 re f"]).replace(
        b"/Font <<", f"/Pattern << /P0 {pat} 0 R >> /Font <<".encode())
    (d,) = _graphics.PageGraphics(_page(data)).drawings
    assert d["fill"] == (1, 1, 1)


def test_the_backend_switch_reads_the_page_through_pdfium(monkeypatch):
    """A struck word reads the same through either library, paint order included."""
    import pymupdf
    content = ("BT /H 12 Tf 100 700 Td (Struck) Tj ET 1 0 0 RG 99 704 m 140 704 l S "
               "1 g 98 640 50 30 re f BT /H 12 Tf 100 650 Td (Covered) Tj ET")
    data = _Pdf().build([content])
    found = {}
    for lib in ("mupdf", "pdfium"):
        monkeypatch.setattr(_backend, "GRAPHICS_LIBRARY", lib)
        page = _backend.Page(pymupdf.open(stream=data, filetype="pdf")[0])
        recs = native.page_strikes(page, 0)
        found[lib] = [(r["text"], r["coverage"]) for r in recs]
        assert page.has_drawings()
        assert [k for k, _ in page.paint_log()] == [
            "fill-text", "stroke-path", "fill-path", "fill-text"]
    assert found["pdfium"] == found["mupdf"] == [("Struck", 1.0)]


# ---- annotations: MuPDF paints their appearances after the page's content ----------------------
PAGE_TEXT = "BT /H 12 Tf 100 700 Td (page text) Tj ET"
LINE = "0 0 1 RG 1 w 0 5 m 100 5 l S"                 # across a 100 x 10 appearance
BOX = "1 0 0 rg 0 0 100 10 re f"


def _words_ap(text):
    return f"BT /H 10 Tf 2 2 Td ({text}) Tj ET"


def _annotated(annots, content=PAGE_TEXT, page_extra=""):
    """One page with annotations, each a dict: ``sub`` (subtype), ``rect`` (default 100 650 200
    660), ``flags`` (default 4, Print), ``ap`` (its appearance stream's content, or None for
    none), ``bbox`` and ``matrix`` (the appearance's; default its /Rect's size at the origin),
    ``extra`` (more of its dictionary)."""
    pdf = _Pdf()
    font = pdf.add(FONTS["H"])
    ids = []
    for a in annots:
        x0, y0, x1, y1 = a.get("rect", (100, 650, 200, 660))
        body = f"<< /Type /Annot /Subtype /{a['sub']} /Rect [{x0} {y0} {x1} {y1}] "
        body += f"/F {a.get('flags', 4)} "
        if a.get("ap") is not None:
            bbox = a.get("bbox", f"0 0 {x1 - x0} {y1 - y0}")
            form = (f"/Type /XObject /Subtype /Form /BBox [{bbox}] "
                    + (f"/Matrix [{a['matrix']}] " if "matrix" in a else "")
                    + f"/Resources << /Font << /H {font} 0 R >> >> ")
            body += f"/AP << /N {pdf.stream(a['ap'], form)} 0 R >> "
        ids.append(pdf.add(body + a.get("extra", "") + ">>"))
    refs = "/Annots [" + " ".join(f"{i} 0 R" for i in ids) + "] "
    return pdf.build([(content, refs + page_extra)], fonts={"H": font})


def _flattened(data):
    """The page as MuPDF paints it (its source page kept alive too), or None."""
    page = _page(data)
    return _graphics.flattened(page, 0, _graphics.new_document()), page


def test_annotation_appearances_are_drawn_after_the_page_and_left_off_the_page_itself():
    data = _annotated([dict(sub="StrikeOut", ap=LINE),
                       dict(sub="FreeText", rect=(100, 600, 200, 612), ap=_words_ap("free text"))])
    copy, page = _flattened(data)
    g = _graphics.PageGraphics(copy)
    assert [k for k, _ in g.log] == ["fill-text", "stroke-path", "fill-text"]
    (d,) = g.drawings
    assert d["seqno"] == 1 and tuple(d["rect"]) == (100, 137, 200, 137)
    layer = _textlayer.TextLayer(copy)
    assert [w[4] for w in layer.words()] == ["page", "text", "free", "text"]
    assert [s["seqno"] for s in g.text_trace(layer)] == [0, 2]
    # the page itself keeps its annotations and paints none of them
    assert R.FPDFPage_GetAnnotCount(page.raw) == 2
    assert [k for k, _ in _graphics.PageGraphics(page).log] == ["fill-text"]


@pytest.mark.parametrize("annot", [
    dict(sub="StrikeOut", ap=LINE, flags=4 | 2),           # Hidden
    dict(sub="StrikeOut", ap=LINE, flags=4 | 32),          # NoView
    dict(sub="StrikeOut", ap=LINE, flags=4 | 32 | 256),    # NoView, ToggleNoView
    dict(sub="StrikeOut", ap=LINE, flags=4 | 1),           # Invisible
    dict(sub="Link", ap=BOX),
    dict(sub="Popup", ap=BOX),
])
def test_annotations_mupdf_does_not_paint(annot):
    assert _flattened(_annotated([annot]))[0] is None
    copy, _ = _flattened(_annotated([annot, dict(sub="Square", rect=(100, 600, 200, 610), ap=BOX)]))
    assert [(d["type"], tuple(d["rect"])) for d in _graphics.PageGraphics(copy).drawings] == [
        ("f", (100, 182, 200, 192))]


@pytest.mark.parametrize("annot", [
    dict(sub="Square", rect=(100, 600, 200, 620), ap="1 w 0 0 m 50 0 l 50 10 l S",
         bbox="0 0 50 10"),                                 # scaled up to the /Rect
    dict(sub="Square", rect=(100, 600, 200, 620), ap="1 w 0 0 m 20 0 l 20 100 l S",
         bbox="0 0 20 100", matrix="0 1 -1 0 0 0"),         # turned, then fitted
    dict(sub="Square", rect=(100, 600, 200, 620), ap="1 w 30 40 m 130 40 l 130 60 l S",
         bbox="30 40 130 60"),                              # a box off the origin
])
def test_an_appearance_is_fitted_to_its_rect(annot):
    copy, _ = _flattened(_annotated([annot]))
    (d,) = _graphics.PageGraphics(copy).drawings
    assert tuple(round(v, 3) for v in d["rect"]) == (100, 172, 200, 192)


def test_widgets_are_painted_after_the_other_annotations():
    field = "/FT /Tx /T (f{}) "
    data = _annotated([dict(sub="Widget", ap=_words_ap("one"), extra=field.format(1)),
                       dict(sub="StrikeOut", rect=(100, 630, 200, 640), ap=LINE),
                       dict(sub="Widget", rect=(100, 610, 200, 620), ap=_words_ap("two"),
                            extra=field.format(2)),
                       dict(sub="Square", rect=(100, 590, 200, 600), ap=BOX)])
    copy, _ = _flattened(data)
    g = _graphics.PageGraphics(copy)
    assert [k for k, _ in g.log] == ["fill-text", "stroke-path", "fill-path", "fill-text",
                                     "fill-text"]
    layer = _textlayer.TextLayer(copy)
    assert [("".join(chr(c[0]) for c in s["chars"]), s["seqno"])
            for s in g.text_trace(layer)] == [("page text", 0), ("one", 3), ("two", 4)]


def test_an_annotation_without_an_appearance_gets_pdfiums_where_it_makes_one():
    """A known difference: MuPDF makes its own (this line 4/7 down and 0.625 wide), and one
    for a Line too."""
    quads = "/QuadPoints [100 660 200 660 100 650 200 650] /C [1 0 0] "
    copy, _ = _flattened(_annotated([dict(sub="StrikeOut", extra=quads)]))
    (d,) = _graphics.PageGraphics(copy).drawings
    assert (tuple(d["rect"]), d["width"], d["color"]) == ((100, 137, 200, 137), 1, (1, 0, 0))
    into = _graphics.new_document()
    line = _annotated([dict(sub="Line", extra="/L [100 655 200 655] /C [1 0 0] ")])
    assert _graphics.flattened(_page(line), 0, into) is None
    assert len(into) == 0                                   # the copy is not kept


def test_annotations_in_a_rotated_and_cropped_page_read_like_its_content():
    data = _annotated([dict(sub="FreeText", ap=_words_ap("free"))],
                      page_extra="/CropBox [50 60 562 742] /Rotate 90")
    copy, _ = _flattened(data)
    words = {w[4]: tuple(round(v, 2) for v in w[:4]) for w in _textlayer.TextLayer(copy).words()}
    assert words["page"] == (50, 29.1, 76.69, 45.59)
    assert words["free"] == (52, 79.25, 69.23, 92.99)


def test_the_backend_reads_annotations_as_mupdf_paints_them(monkeypatch):
    """Both libraries read the same annotated page alike: a struck word under a StrikeOut's
    appearance, a NoView one and a Link's appearance left out, widgets painted last."""
    import pymupdf
    content = PAGE_TEXT + " BT /H 12 Tf 100 600 Td (struck words) Tj ET"

    def strike(x0, x1, y=600, **kw):     # a red line 4 pt up, across the box
        return dict(sub="StrikeOut", rect=(x0, y, x1, y + 12),
                    ap=f"1 0 0 RG 1 w 0 4 m {x1 - x0} 4 l S", **kw)

    data = _annotated([dict(sub="Widget", rect=(300, 700, 400, 712), ap=_words_ap("field"),
                            extra="/FT /Tx /T (f1) "),
                       strike(99, 135),                              # over 'struck'
                       strike(100, 150, y=700, flags=4 | 32),        # NoView, over 'page text'
                       {**strike(140, 200), "sub": "Link"}],         # a Link's, over 'words'
                      content=content)
    seen = {}
    for lib in ("mupdf", "pdfium"):
        monkeypatch.setattr(_backend, "GRAPHICS_LIBRARY", lib)
        monkeypatch.setattr(_backend, "TEXT_LIBRARY", lib)
        page = _backend.Page(pymupdf.open(stream=data, filetype="pdf")[0])
        seen[lib] = ([k for k, _ in page.paint_log()], [w[4] for w in page.words()],
                     [(r["text"], r["coverage"]) for r in native.page_strikes(page, 0)])
    assert seen["pdfium"] == seen["mupdf"]
    assert seen["mupdf"] == (["fill-text", "fill-text", "stroke-path", "fill-text"],
                             ["page", "text", "struck", "words", "field"], [("struck", 1.0)])
