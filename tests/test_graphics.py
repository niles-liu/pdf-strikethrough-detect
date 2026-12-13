"""The PDFium graphics reader (`_graphics`): PyMuPDF's drawings, paint log, text trace and image
boxes, measured against PyMuPDF on synthetic pages, pinned here on small PDFs written byte by
byte."""
import math

import pypdfium2 as pdfium
import pytest
from test_textlayer import _Pdf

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
