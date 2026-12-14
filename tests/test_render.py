"""Rendering through PDFium (`_graphics.pixmap_size`, `render`, `_gray`): MuPDF's pixmap sizes
and placement, its gray conversion, and what a render draws (annotations, hidden optional
content), measured against PyMuPDF and pinned here on PDFs written byte by byte."""
import numpy as np
import pymupdf
import pytest
from test_textlayer import _Pdf

from pdf_strikethrough import _backend, _graphics

BAR = "0 g 100 600 200 20 re f "


def _page(content=BAR, page_extra="", media="[0 0 612 792]", annots=""):
    pdf = _Pdf()
    extra = page_extra
    if annots:
        extra += f" /Annots [{annots}]"
    return pdf.build([(content, extra)], media=media)


@pytest.fixture
def both():
    """``(mupdf page, pdfium page)`` of a PDF, both read through the backend."""
    def pages(data):
        mu = _backend.Page(pymupdf.open(stream=data, filetype="pdf")[0])
        pd = _backend.Page(pymupdf.open(stream=data, filetype="pdf")[0])
        return mu, pd
    return pages


def _through(page, lib, fn, *args):
    old = _backend.GRAPHICS_LIBRARY
    _backend.GRAPHICS_LIBRARY = lib
    try:
        return getattr(page, fn)(*args)
    finally:
        _backend.GRAPHICS_LIBRARY = old


def _ink(a):
    ys, xs = np.nonzero((a if a.ndim == 2 else a.min(-1)) < 128)
    return (xs.min(), ys.min(), xs.max() + 1, ys.max() + 1) if len(xs) else None


@pytest.mark.parametrize("box, rotate, dpi, size", [
    ("[0 0 612 792]", 270, 150, (1650, 1275)),
    ("[10.5 20.25 622.5 812.25]", 0, 150, (1275, 1650)),
    ("[10.5 20.25 622.5 812.25]", 90, 300, (3300, 2550)),
    ("[-9.8 -22.216 1228.1202 431.494]", 0, 300, (5158, 1891)),
    ("[0 0 1224 1584]", 0, 223, (3791, 4906)),
    ("[32 -6.755 1104.8 583.681]", 90, 250, (2051, 3725)),
    ("[0 0 595.28 841.89]", 0, 119, (984, 1392)),
])
def test_pixmap_size_is_mupdfs(both, box, rotate, dpi, size):
    data = _page(page_extra=f"/CropBox {box} /Rotate {rotate}", media="[-100 -100 1400 1700]")
    mu, pd = both(data)
    assert _through(mu, "mupdf", "pixmap_size", dpi / 72) == size
    assert _through(pd, "pdfium", "pixmap_size", dpi / 72) == size


@pytest.mark.parametrize("rotate", [0, 90, 180, 270])
@pytest.mark.parametrize("box", ["[0 0 612 792]", "[13 22 600 781]", "[-50 100 500 700]"])
def test_render_places_the_page_as_mupdf_does(both, rotate, box):
    data = _page(page_extra=f"/CropBox {box} /Rotate {rotate}", media="[-100 -100 900 900]")
    mu, pd = both(data)
    for dpi, gray in ((72, True), (144, False)):      # the bar's edges on whole pixels
        want = _through(mu, "mupdf", "render", dpi, gray)
        got = _through(pd, "pdfium", "render", dpi, gray)
        assert got.shape == want.shape and got.dtype == np.uint8
        assert _ink(got) == _ink(want)


def test_gray_rule():
    # sRGB-encoded D50 luminance of the linear color, rounded (MuPDF: within one level, its
    # color management's tables: 129, 220, 69, 97 for the fills of these colors)
    rgb = np.array([[[255, 0, 0], [0, 255, 0], [0, 0, 255], [51, 102, 153]]], np.uint8)
    assert _graphics._gray(rgb).tolist() == [[130, 220, 70, 98]]


def test_gray_keeps_gray_pixels():
    v = np.arange(256, dtype=np.uint8)
    rgb = np.stack([v, v, v], -1)[None]
    assert (_graphics._gray(rgb)[0] == v).all()


def test_an_image_drawn_pixel_for_pixel_renders_as_mupdf_does(both):
    rng = np.random.default_rng(5)
    px = rng.integers(0, 256, (40, 60, 3), dtype=np.uint8)
    px[:20] = px[:20, :, :1]                    # top half gray, bottom half colored
    pdf = _Pdf()
    img = pdf.add(f"<< /Type /XObject /Subtype /Image /Width 60 /Height 40 /ColorSpace /DeviceRGB "
                  f"/BitsPerComponent 8 /Length {px.size} >>\nstream\n".encode()
                  + px.tobytes() + b"\nendstream")
    data = pdf.build(["q 60 0 0 40 0 752 cm /Im0 Do Q"], xobjects=f"/Im0 {img} 0 R")
    mu, pd = both(data)
    assert (_through(pd, "pdfium", "render", 72, False)
            == _through(mu, "mupdf", "render", 72, False)).all()
    got = _through(pd, "pdfium", "render", 72, True).astype(int)
    want = _through(mu, "mupdf", "render", 72, True).astype(int)
    assert (got[:20] == want[:20]).all() and np.abs(got - want).max() <= 1


def test_render_draws_annotations_as_mupdf_paints_them(both):
    pdf = _Pdf()
    ap = pdf.stream("0 g 0 0 100 10 re f", "/Type /XObject /Subtype /Form /BBox [0 0 100 10] ")
    square = pdf.add(f"<< /Type /Annot /Subtype /Square /Rect [300 300 400 310] /F 4 "
                     f"/AP << /N {ap} 0 R >> >>")
    ap2 = pdf.stream("0 g 0 0 100 10 re f", "/Type /XObject /Subtype /Form /BBox [0 0 100 10] ")
    link = pdf.add(f"<< /Type /Annot /Subtype /Link /Rect [300 100 400 110] /F 4 "
                   f"/AP << /N {ap2} 0 R >> >>")
    data = pdf.build([("", f"/Annots [{square} 0 R {link} 0 R] /Rotate 90 "
                       "/CropBox [20 30 600 780]")])
    mu, pd = both(data)
    want = _through(mu, "mupdf", "render", 72, True)
    got = _through(pd, "pdfium", "render", 72, True)
    assert _ink(want) is not None and _ink(got) == _ink(want)     # the square only


def test_render_leaves_hidden_optional_content_out(both):
    from test_optional_content import TWO, _Layered
    data = _Layered().build(TWO)                     # G0 off: the bar at 700 hidden
    mu, pd = both(data)
    want = _through(mu, "mupdf", "render", 72, True)
    got = _through(pd, "pdfium", "render", 72, True)
    rows = [792 - y - 1 for y in (700, 650, 600)]
    assert [bool(got[r, 150] < 128) for r in rows] == [False, True, True]
    assert [bool(want[r, 150] < 128) for r in rows] == [False, True, True]


def test_a_crop_box_with_no_area_falls_back_to_the_media_box(both):
    data = _page(page_extra="/CropBox [100 100 100 300]")
    mu, pd = both(data)
    assert _through(pd, "pdfium", "render", 72, True).shape == (792, 612)
    assert _through(mu, "mupdf", "render", 72, True).shape == (792, 612)
