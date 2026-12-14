"""Rendering through PDFium (`_graphics.pixmap_size`, `render`, `_gray`): MuPDF's pixmap sizes
and placement, its gray conversion, and what a render draws (annotations, hidden optional
content), measured against PyMuPDF and pinned here on PDFs written byte by byte."""
import numpy as np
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
def pdfium():
    """Open a PDF's first page with the backend reading it through PDFium and pypdf."""
    return lambda data: _backend.open_source(data)[0]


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
def test_pixmap_size_is_mupdfs(pdfium, box, rotate, dpi, size):
    data = _page(page_extra=f"/CropBox {box} /Rotate {rotate}", media="[-100 -100 1400 1700]")
    assert pdfium(data).pixmap_size(dpi / 72) == size


# MuPDF's render at 72 dpi of the bar on each page: its size and the bar's inked box (at 144 dpi,
# both doubled)
@pytest.mark.parametrize("box, rotate, size, ink", [
    ("[0 0 612 792]", 0, (792, 612), (100, 172, 300, 192)),
    ("[13 22 600 781]", 0, (759, 587), (87, 161, 287, 181)),
    ("[-50 100 500 700]", 0, (600, 550), (150, 80, 350, 100)),
    ("[0 0 612 792]", 90, (612, 792), (600, 100, 620, 300)),
    ("[13 22 600 781]", 90, (587, 759), (578, 87, 598, 287)),
    ("[-50 100 500 700]", 90, (550, 600), (500, 150, 520, 350)),
    ("[0 0 612 792]", 180, (792, 612), (312, 600, 512, 620)),
    ("[13 22 600 781]", 180, (759, 587), (300, 578, 500, 598)),
    ("[-50 100 500 700]", 180, (600, 550), (200, 500, 400, 520)),
    ("[0 0 612 792]", 270, (612, 792), (172, 312, 192, 512)),
    ("[13 22 600 781]", 270, (587, 759), (161, 300, 181, 500)),
    ("[-50 100 500 700]", 270, (550, 600), (80, 200, 100, 400)),
])
def test_render_places_the_page_as_mupdf_does(pdfium, box, rotate, size, ink):
    page = pdfium(_page(page_extra=f"/CropBox {box} /Rotate {rotate}", media="[-100 -100 900 900]"))
    for dpi, gray in ((72, True), (144, False)):      # the bar's edges on whole pixels
        k = dpi // 72
        got = page.render(dpi, gray)
        assert got.shape == tuple(k * v for v in size) + (() if gray else (3,))
        assert got.dtype == np.uint8 and _ink(got) == tuple(k * v for v in ink)


def test_gray_rule():
    # sRGB-encoded D50 luminance of the linear color, rounded (MuPDF: within one level, its
    # color management's tables: 129, 220, 69, 97 for the fills of these colors)
    rgb = np.array([[[255, 0, 0], [0, 255, 0], [0, 0, 255], [51, 102, 153]]], np.uint8)
    assert _graphics._gray(rgb).tolist() == [[130, 220, 70, 98]]


def test_gray_keeps_gray_pixels():
    v = np.arange(256, dtype=np.uint8)
    rgb = np.stack([v, v, v], -1)[None]
    assert (_graphics._gray(rgb)[0] == v).all()


def test_an_image_drawn_pixel_for_pixel_renders_as_mupdf_does(pdfium):
    rng = np.random.default_rng(5)
    px = rng.integers(0, 256, (40, 60, 3), dtype=np.uint8)
    px[:20] = px[:20, :, :1]                    # top half gray, bottom half colored
    pdf = _Pdf()
    img = pdf.add(f"<< /Type /XObject /Subtype /Image /Width 60 /Height 40 /ColorSpace /DeviceRGB "
                  f"/BitsPerComponent 8 /Length {px.size} >>\nstream\n".encode()
                  + px.tobytes() + b"\nendstream")
    data = pdf.build(["q 60 0 0 40 0 752 cm /Im0 Do Q"], xobjects=f"/Im0 {img} 0 R")
    page = pdfium(data)
    # MuPDF draws the image's pixels as they are, on white; in gray, the gray half as it is and
    # the rest within one level of `_gray` (its color management's tables)
    want = np.full((792, 612, 3), 255, np.uint8)
    want[:40, :60] = px
    assert (page.render(72, False) == want).all()
    got = page.render(72, True).astype(int)
    assert (got[:20, :60] == px[:20, :, 0]).all() and (got[40:] == 255).all()
    assert np.abs(got[:40, :60] - _graphics._gray(px).astype(int)).max() <= 1
    # read from the bitmap's own channels, the gray render is exactly `_gray` of the RGB one
    assert (page.render(72, True) == _graphics._gray(page.render(72, False))).all()


def _scan(px, cm, media, rotate=0):
    """A page drawing gray image `px` with `cm`, as a scan's page draws its image."""
    pdf = _Pdf()
    h, w = px.shape
    img = pdf.add(f"<< /Type /XObject /Subtype /Image /Width {w} /Height {h} /ColorSpace "
                  f"/DeviceGray /BitsPerComponent 8 /Length {px.size} >>\nstream\n".encode()
                  + px.tobytes() + b"\nendstream")
    return pdf.build([(f"q {cm} cm /Im0 Do Q", f"/Rotate {rotate}")], media=media,
                     xobjects=f"/Im0 {img} 0 R")


_NOISE = np.random.default_rng(7).integers(0, 256, (1280, 30), dtype=np.uint8)


@pytest.mark.parametrize("rotate", [0, 90, 180, 270])
@pytest.mark.parametrize("cm", ["10.8 0 0 460.80003 0 0", "-10.8 0 0 460.80003 10.8 0"])
def test_an_image_a_hair_off_whole_pixels_is_copied(pdfium, rotate, cm):
    # 1280 rows on a 460.8 pt page at 200 dpi, drawn 460.80003 pt high (the single-precision step
    # above, as a writer working in single precision leaves a scan): MuPDF copies it pixel for
    # pixel however the page turns, mirrored too (checked on these pages); PDFium alone resamples
    # it at /Rotate 0 and 270
    page = pdfium(_scan(_NOISE, cm, "[0 0 10.8 460.8]", rotate))
    px = _NOISE[:, ::-1] if cm.startswith("-") else _NOISE
    want = np.rot90(px, k=-(rotate // 90))
    assert (page.render(200, True) == want).all()
    assert (page.render(200, False) == want[..., None]).all()


@pytest.mark.parametrize("past, copied", [
    (0.0005, True), (0.00095, True),     # within 0.001 px of the pixel: drawn on it
    (0.002, False), (0.01, False),       # further: left to PDFium, which resamples (MuPDF too)
    (-0.4, True),                        # inside the pixel: PDFium copies it (what a move uses)
])
@pytest.mark.parametrize("edge", ["left", "right", "top", "bottom"])
def test_how_far_off_a_pixel_an_image_is_still_copied(pdfium, edge, past, copied):
    # 30 x 40 image meant for pixels (100, 100) to (130, 140) at 200 dpi on a 288 pt page, one edge
    # moved `past` px outward. Every edge alike; MuPDF's choice here follows its own
    # single-precision arithmetic (on these pages it copies only two of the cases copied here)
    px = _NOISE[:40]
    x0, x1, y0, y1 = 100.0, 130.0, 100.0, 140.0
    if edge == "left":
        x0 -= past
    elif edge == "right":
        x1 += past
    elif edge == "top":
        y0 -= past
    else:
        y1 += past
    pt = 72 / 200
    cm = f"{(x1 - x0) * pt:.9f} 0 0 {(y1 - y0) * pt:.9f} {x0 * pt:.9f} {(800 - y1) * pt:.9f}"
    got = pdfium(_scan(px, cm, "[0 0 216 288]")).render(200, True)
    want = np.full((800, 600), 255, np.uint8)
    want[100:140, 100:130] = px
    assert (got == want).all() == copied


def test_the_render_puts_a_moved_image_back(pdfium):
    import pypdfium2.raw as R
    page = pdfium(_scan(_NOISE, "10.8 0 0 460.80003 0 0", "[0 0 10.8 460.8]"))
    raw = page._painted_page()

    def matrices():
        out = []
        for i in range(R.FPDFPage_CountObjects(raw.raw)):
            m = R.FS_MATRIX()
            R.FPDFPageObj_GetMatrix(R.FPDFPage_GetObject(raw.raw, i), m)
            out.append((m.a, m.b, m.c, m.d, m.e, m.f))
        return out
    before = matrices()
    assert len(_graphics._snaps(raw, page._frame(), 200 / 72)) == 1
    page.render(200, True)
    assert matrices() == before
    # and a scaled image, or one already on its pixels, is not moved
    assert _graphics._snaps(raw, page._frame(), 100 / 72) == []
    assert _graphics._snaps(raw, page._frame(), 72 / 72) == []


def test_render_draws_annotations_as_mupdf_paints_them(pdfium):
    pdf = _Pdf()
    ap = pdf.stream("0 g 0 0 100 10 re f", "/Type /XObject /Subtype /Form /BBox [0 0 100 10] ")
    square = pdf.add(f"<< /Type /Annot /Subtype /Square /Rect [300 300 400 310] /F 4 "
                     f"/AP << /N {ap} 0 R >> >>")
    ap2 = pdf.stream("0 g 0 0 100 10 re f", "/Type /XObject /Subtype /Form /BBox [0 0 100 10] ")
    link = pdf.add(f"<< /Type /Annot /Subtype /Link /Rect [300 100 400 110] /F 4 "
                   f"/AP << /N {ap2} 0 R >> >>")
    data = pdf.build([("", f"/Annots [{square} 0 R {link} 0 R] /Rotate 90 "
                       "/CropBox [20 30 600 780]")])
    assert _ink(pdfium(data).render(72, True)) == (270, 280, 280, 380)    # the square only (MuPDF)


def test_render_leaves_hidden_optional_content_out(pdfium):
    from test_optional_content import TWO, _Layered
    data = _Layered().build(TWO)                     # G0 off: the bar at 700 hidden
    got = pdfium(data).render(72, True)
    rows = [792 - y - 1 for y in (700, 650, 600)]
    assert [bool(got[r, 150] < 128) for r in rows] == [False, True, True]


def test_a_crop_box_with_no_area_falls_back_to_the_media_box(pdfium):
    data = _page(page_extra="/CropBox [100 100 100 300]")
    assert pdfium(data).render(72, True).shape == (792, 612)
