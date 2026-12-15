"""A font a PDF names but does not embed is drawn with PDFium's own fonts on every system
(`_fonts`), so a render does not depend on the fonts the system has: Helvetica, Times and Courier
with PDFium's Chrom Sans, Serif and Fixed, not, say, Windows' Arial. A Chinese, Japanese or Korean
font, which those have no glyphs for, is still drawn with the system's."""
import ctypes
import hashlib
import subprocess
import sys
import types

import pypdf
import pypdfium2 as pdfium
import pypdfium2.raw as R
import pytest
from _pdfgen import Doc

from pdf_strikethrough import _fonts  # importing the package installs the font list


def _family(font):
    n = R.FPDFFont_GetFamilyName(font, None, 0)
    buf = ctypes.create_string_buffer(n)
    R.FPDFFont_GetFamilyName(font, buf, n)
    return buf.value.decode()


@pytest.mark.parametrize("fontname, family", [
    ("helv", "Chrom Sans OTF"), ("hebo", "Chrom Sans OTF"), ("tiro", "Chrom Serif OTF"),
    ("tibo", "Chrom Serif OTF"), ("cour", "Chrom Fixed OTF"), ("cobo", "Chrom Fixed OTF"),
])
def test_an_unembedded_standard_font_is_drawn_with_pdfiums_own(fontname, family):
    doc = Doc()
    doc.new_page(300, 100).insert_text((10, 50), "Terms of Sale", fontsize=20, fontname=fontname)
    page = pdfium.PdfDocument(doc.tobytes())[0]
    fonts = [R.FPDFTextObj_GetFont(o.raw) for o in page.get_objects()
             if o.type == R.FPDF_PAGEOBJ_TEXT]
    assert fonts and all(not R.FPDFFont_GetIsEmbedded(f) for f in fonts)
    assert {_family(f) for f in fonts} == {family}


def _render(path):
    """The page's gray render, as a digest, and its count of dark pixels."""
    page = pdfium.PdfDocument(str(path))[0]
    gray = page.render(scale=2, grayscale=True).to_numpy()
    return hashlib.sha256(gray.tobytes()).hexdigest(), int((gray < 128).sum())


_PLAIN = """import hashlib, sys
import pypdfium2 as pdfium
gray = pdfium.PdfDocument(sys.argv[1])[0].render(scale=2, grayscale=True).to_numpy()
print(hashlib.sha256(gray.tobytes()).hexdigest(), int((gray < 128).sum()))
"""


@pytest.mark.parametrize("font, text, encoding", [
    ("STSong-Light", "\u8fd9\u662f\u4e2d\u6587", None),                          # GB 2312
    ("MSung-Light", "\u9019\u662f\u4e2d\u6587", "/UniCNS-UCS2-H"),               # Big5
    ("HeiseiMin-W3", "\u65e5\u672c\u8a9e\u306e\u6587", None),                   # Shift JIS
    ("HYSMyeongJo-Medium", "\ud55c\uad6d\uc5b4", None),                          # Hangul
])
def test_an_unembedded_cjk_font_is_drawn_as_pdfium_draws_it(font, text, encoding, tmp_path):
    """reportlab's CID fonts are never embedded. The page renders exactly as in a process that does
    not import the package, where PDFium looks the font up among the system's fonts itself.
    (reportlab writes its Chinese CNS font with a GB encoding: set to the CNS one, PDFium asks for
    a Big5 font.)"""
    from reportlab.pdfbase import pdfmetrics
    from reportlab.pdfbase.cidfonts import UnicodeCIDFont
    from reportlab.pdfgen import canvas
    pdfmetrics.registerFont(UnicodeCIDFont(font))
    path = tmp_path / "cjk.pdf"
    c = canvas.Canvas(str(path), pagesize=(300, 100))
    c.setFont(font, 20)
    c.drawString(10, 40, text)
    c.save()
    if encoding:
        writer = pypdf.PdfWriter(clone_from=pypdf.PdfReader(path))
        for ref in writer.pages[0]["/Resources"]["/Font"].values():
            if ref.get_object()["/Subtype"] == "/Type0":
                ref.get_object()[pypdf.generic.NameObject("/Encoding")] = (
                    pypdf.generic.NameObject(encoding))
        writer.write(path)
    out = subprocess.run([sys.executable, "-c", _PLAIN, str(path)], capture_output=True,
                         text=True, check=True).stdout.split()
    plain = (out[0], int(out[1]))
    assert _render(path) == plain
    if not plain[1]:
        pytest.skip(f"PDFium draws nothing for {font} on this system, without the package too")


def test_the_render_has_pdfium_draw_the_text_itself(monkeypatch):
    """On macOS, PDFium hands most text to the system's text drawing (CoreGraphics) unless the
    render asks it not to. The package's render asks, so PDFium draws the glyphs itself, as on
    every other system."""
    flags, real = [], R.FPDF_RenderPageBitmapWithMatrix
    monkeypatch.setattr(R, "FPDF_RenderPageBitmapWithMatrix",
                        lambda *args: flags.append(args[-1]) or real(*args))
    doc = Doc()
    doc.new_page(300, 100).insert_text((10, 50), "Terms of Sale", fontsize=20)
    assert (doc[0].get_pixmap(dpi=72).array < 128).any()
    assert flags and all(f & R.FPDF_NO_NATIVETEXT for f in flags)


def test_the_system_opens_a_font_by_name_only_for_a_cjk_lookup(monkeypatch):
    """When the system finds no font for a lookup, PDFium opens one of the system's by name: a font
    matching the PDF's name, or one with the lookup's character set. The list answers that only
    for a Chinese, Japanese or Korean lookup, and while PDFium lists the system's fonts."""
    asked = []

    class System:                                  # stands in for PDFium's list of system fonts
        def EnumFonts(self, _, mapper):
            asked.append(("listed", _fonts._get_font(None, b"localized")))

        def MapFont(self, _, weight, italic, charset, pitch_family, face, exact):
            asked.append(("map", charset))
            return None

        def GetFont(self, _, face):
            return face

    monkeypatch.setattr(_fonts, "_SYSTEM", types.SimpleNamespace(contents=System()))
    monkeypatch.setattr(_fonts, "_cjk_lookup", False)
    assert _fonts._map_font(None, 400, 0, 0, 0, b"Verdana", None) is None
    assert _fonts._get_font(None, b"Verdana") is None
    assert _fonts._map_font(None, 400, 0, 136, 0, b"MSung-Light", None) is None
    assert _fonts._get_font(None, b"PMingLiU") == b"PMingLiU"
    assert _fonts._map_font(None, 700, 0, 0, 0, b"Helvetica-Bold", None) is None
    assert _fonts._get_font(None, b"Arial Bold") is None
    _fonts._enum_fonts(None, None)
    assert asked == [("map", 136), ("listed", b"localized")]
