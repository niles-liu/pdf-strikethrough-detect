"""The PDFium text layer (`_textlayer`): PyMuPDF's word, line and box rules, measured against
PyMuPDF on synthetic pages, pinned here on small PDFs written byte by byte."""
import ctypes
import math

import pypdfium2 as pdfium
import pytest

from pdf_strikethrough import _backend, _textlayer, native
from pdf_strikethrough._textlayer import BASE14, TextLayer

FONTS = {
    "H": "<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica /Encoding /WinAnsiEncoding >>",
    "C": "<< /Type /Font /Subtype /Type1 /BaseFont /Courier /Encoding /WinAnsiEncoding >>",
}


class _Pdf:
    """A PDF written object by object."""

    def __init__(self):
        self.objs = []

    def add(self, body):
        self.objs.append(body.encode("latin-1") if isinstance(body, str) else body)
        return len(self.objs)

    def stream(self, data, extra=""):
        data = data.encode("latin-1") if isinstance(data, str) else data
        return self.add(f"<< /Length {len(data)} {extra}>>\nstream\n".encode() + data
                        + b"\nendstream")

    def descriptor(self, name, asc, desc, flags=32, stem=80):
        return self.add(f"<< /Type /FontDescriptor /FontName /{name} /Flags {flags} "
                        f"/FontBBox [-200 {desc} 1000 {max(asc, 1)}] /ItalicAngle 0 /Ascent {asc} "
                        f"/Descent {desc} /CapHeight 700 /StemV {stem} >>")

    def build(self, pages, fonts=None, gstates="", xobjects="", pages_extra="",
              media="[0 0 612 792]", props="", catalog=""):
        """`pages`: content strings, or (content, page dict extras) pairs; `pages_extra` goes in
        the /Pages node; `media` is each page's /MediaBox (None: none of its own); `props` the
        resources' /Properties entries; `catalog` extra catalog entries."""
        fonts = {**FONTS, **(fonts or {})}
        fids = {k: v if isinstance(v, int) else self.add(v) for k, v in fonts.items()}
        res = ("<< /Font << " + " ".join(f"/{k} {v} 0 R" for k, v in fids.items()) + " >> "
               + (f"/ExtGState << {gstates} >> " if gstates else "")
               + (f"/XObject << {xobjects} >> " if xobjects else "")
               + (f"/Properties << {props} >> " if props else "") + ">>")
        pages_id = len(self.objs) + 1 + 2 * len(pages)
        kids = []
        for p in pages:
            content, extra = (p, "") if isinstance(p, str) else p
            c = self.stream(content)
            box = f"/MediaBox {media} " if media else ""
            kids.append(self.add(f"<< /Type /Page /Parent {pages_id} 0 R {box}"
                                 f"{extra} /Resources {res} /Contents {c} 0 R >>"))
        assert self.add(f"<< /Type /Pages /Count {len(kids)} /Kids ["
                        + " ".join(f"{k} 0 R" for k in kids) + f"] {pages_extra}>>") == pages_id
        root = self.add(f"<< /Type /Catalog /Pages {pages_id} 0 R {catalog}>>")
        out = bytearray(b"%PDF-1.7\n")
        offs = []
        for i, body in enumerate(self.objs, 1):
            offs.append(len(out))
            out += f"{i} 0 obj\n".encode() + body + b"\nendobj\n"
        x = len(out)
        out += f"xref\n0 {len(self.objs) + 1}\n0000000000 65535 f \n".encode()
        out += b"".join(f"{o:010d} 00000 n \n".encode() for o in offs)
        out += (f"trailer\n<< /Size {len(self.objs) + 1} /Root {root} 0 R >>\nstartxref\n{x}\n"
                "%%EOF\n").encode()
        return bytes(out)


def layers(data):
    doc = pdfium.PdfDocument(data)
    return [TextLayer(doc[i]) for i in range(len(doc))]


def texts(layer):
    return [w[4] for w in layer.words()]


def bt(x, y, body, font="C", size=10):
    return f"BT /{font} {size} Tf {x} {y} Td {body} ET\n"


def test_delimiters_match_native():
    assert _textlayer.WORD_DELIMITERS == native._WORD_DELIMITERS


@pytest.mark.parametrize("body, words, lines", [
    ("[(ab) -100 (cd)] TJ", ["abcd"], 1),        # a gap of 0.10 em joins
    ("[(ab) -200 (cd)] TJ", ["ab", "cd"], 1),    # 0.20 em: a word break
    ("[(ab) 500 (cd)] TJ", ["abcd"], 1),         # half an em back still joins
    ("[(ab) 1000 (cd)] TJ", ["ab", "cd"], 2),    # a whole em back: a new line
    ("[(ab) -1000 (cd)] TJ", ["ab", "cd"], 2),   # a whole em ahead: a new line
    ("(ab) Tj 5 Ts (cd) Tj", ["abcd"], 1),       # half an em up joins (a superscript)
    ("(ab) Tj 10 Ts (cd) Tj", ["ab", "cd"], 2),  # a whole em up: a new line
    ("2 Tc (abcd) Tj", ["a", "b", "c", "d"], 1),  # character spacing is part of the gap
])
def test_word_and_line_breaks(body, words, lines):
    (layer,) = layers(_Pdf().build([bt(72, 700, body)]))
    assert texts(layer) == words
    assert len(layer.lines) == lines


@pytest.mark.parametrize("x, y, words, lines", [
    (85.5 - 1 / 64, 700, ["abcd"], 1),        # "ab" ends at 84: just under 0.15 em joins
    (85.5, 700, ["ab", "cd"], 1),             # exactly 0.15 em: a word break
    (84.5, 692 + 1 / 64, ["abcd"], 1),        # just under 0.8 em down still joins
    (84.5, 692, ["ab", "cd"], 2),             # exactly 0.8 em down: a new line
    (84.5, 708, ["ab", "cd"], 2),             # exactly 0.8 em up: a new line
    (76, 700, ["ab", "cd"], 2),               # exactly 0.8 em back: a new line
])
def test_a_break_comes_at_its_threshold_exactly(x, y, words, lines):
    # Courier 10 pt: every advance is 6 pt, so each offset here is exact
    (layer,) = layers(_Pdf().build([bt(72, 700, "(ab) Tj") + bt(x, y, "(cd) Tj")]))
    assert texts(layer) == words
    assert len(layer.lines) == lines


@pytest.mark.parametrize("code_point, words", [
    ("0061", ["a", "b"]),                     # below U+0900: a gap breaks the word
    ("08C7", ["ࣇ", "b"]),
    ("2013", ["–", "b"]),                # U+2000 to U+20CF too
    ("20AC", ["€", "b"]),
    ("200F", ["‏b"]),                    # but U+200F
    ("0915", ["कb"]),                    # from U+0900 on: no word space
    ("1E00", ["Ḁb"]),
    ("221A", ["√b"]),
    ("4E00", ["一b"]),
])
def test_a_gap_breaks_a_word_only_after_a_character_that_takes_a_space(code_point, words):
    # Courier 'A' read as the code point, then 'b' 0.3 em past its pen end (78)
    pdf = _Pdf()
    page = bt(72, 700, "(A) Tj", font="O") + bt(81, 700, "(b) Tj")
    (layer,) = layers(pdf.build([page], {"O": _overlay_font(pdf, code_point)}))
    assert texts(layer) == words


def test_after_a_character_that_takes_no_space_a_line_still_breaks():
    # the sign, then the radicand 0.79 em on and 0.69 em down (a hanging radical): one word;
    # 0.8 em on: a new line
    for x, y, words, lines in ((85.9, 693.1, ["√3"], 1), (86, 700, ["√", "3"], 2)):
        pdf = _Pdf()
        page = bt(72, 700, "(A) Tj", font="O") + bt(x, y, "(3) Tj")
        (layer,) = layers(pdf.build([page], {"O": _overlay_font(pdf, "221A")}))
        assert texts(layer) == words
        assert len(layer.lines) == lines


def test_the_last_character_decides_even_when_it_is_a_mark():
    # KA takes no word space, but a diacritic after it (at its pen end, no advance) does
    pdf = _Pdf()
    tu = _tounicode(pdf, [(0x41, "0915"), (0x42, "0301")])
    font = ("<< /Type /Font /Subtype /Type1 /BaseFont /Courier /Encoding /WinAnsiEncoding "
            f"/ToUnicode {tu} 0 R >>")
    page = bt(72, 700, "(A) Tj", font="O") + bt(72, 700, "(B) Tj", font="O") + bt(81, 700, "(b) Tj")
    (layer,) = layers(pdf.build([page], {"O": font}))
    assert texts(layer) == ["क́", "b"]


def test_gap_in_ems_of_the_new_character():
    # 1.2 pt after a 12 pt "ab": 0.1 em of 12 joins, but 0.2 em of the 6 pt "cd" that follows
    page = bt(72, 700, "[(ab) -100] TJ /C 6 Tf (cd) Tj", size=12)
    (layer,) = layers(_Pdf().build([page]))
    assert texts(layer) == ["ab", "cd"]


def test_em_includes_horizontal_scaling():
    # Tz 200 stretches the em by sqrt(2): a gap of 0.2 em of the font size is 0.14 em: joined
    (layer,) = layers(_Pdf().build([bt(72, 700, "200 Tz [(ab) -100 (cd)] TJ")]))
    assert texts(layer) == ["abcd"]


@pytest.mark.parametrize("degrees, lines", [(2.0, 1), (3.0, 2)])
def test_direction_change(degrees, lines):
    t = math.radians(degrees)
    c, s = math.cos(t), math.sin(t)
    page = (bt(72, 700, "(ab) Tj")
            + f"BT /C 10 Tf {c:.6f} {s:.6f} {-s:.6f} {c:.6f} 84 700 Tm (cd) Tj ET\n")
    (layer,) = layers(_Pdf().build([page]))
    assert len(layer.lines) == lines


def test_lines_keep_content_order():
    # PDFium's text page puts one line's objects in x order; MuPDF reads them as drawn
    page = bt(200, 700, "(BBB) Tj") + bt(72, 700, "(AAA) Tj")
    (layer,) = layers(_Pdf().build([page]))
    assert texts(layer) == ["BBB", "AAA"]


def test_clip_to_ink_inside_the_crop_box():
    page = "".join([
        bt(-4, 700, "(ABCD) Tj"),       # 'A' [-4, 2]: its ink crosses x = 0, so it stays
        bt(-7, 680, "(ABCD) Tj"),       # 'A' [-7, -1]: wholly outside
        bt(-5.5, 660, "(.PQR) Tj"),     # the '.' advance crosses x = 0, its ink does not
        bt(100, 795, "(TOPEDGE) Tj"),   # em box crosses the top edge, the capitals' ink does not
        bt(100, -3, "(BOTEDGE) Tj"),    # ink crosses the bottom edge
    ])
    (layer,) = layers(_Pdf().build([page]))
    assert texts(layer) == ["ABCD", "BCD", "PQR", "BOTEDGE"]
    crop = bt(10, 400, "(MEDIAONLY) Tj") + bt(100, 400, "(Inside) Tj")
    (layer,) = layers(_Pdf().build([(crop, "/CropBox [50 50 562 742]")]))
    assert texts(layer) == ["NLY", "Inside"]                  # 'O' [46, 52] crosses x = 50
    assert layer.words()[1][0] == pytest.approx(50.0)         # x from the crop box's left


def _spaces(layer):
    """The spaces the page draws (not the word breaks the layer adds), as (origin, bbox)."""
    return [(ch.origin, ch.bbox) for line in layer.lines for ch in line
            if ch.c == " " and ch.run is not None]


def test_a_one_space_object_splits_words():
    # PDFium leaves out a text object that is one glyph with no ink (Word writes spaces so);
    # MuPDF keeps it. Here the space's advance runs past the next object's start, which is
    # 0.05 em after the ')': without the space the two words would join.
    page = bt(72, 700, r"(\(ii\)) Tj") + bt(96, 700, "( ) Tj") + bt(96.5, 700, "(Signed) Tj")
    (layer,) = layers(_Pdf().build([page]))
    assert texts(layer) == ["(ii)", "Signed"]
    ((origin, bbox),) = _spaces(layer)
    assert origin == pytest.approx((96, 92)) and (bbox[0], bbox[2]) == pytest.approx((96, 102))


def test_a_left_out_space_is_kept_where_its_origin_is_inside_the_crop_box():
    # its ink is empty: the clip goes by its origin, whatever its box crosses
    page = "".join(bt(x, y, "( ) Tj") + bt(x + 6, y, "(S) Tj")
                   for x, y in [(49.5, 600), (50.5, 580), (558, 560), (300, 51), (300, 741)])
    (layer,) = layers(_Pdf().build([(page, "/CropBox [50 50 562 742]")]))
    origins = [v for o, _ in _spaces(layer) for v in o]
    assert origins == pytest.approx([0.5, 162, 508, 182, 250, 691, 250, 1])


def test_a_left_out_space_in_a_form_is_placed_through_its_matrix():
    # the form draws "ab", a space and "cd" at twice the size, moved 100 pt right
    pdf = _Pdf()
    font = pdf.add(FONTS["C"])
    body = bt(0, 300, "(ab) Tj") + bt(12, 300, "( ) Tj") + bt(12.25, 300, "(cd) Tj")
    form = pdf.stream(body, f"/Type /XObject /Subtype /Form /BBox [0 0 300 400] "
                            f"/Matrix [2 0 0 2 100 0] /Resources << /Font << /C {font} 0 R >> >> ")
    (layer,) = layers(pdf.build(["/Fm0 Do\n"], xobjects=f"/Fm0 {form} 0 R"))
    assert texts(layer) == ["ab", "cd"]
    ((origin, bbox),) = _spaces(layer)
    assert origin == pytest.approx((124, 192)) and (bbox[0], bbox[2]) == pytest.approx((124, 136))


def _objects(page):
    out = []
    for i in range(pdfium.raw.FPDFPage_CountObjects(page.raw)):
        obj = pdfium.raw.FPDFPage_GetObject(page.raw, i)
        out.append(ctypes.cast(obj, ctypes.c_void_p).value)
    return out


@pytest.mark.parametrize("copies, words", [(2, ["AB", "ABCD"]), (3, ["AB", "AB", "ABCD"])])
def test_a_repeat_pdfium_drops_is_read_back_in_its_place(copies, words):
    # PDFium keeps one copy of "AB" drawn several times at one place, MuPDF each; a copy is read
    # back where it is drawn (each starts a line), and the page is left as it was
    data = _Pdf().build([bt(72, 700, "(AB) Tj") * copies + "0 0 1 rg 10 10 5 5 re f\n"
                         + bt(84, 700, "(CD) Tj")])
    doc = pdfium.PdfDocument(data)
    page = doc[0]
    before = _objects(page)
    assert texts(TextLayer(page)) == words and _objects(page) == before and len(doc) == 1
    assert texts(TextLayer(page)) == words


def test_an_invisible_left_out_space_has_alpha_zero():
    page = bt(72, 700, "(ab) Tj") + bt(84, 700, "3 Tr ( ) Tj 0 Tr") + bt(90, 700, "(cd) Tj")
    (layer,) = layers(_Pdf().build([page]))
    assert texts(layer) == ["ab", "cd"]
    (space,) = [ch for ch in layer.lines[0] if ch.c == " " and ch.run is not None]
    assert space.run.alpha == 0


def test_rotated_page_reads_unrotated():
    words = [texts(layer) + [round(v, 3) for v in layer.words()[0][:4]]
             for layer in layers(_Pdf().build([bt(72, 700, "(Rotated) Tj"),
                                               (bt(72, 700, "(Rotated) Tj"), "/Rotate 90")]))]
    assert words[0] == words[1]


@pytest.mark.parametrize("page_extra, pages_extra, media", [
    ("/CropBox [30 40 580 760]", "", "[0 0 612 792]"),              # on the page
    ("", "/CropBox [30 40 580 760]", "[0 0 612 792]"),              # inherited
    ("", "/MediaBox [0 0 612 792] /CropBox [30 40 580 760] /Rotate 90", None),
    ("/CropBox [580 760 30 40]", "", "[0 0 612 792]"),              # corners swapped
    ("/CropBox [30 40 580 760]", "/MediaBox [0 0 595 842]", None),  # media box inherited
])
def test_coordinates_start_at_the_crop_box_wherever_it_is_set(page_extra, pages_extra, media):
    """MuPDF measures from the crop box cut to the media box, either one inherited from the page
    tree; pypdfium2's get_cropbox reads only the page's own (else US Letter)."""
    data = _Pdf().build([(bt(100, 700, "(page) Tj", font="H", size=12), page_extra)],
                        pages_extra=pages_extra, media=media)
    (layer,) = layers(data)
    assert [round(v, 2) for v in layer.words()[0][:4]] == [70, 47.1, 96.69, 63.59]


def test_the_crop_box_is_cut_to_the_media_box():
    data = _Pdf().build([(bt(100, 700, "(page) Tj", font="H", size=12),
                          "/CropBox [-50 -60 580 900]")])
    assert _textlayer.page_box(pdfium.PdfDocument(data)[0]) == (0, 0, 580, 792)
    (layer,) = layers(data)
    assert [round(v, 2) for v in layer.words()[0][:4]] == [100, 79.1, 126.69, 95.59]


def _box(layer, i=0):
    ch = layer.lines[0][i]
    return ch.bbox, ch.origin


def test_standard_font_without_descriptor_uses_mupdf_metrics():
    (layer,) = layers(_Pdf().build([bt(72, 700, "(H) Tj", font="H", size=10)]))
    (x0, y0, x1, y1), (ox, oy) = _box(layer)
    asc, desc = BASE14["Helvetica"]
    assert oy - y0 == pytest.approx(asc * 10, abs=1e-4)
    assert y1 - oy == pytest.approx(-desc * 10, abs=1e-4)
    assert x1 - x0 == pytest.approx(7.22, abs=1e-6)            # Helvetica 'H' is 722/1000


@pytest.mark.parametrize("name, family", [
    ("Arial-BoldMT", "Helvetica-Bold"), ("Arial,BoldItalic", "Helvetica-BoldOblique"),
    ("CourierNewPSMT", "Courier"), ("TimesNewRomanPS-ItalicMT", "Times-Italic"),
    ("Verdana", "Times-Roman"), ("Symbol", "Symbol"),
])
def test_substitute_for_unembedded_font_without_descriptor(name, family):
    font = (f"<< /Type /Font /Subtype /TrueType /BaseFont /{name} /Encoding /WinAnsiEncoding "
            "/FirstChar 72 /LastChar 72 /Widths [722] >>")
    (layer,) = layers(_Pdf().build([bt(72, 700, "(H) Tj", font="X", size=10)], {"X": font}))
    font = layer.lines[0][0].run.font
    assert (font.asc, font.desc) == BASE14[family]


@pytest.mark.parametrize("asc, desc, top, bottom", [
    (905, -212, 0.905, 0.212),                  # a descriptor's own metrics
    (700, -200, 0.7 / 0.9, 0.2 / 0.9),          # under 1 em: scaled to exactly 1 em
    (0, -300, 0.8, 0.2),                        # no ascender: MuPDF's 0.8 / -0.2
])
def test_descriptor_metrics(asc, desc, top, bottom):
    pdf = _Pdf()
    fd = pdf.descriptor("SomeSans", asc, desc)
    font = (f"<< /Type /Font /Subtype /TrueType /BaseFont /SomeSans /Encoding /WinAnsiEncoding "
            f"/FirstChar 72 /LastChar 72 /Widths [722] /FontDescriptor {fd} 0 R >>")
    (layer,) = layers(pdf.build([bt(72, 700, "(H) Tj", font="X", size=10)], {"X": font}))
    (x0, y0, x1, y1), (ox, oy) = _box(layer)
    assert oy - y0 == pytest.approx(top * 10, abs=1e-3)
    assert y1 - oy == pytest.approx(bottom * 10, abs=1e-3)


def _tounicode(pdf, pairs):
    body = "\n".join(f"<{c:02X}> <{h}>" for c, h in pairs)
    return pdf.stream("/CIDInit /ProcSet findresource begin 12 dict begin begincmap\n"
                      "/CMapName /X def /CMapType 2 def\n1 begincodespacerange <00> <FF> "
                      f"endcodespacerange\n{len(pairs)} beginbfchar\n{body}\nendbfchar\n"
                      "endcmap CMapName currentdict /CMap defineresource pop end end")


def test_glyph_mapped_to_several_characters():
    pdf = _Pdf()
    tu = _tounicode(pdf, [(0xAE, "00660069"), (0x6F, "006F"), (0x63, "0063"), (0x65, "0065")])
    font = ("<< /Type /Font /Subtype /TrueType /BaseFont /Arial /Encoding /WinAnsiEncoding "
            f"/FirstChar 32 /LastChar 255 /Widths [{' '.join(['500'] * 224)}] /ToUnicode {tu} 0 R "
            f"/FontDescriptor {pdf.descriptor('Arial', 905, -212)} 0 R >>")
    (layer,) = layers(pdf.build([bt(72, 700, "(o\xaece) Tj", font="X", size=10)], {"X": font}))
    assert texts(layer) == ["ofice"]
    o, f, i, c, e = layer.lines[0]
    assert f.bbox[0] == pytest.approx(77.0) and f.bbox[2] == pytest.approx(82.0)   # its advance
    assert i.bbox[0] == i.bbox[2] == pytest.approx(82.0)                             # zero width
    assert c.origin[0] == pytest.approx(82.0)


def _overlay_font(pdf, code_point="0336"):
    """Courier whose 'A' reads as `code_point` (default U+0336, combining long stroke overlay)."""
    tu = _tounicode(pdf, [(0x41, code_point)])
    return ("<< /Type /Font /Subtype /Type1 /BaseFont /Courier /Encoding /WinAnsiEncoding "
            f"/ToUnicode {tu} 0 R >>")


@pytest.mark.parametrize("x", [72, 74, 78, 84, 130])
def test_a_nonspacing_mark_sits_at_the_previous_pen_end(x):
    # wherever the overlay is drawn (inside the 'M', at its end, past it, far off), MuPDF puts it
    # at the 'M''s pen end with no width, so "M" + overlay + "a" stays one word
    pdf = _Pdf()
    page = bt(72, 700, "(M) Tj") + bt(x, 700, "(A) Tj", font="O") + bt(78, 700, "(a) Tj")
    (layer,) = layers(pdf.build([page], {"O": _overlay_font(pdf)}))
    assert texts(layer) == ["M\u0336a"]
    mark = layer.lines[0][1]
    assert mark.origin == pytest.approx((78, 92)) and mark.end == pytest.approx((78, 92))
    assert mark.bbox[0] == mark.bbox[2] == pytest.approx(78)


@pytest.mark.parametrize("code_point, words", [
    ("0336", ["M\u0336", "a"]),       # a diacritic (U+0300 to U+0900): no advance
    ("0E31", ["M\u0e31a"]),           # a script's mark (Thai): its advance carries the pen on
])
def test_a_nonspacing_mark_past_u0900_keeps_its_advance(code_point, words):
    # the mark (Courier 'A', 6 pt) drawn inside the 'M' moves to its pen end (78) either way; "a"
    # drawn 6 pt on joins only when the mark's advance counts
    pdf = _Pdf()
    page = bt(72, 700, "(M) Tj") + bt(75, 700, "(A) Tj", font="O") + bt(84, 700, "(a) Tj")
    (layer,) = layers(pdf.build([page], {"O": _overlay_font(pdf, code_point)}))
    assert texts(layer) == words
    mark = layer.lines[0][1]
    assert mark.origin == pytest.approx((78, 92))
    assert mark.bbox[0] == mark.bbox[2] == pytest.approx(78)


def test_a_nonspacing_mark_with_nothing_before_it_stays_where_it_is_drawn():
    pdf = _Pdf()
    (layer,) = layers(pdf.build([bt(90, 700, "(A) Tj", font="O") + bt(110, 600, "(word) Tj")],
                                {"O": _overlay_font(pdf)}))
    assert layer.lines[0][0].origin == pytest.approx((90, 92))


@pytest.mark.parametrize("tm, height", [
    ("0.5 0 0 1", 12 * math.sqrt(0.5)),       # Tz 50: one em of the span size, not of Tf
    ("1 0 0 2", 12 * math.sqrt(2)),           # stretched upright
    ("1 0 0 1", 12),
])
def test_the_one_em_box_is_one_em_of_the_span_size(tm, height):
    # ascender - descender = 0.9: the box is one em of the span size (Tf x sqrt|det|) tall,
    # straight across the line, not the matrix's vertical; a taller font keeps the matrix's
    pdf = _Pdf()
    fd = pdf.descriptor("ShortSans", 700, -200)
    font = (f"<< /Type /Font /Subtype /TrueType /BaseFont /ShortSans /Encoding /WinAnsiEncoding "
            f"/FirstChar 72 /LastChar 72 /Widths [722] /FontDescriptor {fd} 0 R >>")
    page = f"BT /X 12 Tf {tm} 72 700 Tm (H) Tj ET\n"
    (layer,) = layers(pdf.build([page], {"X": font}))
    (x0, y0, x1, y1), (ox, oy) = _box(layer)
    assert y1 - y0 == pytest.approx(height, abs=1e-3)
    assert oy - y0 == pytest.approx(height * 7 / 9, abs=1e-3)
    (layer,) = layers(_Pdf().build([f"BT /H 12 Tf {tm} 72 700 Tm (H) Tj ET\n"]))
    (x0, y0, x1, y1), _ = _box(layer)
    d = float(tm.split()[3])
    assert y1 - y0 == pytest.approx(12 * d * (1.075 + 0.299), abs=1e-2)


def test_surrogate_pair_is_one_character():
    pdf = _Pdf()
    tu = _tounicode(pdf, [(0x41, "D835DC5A")])
    font = ("<< /Type /Font /Subtype /TrueType /BaseFont /Arial /Encoding /WinAnsiEncoding "
            f"/FirstChar 65 /LastChar 65 /Widths [500] /ToUnicode {tu} 0 R "
            f"/FontDescriptor {pdf.descriptor('Arial', 905, -212)} 0 R >>")
    (layer,) = layers(pdf.build([bt(72, 700, "(AA) Tj", font="X", size=10)], {"X": font}))
    assert texts(layer) == ["\U0001d45a\U0001d45a"]


def test_text_after_characters_pdfium_leaves_out_of_its_page_text_stays_in_step():
    # PDFium's page text, read whole, leaves out U+0093 and U+0094 (Windows' curly quotes, read
    # as Latin-1 controls); read character by character, each line keeps its own text. (MuPDF
    # reads these two as the encoding's letters, 'A' and 'B': a known difference.)
    pdf = _Pdf()
    tu = _tounicode(pdf, [(0x41, "0093"), (0x42, "0094")])
    font = ("<< /Type /Font /Subtype /Type1 /BaseFont /Courier /Encoding /WinAnsiEncoding "
            f"/ToUnicode {tu} 0 R >>")
    page = (bt(72, 700, "(A) Tj", font="O") + bt(72, 680, "(B) Tj", font="O")
            + bt(72, 660, "(xyz) Tj") + bt(72, 640, "(end) Tj"))
    (layer,) = layers(pdf.build([page], {"O": font}))
    assert texts(layer) == ["\x93", "\x94", "xyz", "end"]


@pytest.mark.parametrize("lines, code_point, reads", [
    (["(ab) Tj", "(cd) Tj"], None, 0),           # read whole: each character's own code
    (["(con-) Tj", "(tinue) Tj"], None, 1),      # the joined hyphen's U+0002: U+FFFE, read again
    (["(ab) Tj", "(A) Tj"], "0000", 1),          # U+0000: U+FFFE, read again
    (["(ab) Tj", "(A) Tj"], "0093", "all"),      # left out of the page text: all read one by one
])
def test_codes_read_whole_are_each_characters_own(monkeypatch, lines, code_point, reads):
    pdf = _Pdf()
    fonts = {"O": _overlay_font(pdf, code_point)} if code_point else {}
    content = bt(72, 700, lines[0]) + bt(72, 688, lines[1], font="O" if code_point else "C")
    page = pdfium.PdfDocument(pdf.build([content], fonts))[0]
    R = _textlayer.R
    tp = R.FPDFText_LoadPage(page.raw)
    try:
        n = R.FPDFText_CountChars(tp)
        own = [R.FPDFText_GetUnicode(tp, k) for k in range(n)]
        real, calls = R.FPDFText_GetUnicode, []
        monkeypatch.setattr(R, "FPDFText_GetUnicode", lambda t, k: calls.append(k) or real(t, k))
        assert _textlayer._units(tp, n) == own
        assert len(calls) == (n if reads == "all" else reads)
    finally:
        R.FPDFText_ClosePage(tp)


def test_invisible_text_has_alpha_zero():
    page = (bt(72, 700, "3 Tr (hidden) Tj 0 Tr") + "q /G0 gs " + bt(72, 680, "(clear) Tj") + "Q\n"
            + bt(72, 660, "(shown) Tj"))
    (layer,) = layers(_Pdf().build([page], gstates="/G0 << /ca 0 >>"))
    alphas = {s["chars"][0]["c"]: s["alpha"] for b in layer.rawdict()["blocks"]
              for ln in b["lines"] for s in ln["spans"]}
    assert alphas == {"h": 0, "c": 0, "s": 255}


def test_rawdict_shape():
    (layer,) = layers(_Pdf().build([bt(72, 700, "(ab cd) Tj", font="H", size=12)]))
    (block,) = layer.rawdict()["blocks"]
    (line,) = block["lines"]
    (span,) = line["spans"]
    assert line["dir"] == (1.0, 0.0)
    assert span["font"] == "Helvetica" and span["size"] == pytest.approx(12)
    assert "".join(c["c"] for c in span["chars"]) == "ab cd"
    assert span["chars"][0]["origin"] == pytest.approx((72.0, 92.0))
    assert layer.text_dict()["blocks"][0]["lines"][0]["spans"][0]["text"] == "ab cd"
    assert layer.font_names() == ["Helvetica"]


def test_the_backend_reads_a_path_with_pdfium(tmp_path):
    path = tmp_path / "t.pdf"
    path.write_bytes(_Pdf().build([bt(72, 700, "(read text) Tj", font="H", size=12)]))
    with _backend.open_source(str(path)) as doc:
        page = doc[0]
        assert [w[4] for w in page.words()] == ["read", "text"]
        assert page.font_names() == ["Helvetica"]
