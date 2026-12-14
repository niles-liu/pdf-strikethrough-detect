"""Test PDFs, written without PyMuPDF.

:class:`Doc` and :class:`Page` take the calls the tests used to build their fixtures with PyMuPDF
(``new_page``, ``insert_text``, ``draw_line``, ``get_text("words")``, ``tobytes`` ...), in the same
top-left, y-down page coordinates, and write what PyMuPDF wrote for them: text in a Base-14 or CJK
font that is not embedded, lines, rectangles and curves as the same operators, StrikeOut
annotations with the same quad points and appearance. So a fixture reads as it did when the tests
built it with PyMuPDF. reportlab (a dev dependency) writes the document and embeds TrueType fonts
and images; pypdf then adds the fonts the content names, transparency, annotations, pages of
other files, edits to objects and encryption. Reading a page back (its words, a render) goes
through the package, with PDFium.
"""
import contextlib
import io
import math
import re

import numpy as np
import pypdf
from PIL import Image
from pypdf.generic import (ArrayObject, DecodedStreamObject, DictionaryObject, FloatObject,
                           NameObject, NumberObject, TextStringObject)
from reportlab.lib.utils import ImageReader
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.pdfgen import canvas as rl_canvas

from pdf_strikethrough._backend import Point, Rect

__all__ = ["Doc", "Page", "Pixmap", "Point", "Rect", "GRAY", "RGB", "VERA", "X_TOP", "T_TOP",
           "ANNOT_HIDDEN", "ANNOT_NO_VIEW", "has_glyphs", "open_pdf", "rotation", "text_length"]

# PyMuPDF's short names for the Base-14 fonts, as it wrote them (/BaseFont, /WinAnsiEncoding);
# a full Base-14 name is also accepted, as it is.
BASE14 = {"helv": "Helvetica", "heit": "Helvetica-Oblique", "hebo": "Helvetica-Bold",
          "hebi": "Helvetica-BoldOblique", "tiro": "Times-Roman", "tiit": "Times-Italic",
          "tibo": "Times-Bold", "tibi": "Times-BoldItalic", "cour": "Courier",
          "coit": "Courier-Oblique", "cobo": "Courier-Bold", "cobi": "Courier-BoldOblique",
          "symb": "Symbol", "zadb": "ZapfDingbats"}
_FULL = set(BASE14.values())
# Its CJK fonts: a Type0 font over a CID font that is not embedded, text in UTF-16BE.
CJK = {"china-s": ("Heiti", "UniGB-UTF16-H", "GB1", 5),
       "japan": ("Gothic", "UniJIS-UTF16-H", "Japan1", 6)}
# Combining marks no Base-14 font has, on the six codes WinAnsi leaves unused: a font named
# ``"<short name>+marks"`` (``"tiro+marks"``) is that Base-14 font with each of these read as its
# mark (its ToUnicode map) and given no advance (its /Widths). What it draws for them is not the
# mark, which is all the tests of the text need.
MARKS = {"\u0305": 0x7F, "\u0336": 0x81, "\u0335": 0x8D, "\u0337": 0x8F, "\u0338": 0x90,
         "\u0301": 0x9D}
# Symbol in its own encoding (``"symbol"``), for the characters the tests set in it.
SYMBOL = {"\u221a": 0xD6}

# The top of 'x' and of 'T' in em, as PyMuPDF measured the glyphs it drew these fonts with
# (``Font(name).glyph_bbox(ord(c)).y1``, PyMuPDF 1.28.2): where the tests place a strike line.
X_TOP = {"helv": 0.5240000486373901, "hebo": 0.5400000214576721, "tiro": 0.45000001788139343,
         "tibo": 0.4610000252723694, "cour": 0.4190000295639038, "cobo": 0.42500001192092896}
T_TOP = {"cobo": 0.5640000104904175}

GRAY, RGB = "gray", "rgb"
ANNOT_HIDDEN, ANNOT_NO_VIEW = 2, 32     # annotation flags (/F): Hidden, NoView
_RL_PREAMBLE = b"1 0 0 1 0 0 cm  BT /F1 12 Tf 14.4 TL ET\n"


def _vera():
    import reportlab
    from pathlib import Path
    return str(Path(reportlab.__file__).parent / "fonts" / "Vera.ttf")


VERA = _vera()      # Bitstream Vera Sans, shipped with reportlab under a permissive licence


def _n(v):
    """A number as a content stream writes it."""
    s = f"{float(v):.5f}".rstrip("0").rstrip(".")
    return "0" if s in ("", "-0") else s


def _color(c, stroke):
    """The operator setting color `c` (an (r, g, b) tuple, or a 1-tuple / number for gray)."""
    if isinstance(c, (int, float)):
        c = (c,)
    if len(c) == 1:
        return f"{_n(c[0])} {'G' if stroke else 'g'}"
    return " ".join(_n(v) for v in c) + (" RG" if stroke else " rg")


def _known(fontname):
    """Whether `fontname` is a font :meth:`Page.insert_text` sets text in."""
    if fontname.endswith("+marks"):
        fontname = fontname[:-len("+marks")]
    return fontname in BASE14 or fontname in _FULL or fontname in CJK or fontname == "symbol"


def _base(fontname):
    """The Base-14 font a (non-CJK) font name sets its text in."""
    if fontname == "symbol":
        return "Symbol"
    name = fontname[:-len("+marks")] if fontname.endswith("+marks") else fontname
    return BASE14.get(name, name)


def _codes(text, fontname):
    """`text` as the font's codes: UTF-16BE for a CJK font; otherwise one byte a character, as
    PyMuPDF wrote it (Latin-1, anything else 0xB7), the marks and Symbol's characters on theirs."""
    if fontname in CJK:
        return text.encode("utf-16-be")
    own = SYMBOL if fontname == "symbol" else MARKS if fontname.endswith("+marks") else {}
    return bytes(own[c] if c in own else ord(c) if ord(c) < 256 else 0xB7 for c in text)


def _widths(fontname):
    """The font's advance per code (thousandths of an em): its AFM widths, a mark's 0."""
    if fontname == "symbol":
        return pdfmetrics.getFont("Symbol").widths
    w = list(pdfmetrics.getFont(_base(fontname)).widths)
    if fontname.endswith("+marks"):
        for code in MARKS.values():
            w[code] = 0
    return w


def text_length(text, fontsize=11, fontname="helv"):
    """The advance of `text` in a Base-14 font (its AFM widths, as PyMuPDF's get_text_length;
    a combining mark of a ``+marks`` font advances nothing)."""
    if fontname in BASE14 or fontname in _FULL:
        return pdfmetrics.stringWidth(text, _base(fontname), fontsize)
    w = _widths(fontname)
    return sum(w[c] for c in _codes(text, fontname)) * fontsize / 1000


def has_glyphs(fontfile, text):
    """Whether the TrueType font file has a glyph for every character of `text` but spaces
    (False for a font reportlab cannot read)."""
    try:
        face = pdfmetrics.getFont(_ttf(fontfile)).face
    except Exception:
        return False
    return all(ord(c) in face.charToGlyph for c in text if not c.isspace())


def rotation(deg):
    """The matrix rotating by `deg` degrees, as (a, b, c, d, e, f)."""
    r = math.radians(deg)
    c, s = round(math.cos(r), 7), round(math.sin(r), 7)
    return (c, s, -s, c, 0.0, 0.0)


@contextlib.contextmanager
def _pdfium():
    """The package's backend reading with PDFium, whatever the test's switches."""
    from pdf_strikethrough import _backend
    saved = _backend.TEXT_LIBRARY, _backend.GRAPHICS_LIBRARY, _backend.DOCUMENT_LIBRARY
    _backend.TEXT_LIBRARY = _backend.GRAPHICS_LIBRARY = _backend.DOCUMENT_LIBRARY = "pdfium"
    try:
        yield _backend
    finally:
        _backend.TEXT_LIBRARY, _backend.GRAPHICS_LIBRARY, _backend.DOCUMENT_LIBRARY = saved


def open_pdf(obj):
    """A :class:`Doc` or :class:`Page` as the package's own (``pdf_strikethrough.open_pdf``:
    the document written and opened; a page as the same page of it); anything else as it is."""
    import pdf_strikethrough as st
    if isinstance(obj, Page):
        return st.open_pdf(obj.parent.tobytes())[obj.number]
    if isinstance(obj, Doc):
        return st.open_pdf(obj.tobytes())
    return obj


class Pixmap:
    """A raster: ``samples`` (bytes, row by row), ``width``, ``height`` and ``n`` (1 gray, 3
    RGB), from a uint8 numpy array (H, W) or (H, W, 3), and its resolution ``dpi`` (a render's,
    or 96), which its PNG records as PyMuPDF's did."""

    def __init__(self, array, dpi=96):
        self.array = np.ascontiguousarray(array, dtype=np.uint8)
        self.height, self.width = self.array.shape[:2]
        self.n = 1 if self.array.ndim == 2 else self.array.shape[2]
        self.dpi = dpi

    @classmethod
    def filled(cls, width, height, value, n=1):
        shape = (height, width) if n == 1 else (height, width, n)
        return cls(np.full(shape, value, np.uint8))

    @property
    def samples(self):
        return self.array.tobytes()

    def image(self):
        return Image.fromarray(self.array, "L" if self.n == 1 else "RGB")

    def tobytes(self, fmt="png"):
        buf = io.BytesIO()
        self.image().save(buf, fmt.upper(), dpi=(self.dpi, self.dpi))
        return buf.getvalue()


class Annot:
    """A StrikeOut annotation as the page will write it: its quads (top-left page coordinates,
    each ``(x0, y0, x1, y1)``), color, flags and author (``set_info(title=...)``)."""

    def __init__(self, page, quads):
        self.page, self.quads = page, quads
        self.stroke, self.flags, self.title = (1, 0, 0), 4, None

    def set_flags(self, flags):
        self.flags = flags

    def set_colors(self, stroke=None):
        if stroke is not None:
            self.stroke = tuple(stroke)

    def set_info(self, title=None):
        self.title = title

    def update(self):
        return self


class Shape:
    """A path built from segments and painted once (``new_shape``): only what the tests use."""

    def __init__(self, page):
        self.page, self.ops = page, []

    def draw_bezier(self, p0, p1, p2, p3):
        H = self.page.height
        self.ops.append(f"{_n(p0[0])} {_n(H - p0[1])} m\n"
                        + " ".join(f"{_n(p[0])} {_n(H - p[1])}" for p in (p1, p2, p3)) + " c")

    def finish(self, width=1, color=(0,), close_path=True):
        w = "" if width == 1 else f"{_n(width)} w\n"
        h = "h\n" if close_path else ""
        self.ops.append(f"{w}{h}{_color(color, True)} S")

    def commit(self):
        self.page._raw("q\n" + "\n".join(self.ops) + "\nQ")


class Page:
    """One page: what is drawn on it, in order, written when the document is."""

    def __init__(self, doc, width, height):
        self.parent, self.width, self.height = doc, float(width), float(height)
        self.rotation, self.ops, self.annots, self.gstates = 0, [], [], {}
        self.fonts = set()

    @property
    def number(self):
        return self.parent.pages.index(self)

    @property
    def rect(self):
        """The page as displayed: its rotation applied."""
        w, h = self.width, self.height
        return Rect(0, 0, h, w) if self.rotation % 180 else Rect(0, 0, w, h)

    def set_rotation(self, deg):
        self.rotation = deg % 360

    # --------------------------------------------------------------- content

    def _raw(self, ops, first=False):
        ops = ops if isinstance(ops, str) else ops.decode("latin-1")
        for name in re.findall(r"/([A-Za-z0-9+-]+)\s+[\d.]+\s+Tf", ops):
            if _known(name):
                self.fonts.add(name)
        if first:
            self.ops.insert(0, ("raw", ops))
        else:
            self.ops.append(("raw", ops))

    def raw(self, ops, first=False):
        """Content stream operators as given (str or bytes), after what is drawn so far (or
        before it: `first`). A Base-14 or CJK font it names by PyMuPDF's name gets its resource."""
        self._raw(ops, first)

    def insert_text(self, point, text, fontsize=11, fontname="helv", color=None,
                    render_mode=0, rotate=0, morph=None):
        """One line of text with its baseline starting at `point`. Returns where the pen ends
        (None for rotated or CJK text)."""
        assert "\n" not in text, "one line only"
        assert _known(fontname), fontname
        codes = _codes(text, fontname)
        x, y = float(point[0]), self.height - float(point[1])
        cm = ""
        if rotate % 360:
            a, b, c, d, _e, _f = rotation(rotate)
            cm = f"{_n(a)} {_n(b)} {_n(c)} {_n(d)} 0 0 cm\n"
            x, y = a * x + b * y, c * x + d * y
        elif morph is not None:
            fix, (a, b, c, d, e, f) = morph
            fx, fy = float(fix[0]), self.height - float(fix[1])
            cm = (f"{_n(a)} {_n(b)} {_n(c)} {_n(d)} {_n(fx - (a * fx + c * fy) + e)} "
                  f"{_n(fy - (b * fx + d * fy) + f)} cm\n")
        state = ""
        if color is not None:
            state += f"{_color(color, True)} {_color(color, False)} "
        if render_mode:
            state += f"{render_mode} Tr {_n(0.05 * fontsize)} w 1 M "
        self._raw(f"q\nBT\n{cm}1 0 0 1 {_n(x)} {_n(y)} Tm\n/{fontname} {_n(fontsize)} Tf "
                  f"{state}[<{codes.hex()}>]TJ\nET\nQ")
        if cm or fontname in CJK:
            return None
        return Point(float(point[0]) + text_length(text, fontsize, fontname), float(point[1]))

    def insert_ttf(self, point, text, fontfile=VERA, fontsize=11, color=None):
        """Text in a TrueType font embedded by reportlab (with its ToUnicode map), baseline at
        `point`."""
        self.ops.append(("ttf", fontfile, float(fontsize), float(point[0]),
                         self.height - float(point[1]), text, color))

    def insert_textbox(self, rect, text, fontsize=11, fontfile=VERA):
        """`text` in a TrueType font (as :meth:`insert_ttf`), wrapped at spaces to the width of
        `rect`, lines 1.2 sizes apart from its top. Returns the height left below the last line
        (negative: the text did not fit)."""
        name, r = _ttf(fontfile), Rect(rect)
        lines = []
        for word in text.split():
            trial = f"{lines[-1]} {word}" if lines else word
            if lines and pdfmetrics.stringWidth(trial, name, fontsize) <= r.width:
                lines[-1] = trial
            else:
                lines.append(word)
        lead = 1.2 * fontsize
        for i, line in enumerate(lines):
            self.insert_ttf((r.x0, r.y0 + fontsize + i * lead), line, fontfile, fontsize)
        return r.height - len(lines) * lead

    def set_tounicode(self, fontname, cmap):
        """Give the page's font `fontname` (a Base-14 or CJK one it sets text in) the ToUnicode
        map `cmap` (bytes) in place of its own, when the document is written."""
        def swap(writer):
            fonts = writer.pages[self.number]["/Resources"]["/Font"]
            assert "/" + fontname in fonts, f"no font {fontname} on the page"
            stream = DecodedStreamObject()
            stream.set_data(bytes(cmap))
            fonts["/" + fontname][NameObject("/ToUnicode")] = writer._add_object(stream)
        self.parent.edit(swap)

    def draw_line(self, p1, p2, color=(0,), width=1):
        H = self.height
        w = "" if width == 1 else f"{_n(width)} w\n"
        self._raw(f"q\n{_n(p1[0])} {_n(H - p1[1])} m\n{_n(p2[0])} {_n(H - p2[1])} l\n{w}"
                  f"{_color(color, True)} S\nQ")

    def _paint(self, color, fill, fill_opacity=1):
        gs = ""
        if fill_opacity != 1:
            name = f"gsca{int(round(fill_opacity * 1000))}"
            self.gstates[name] = (1, fill_opacity)
            gs = f"/{name} gs\n"
        ops = []
        if color is not None:
            ops.append(_color(color, True))
        if fill is not None:
            ops.append(_color(fill, False))
        op = "B" if color is not None and fill is not None else ("f" if fill is not None else "S")
        return gs, " ".join(ops + [op])

    def draw_rect(self, rect, color=(0,), fill=None, width=1, fill_opacity=1, overlay=True):
        r = Rect(rect)
        gs, paint = self._paint(color, fill, fill_opacity)
        w = "" if width == 1 else f"{_n(width)} w\n"
        self._raw(f"q\n{gs}{_n(r.x0)} {_n(self.height - r.y1)} {_n(r.x1 - r.x0)} "
                  f"{_n(r.y1 - r.y0)} re\n{w}h\n{paint}\nQ", first=not overlay)

    def draw_polyline(self, points, color=(0,), fill=None, width=1, closePath=False):
        H = self.height
        path = f"{_n(points[0][0])} {_n(H - points[0][1])} m\n" + "".join(
            f"{_n(p[0])} {_n(H - p[1])} l\n" for p in points[1:])
        gs, paint = self._paint(color, fill)
        w = "" if width == 1 else f"{_n(width)} w\n"
        self._raw(f"q\n{gs}{path}{w}{'h' + chr(10) if closePath else ''}{paint}\nQ")

    def new_shape(self):
        return Shape(self)

    def insert_image(self, rect, pixmap=None, stream=None, keep_proportion=True):
        """An image (a :class:`Pixmap`, a PIL image, or encoded bytes: `stream`) in `rect`,
        scaled to fit and centred when `keep_proportion`."""
        if stream is not None:
            img = Image.open(io.BytesIO(stream))
            img.load()
        else:
            img = pixmap.image() if isinstance(pixmap, Pixmap) else pixmap
        r = Rect(rect)
        w, h = r.x1 - r.x0, r.y1 - r.y0
        x0, y0 = r.x0, r.y0
        if keep_proportion:
            s = min(w / img.width, h / img.height)
            w2, h2 = img.width * s, img.height * s
            x0, y0, w, h = x0 + (w - w2) / 2, y0 + (h - h2) / 2, w2, h2
        self.ops.append(("image", img, x0, self.height - y0 - h, w, h))

    def add_strikeout_annot(self, where):
        """A StrikeOut annotation over a rect, or over each of several (rects or quads)."""
        items = [where] if isinstance(where, Rect) or (
            len(where) == 4 and all(isinstance(v, (int, float)) for v in where)) else list(where)
        quads = []
        for q in items:
            if hasattr(q, "ul"):        # a quad: its corners' box
                xs, ys = [p[0] for p in q], [p[1] for p in q]
                quads.append((min(xs), min(ys), max(xs), max(ys)))
            else:
                quads.append(tuple(Rect(q)))
        a = Annot(self, quads)
        self.annots.append(a)
        return a

    # --------------------------------------------------------------- reading back

    def get_text(self, kind="words"):
        """The page read back by the package: ``"words"`` (PyMuPDF's word tuples) or
        ``"rawdict"``."""
        data = self.parent.tobytes()
        with _pdfium() as backend, backend.open_source(data) as doc:
            page = doc[self.number]
            if kind == "words":
                return page.words()
            if kind == "rawdict":
                return page.rawdict()
            raise ValueError(kind)

    def get_drawings(self):
        with _pdfium() as backend, backend.open_source(self.parent.tobytes()) as doc:
            return doc[self.number].drawings()

    def get_pixmap(self, dpi=72, colorspace=RGB, clip=None):
        """The page rendered by the package (PDFium at MuPDF's pixmap size); `clip` crops it to
        a rect in page coordinates."""
        with _pdfium() as backend, backend.open_source(self.parent.tobytes()) as doc:
            arr = doc[self.number].render(dpi, colorspace == GRAY)
        if clip is not None:
            s, c = dpi / 72, Rect(clip)
            arr = arr[math.floor(c.y0 * s):math.ceil(c.y1 * s),
                      math.floor(c.x0 * s):math.ceil(c.x1 * s)]
        return Pixmap(arr, dpi)


class Doc:
    """A document of :class:`Page` (and pages copied from other PDFs: :meth:`insert_pdf`)."""

    def __init__(self):
        self.pages, self.edits = [], []

    def new_page(self, width=595, height=842):
        page = Page(self, width, height)
        self.pages.append(page)
        return page

    @property
    def page_count(self):
        return len(self.pages)

    def __len__(self):
        return len(self.pages)

    def __getitem__(self, i):
        return self.pages[i]

    def __iter__(self):
        return iter(self.pages)

    def insert_pdf(self, other):
        """The pages of another document (a :class:`Doc`, or a PDF's bytes) after these."""
        if isinstance(other, Doc):
            for p in other.pages:
                if isinstance(p, Page):
                    q = self.new_page(p.width, p.height)
                    q.rotation, q.ops, q.annots = p.rotation, list(p.ops), list(p.annots)
                    q.gstates, q.fonts = dict(p.gstates), set(p.fonts)
                else:
                    self.pages.append(p)
            return
        reader = pypdf.PdfReader(io.BytesIO(bytes(other)))
        for i in range(len(reader.pages)):
            self.pages.append(_Foreign(reader, i))

    def edit(self, fn):
        """`fn(writer)` runs on the pypdf writer before the document is written (object edits)."""
        self.edits.append(fn)

    def close(self):
        pass

    def tobytes(self, user_pw=None):
        return _write(self, user_pw)

    def save(self, path):
        with open(path, "wb") as fh:
            fh.write(self.tobytes())


class _Foreign:
    """A page copied from another PDF as it is."""

    def __init__(self, reader, index):
        self.reader, self.index = reader, index


# ------------------------------------------------------------------- writing

_TTF = {}


def _ttf(path):
    """The name reportlab knows the TrueType font file by, registered on first use (no shaping:
    each character its glyph)."""
    path = str(path)
    name = _TTF.get(path)
    if name is None:
        name = f"T{len(_TTF)}"
        pdfmetrics.registerFont(TTFont(name, path, shapable=False))
        _TTF[path] = name
    return name


def _reportlab(pages):
    """reportlab's document holding `pages` (:class:`Page`), one each."""
    buf = io.BytesIO()
    c = rl_canvas.Canvas(buf, invariant=1, pageCompression=0)
    for p in pages:
        c.setPageSize((p.width, p.height))
        for op in p.ops:
            if op[0] == "raw":
                c.addLiteral(op[1])
            elif op[0] == "ttf":
                _, path, size, x, y, text, color = op
                c.saveState()
                if color is not None:
                    c.setFillColorRGB(*color)
                c.setFont(_ttf(path), size)
                c.drawString(x, y, text)
                c.restoreState()
            else:
                _, img, x, y, w, h = op
                c.drawImage(ImageReader(img), x, y, w, h)
        c.showPage()
    if not pages:
        c.showPage()
    c.save()
    return buf.getvalue()


def _tounicode(writer, fontname):
    """The ToUnicode map of a ``+marks`` font: each code its WinAnsi character, the marks'
    codes their marks."""
    pairs = []
    marks = {v: k for k, v in MARKS.items()}
    for code in range(0x20, 0x100):
        ch = marks.get(code)
        if ch is None:
            try:
                ch = bytes([code]).decode("cp1252")
            except UnicodeDecodeError:
                continue
        pairs.append(f"<{code:02X}> <{ord(ch):04X}>")
    blocks = "".join(f"{len(pairs[i:i + 100])} beginbfchar\n" + "\n".join(pairs[i:i + 100])
                     + "\nendbfchar\n" for i in range(0, len(pairs), 100))
    cmap = DecodedStreamObject()
    cmap.set_data(("/CIDInit /ProcSet findresource begin 12 dict begin begincmap\n"
                   "/CIDSystemInfo << /Registry (Adobe) /Ordering (UCS) /Supplement 0 >> def\n"
                   "/CMapName /Adobe-Identity-UCS def /CMapType 2 def\n"
                   "1 begincodespacerange <00> <FF> endcodespacerange\n" + blocks
                   + "endcmap CMapName currentdict /CMap defineresource pop end end").encode())
    return writer._add_object(cmap)


def _font(writer, name):
    if name == "symbol":
        return DictionaryObject({
            NameObject("/Type"): NameObject("/Font"), NameObject("/Subtype"): NameObject("/Type1"),
            NameObject("/BaseFont"): NameObject("/Symbol")})
    if name.endswith("+marks"):
        widths = _widths(name)
        return DictionaryObject({
            NameObject("/Type"): NameObject("/Font"), NameObject("/Subtype"): NameObject("/Type1"),
            NameObject("/BaseFont"): NameObject("/" + _base(name)),
            NameObject("/Encoding"): NameObject("/WinAnsiEncoding"),
            NameObject("/FirstChar"): NumberObject(32), NameObject("/LastChar"): NumberObject(255),
            NameObject("/Widths"): ArrayObject(NumberObject(round(w)) for w in widths[32:256]),
            NameObject("/ToUnicode"): _tounicode(writer, name)})
    if name in CJK:
        base, enc, ordering, sup = CJK[name]
        desc = DictionaryObject({
            NameObject("/Type"): NameObject("/FontDescriptor"),
            NameObject("/FontName"): TextStringObject(base),
            NameObject("/FontBBox"): ArrayObject(NumberObject(v) for v in (-200, -200, 1200, 1200)),
            NameObject("/Flags"): NumberObject(4), NameObject("/ItalicAngle"): NumberObject(0),
            NameObject("/Ascent"): NumberObject(1000), NameObject("/Descent"): NumberObject(-200),
            NameObject("/StemV"): NumberObject(80)})
        cid = DictionaryObject({
            NameObject("/Type"): NameObject("/Font"),
            NameObject("/Subtype"): NameObject("/CIDFontType0"),
            NameObject("/BaseFont"): NameObject("/" + base),
            NameObject("/CIDSystemInfo"): DictionaryObject({
                NameObject("/Registry"): TextStringObject("Adobe"),
                NameObject("/Ordering"): TextStringObject(ordering),
                NameObject("/Supplement"): NumberObject(sup)}),
            NameObject("/FontDescriptor"): desc})
        return DictionaryObject({
            NameObject("/Type"): NameObject("/Font"), NameObject("/Subtype"): NameObject("/Type0"),
            NameObject("/BaseFont"): NameObject("/" + base),
            NameObject("/Encoding"): NameObject("/" + enc),
            NameObject("/DescendantFonts"): ArrayObject([cid])})
    return DictionaryObject({
        NameObject("/Type"): NameObject("/Font"), NameObject("/Subtype"): NameObject("/Type1"),
        NameObject("/BaseFont"): NameObject("/" + BASE14.get(name, name)),
        NameObject("/Encoding"): NameObject("/WinAnsiEncoding")})


def _annot(writer, page_ref, a, H, k):
    quads, pts, lines = a.quads, [], []
    for x0, y0, x1, y1 in quads:
        top, bottom = H - y0, H - y1
        pts += [x0, top, x1, top, x0, bottom, x1, bottom]
        y = bottom + (top - bottom) * 3 / 7
        lines.append(f"{_n(x0)} {_n(y)} m\n{_n(x1)} {_n(y)} l\nS")
    xs, ys = pts[0::2], pts[1::2]
    rect = [min(xs) - 0.75, min(ys) - 0.75, max(xs) + 0.75, max(ys) + 0.75]
    ap = DecodedStreamObject()
    ap.set_data((f"{_color(a.stroke, True)}\n.75 w\n" + "\n".join(lines) + "\n").encode())
    ap.update({NameObject("/Type"): NameObject("/XObject"),
               NameObject("/Subtype"): NameObject("/Form"),
               NameObject("/BBox"): ArrayObject(FloatObject(v) for v in rect),
               NameObject("/Matrix"): ArrayObject(NumberObject(v) for v in (1, 0, 0, 1, 0, 0))})
    d = DictionaryObject({
        NameObject("/Type"): NameObject("/Annot"), NameObject("/Subtype"): NameObject("/StrikeOut"),
        NameObject("/C"): ArrayObject(FloatObject(v) for v in a.stroke),
        NameObject("/P"): page_ref, NameObject("/F"): NumberObject(a.flags),
        NameObject("/QuadPoints"): ArrayObject(FloatObject(v) for v in pts),
        NameObject("/Rect"): ArrayObject(FloatObject(v) for v in rect),
        NameObject("/AP"): DictionaryObject({NameObject("/N"): writer._add_object(ap)}),
        NameObject("/NM"): TextStringObject(f"A{k}")})
    if a.title is not None:
        d[NameObject("/T")] = TextStringObject(a.title)
    return writer._add_object(d)


def _entry(res, key):
    """The resources' dictionary `key`, made when missing; edited in place (reportlab shares one
    /Font dictionary between its pages, so a font added for one page is named on all: unused)."""
    if key not in res:
        res[NameObject(key)] = DictionaryObject()
    return res[key].get_object()


def _write(doc, user_pw=None):
    own = [p for p in doc.pages if isinstance(p, Page)]
    made = pypdf.PdfReader(io.BytesIO(_reportlab(own)))
    writer = pypdf.PdfWriter()
    k = 0
    for p in doc.pages:
        if isinstance(p, _Foreign):
            writer.add_page(p.reader.pages[p.index])
            continue
        page = writer.add_page(made.pages[own.index(p)])
        stream = page["/Contents"].get_object()          # one stream: reportlab's own, edited
        data = stream.get_data()
        if data.startswith(_RL_PREAMBLE):
            stream.set_data(data[len(_RL_PREAMBLE):])
        res = page["/Resources"].get_object()
        if p.fonts:
            fonts = _entry(res, "/Font")
            for name in sorted(p.fonts):
                if NameObject("/" + name) not in fonts:
                    fonts[NameObject("/" + name)] = writer._add_object(_font(writer, name))
        if p.gstates:
            gs = _entry(res, "/ExtGState")
            for name, (ca_stroke, ca_fill) in p.gstates.items():
                gs[NameObject("/" + name)] = DictionaryObject({
                    NameObject("/CA"): FloatObject(ca_stroke),
                    NameObject("/ca"): FloatObject(ca_fill)})
        if NameObject("/Trans") in page:
            del page[NameObject("/Trans")]
        page[NameObject("/Rotate")] = NumberObject(p.rotation)
        if p.annots:
            annots = ArrayObject()
            for a in p.annots:
                annots.append(_annot(writer, page.indirect_reference, a, p.height, k))
                k += 1
            page[NameObject("/Annots")] = annots
    for fn in doc.edits:
        fn(writer)
    if user_pw is not None:
        writer.encrypt(user_password=user_pw, owner_password=None, algorithm="RC4-128")
    writer.pdf_header = b"%PDF-1.7"                     # as PyMuPDF wrote it
    buf = io.BytesIO()
    writer.write(buf)
    return buf.getvalue()
