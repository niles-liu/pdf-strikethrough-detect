"""A page's text read with PDFium (pypdfium2), in PyMuPDF's shapes: words, the rawdict and the
dict, as :class:`_backend.Page` hands them on.

Every rule here was measured on PyMuPDF's output (MuPDF, the C library under it, with PyMuPDF's
own corrections) with synthetic pages, and checked on the public corpus: that output is the
specification, their code is not. Coordinates are MuPDF's unrotated page space: the page's
/Rotate is cleared in memory while PDFium builds its text page, and a point ``(x, y)`` of PDF
space is ``(x - crop.left, crop.top - y)``, the crop box as :func:`page_box` reads it.

Characters. PDFium's text page lists them with characters of its own (spaces and line breaks it
infers), dropped here: words are split from geometry instead. They are read in content order:
PDFium puts the text objects of one line in x order, so each object's place in the content (form
XObjects in place) orders them, its characters keeping PDFium's order within it.
- Objects PDFium leaves out: it drops a text object whose bounds have no width, which is mostly
  one glyph with no ink (a space, in Microsoft Word's output each its own object); MuPDF keeps
  it. Each object whose bounds are a point is read back as one space at its origin, with the
  font's U+0020 width as its advance, kept when that origin is inside the crop box. (One with no
  width but some height, text drawn up the page with no ink, stays left out: a known
  difference.) PDFium also drops an object that repeats one of the five text objects before it
  (the same codes at nearly the same place: the overlay mark after a narrow letter, say); MuPDF
  keeps that too. Each one on the page itself (not in a form XObject: a known difference) is read
  on a page of its own, where nothing comes before it, then put back.
- Text: each character's own code (``FPDFText_GetUnicode``), read in one call through the page
  text PDFium hands back whole, which is checked (:func:`_units`: it leaves some characters out,
  U+0093 and U+0094 among them, and marks some U+FFFE). UTF-16 surrogate pairs are joined into one
  character; PDFium's mark for a hyphen it joins across a line break (U+0002; U+FFFE in its page
  text) reads as '-'. PDFium reads a ToUnicode soft hyphen (U+00AD) as '-' too, where MuPDF keeps
  it: a known difference.
- Box: the em box, ``[0, advance] x [descender, ascender]`` times the font size, through the
  character's matrix at its origin, then its bounds. When ascender - descender is under 1 (a
  correction of PyMuPDF's), the box is exactly 1 em of the span size tall: both are scaled by
  ``1 / (ascender - descender)``, and the box stands straight across the line (on the side the
  matrix's vertical points to) rather than through the matrix. The advance is the glyph width of
  the font's own /Widths (character spacing not included).
- Several characters at one origin from one text object are one glyph that maps to several (a
  ligature through ToUnicode, or one PDFium splits): the first gets the glyph's whole box, the
  rest a zero-width box at its end.
- Ascender and descender: the font's (its descriptor's); 0.8 and -0.2 when that ascender is 0 or
  less; for an unembedded font with no descriptor, the standard-14 font MuPDF substitutes for its
  name (:data:`BASE14`, :func:`_base14_for`).
- Clip: a character whose glyph ink lies wholly outside the crop box is left out (a glyph with no
  ink, when its origin is).
- Nonspacing marks (Unicode category Mn: U+0336 overlays, accents, Thai and Indic vowel signs):
  wherever drawn, at the pen end of the character before it in content order, a zero-width box
  there; as drawn when nothing comes before it. A mark up to U+0900 has no advance; one past it
  keeps its advance, so the pen moves on from there. Spacing and enclosing marks and format
  characters stay as drawn. (Right-to-left scripts' marks join words otherwise in MuPDF: a known
  difference.)
- Visibility: ``alpha`` 0 for render mode 3 or 7, or a fill (stroke, for stroke-only text) with
  opacity 0; otherwise the opacity as 0 to 255.

Lines and words. Each character is decided against the one before it, in ems of its own size
(font size times ``sqrt(|det|)`` of its matrix). Its offset from the previous character's pen end
(origin plus advance) along the line's direction is ``along``, across it ``perp``. A new line starts
when its direction is off the line's first character's by more than about 2.56 degrees (dot
product under :data:`SAME_DIR`), or ``|perp|`` or ``|along|`` reaches :data:`LINE_JUMP`; otherwise a
word break comes where ``along`` reaches :data:`SPACE_GAP` after a character that takes one
(:func:`_spaced`: below U+0900, or U+2000 to U+20CF but U+200F). After any other (Devanagari on,
the math operators, CJK) MuPDF adds no word space, so a gap joins the word until it is a new line;
how far off the line the next character sits plays no part. Lines are never rejoined: text that
resumes an earlier line after another one starts a new line. A word is a run of characters between
delimiters (:data:`WORD_DELIMITERS`) or breaks, within one line.
"""
from __future__ import annotations

import ctypes
import math
import re
import struct
import unicodedata

import pypdfium2 as pdfium
import pypdfium2.raw as R

SPACE_GAP = 0.15        # ems along the line past the previous pen end: from here, a word break
LINE_JUMP = 0.8         # ems off the line, or back or ahead along it: from here, a new line
SAME_DIR = 0.999        # cosine of the largest turn a line takes (about 2.56 degrees)
DEFAULT_METRICS = (0.8, -0.2)   # MuPDF's ascender and descender for a font with none

# The characters that split PyMuPDF's words: controls, space, no-break space and the bidi
# embedding marks (native._WORD_DELIMITERS; tests check the two agree).
WORD_DELIMITERS = frozenset(map(chr, [*range(33), 0xA0, *range(0x202A, 0x202F)]))


def _spaced(c):
    """Whether a gap after character `c` can break a word: MuPDF adds a word space after a
    character below U+0900, or in U+2000 to U+20CF (general punctuation, super- and subscripts,
    currency) but U+200F, and after no other."""
    u = ord(c)
    return u < 0x900 or (0x2000 <= u < 0x20D0 and u != 0x200F)


def _f32(v):
    """`v` rounded to single precision, as MuPDF reports a font's metrics."""
    return struct.unpack("f", struct.pack("f", v))[0]


# MuPDF's ascender and descender for the standard 14 fonts it substitutes for an unembedded font
# with no descriptor (measured; its own font files' values, rounded to 3 decimals).
BASE14 = {name: (_f32(a), _f32(d)) for name, (a, d) in {
    "Helvetica": (1.075, -0.299), "Helvetica-Bold": (1.07, -0.307),
    "Helvetica-Oblique": (1.07, -0.284), "Helvetica-BoldOblique": (1.073, -0.309),
    "Times-Roman": (1.053, -0.281), "Times-Bold": (1.044, -0.341),
    "Times-Italic": (0.951, -0.27), "Times-BoldItalic": (0.972, -0.324),
    "Courier": (0.932, -0.317), "Courier-Bold": (1.007, -0.393),
    "Courier-Oblique": (0.92, -0.317), "Courier-BoldOblique": (0.997, -0.393),
    "Symbol": (1.01, -0.293), "ZapfDingbats": (0.819, -0.144)}.items()}

# A glyph that maps to these letters is the ligature at this code point (its width is the font's)
_LIGATURES = {"ff": 0xFB00, "fi": 0xFB01, "fl": 0xFB02, "ffi": 0xFB03, "ffl": 0xFB04, "st": 0xFB06}
_SUBSET = re.compile(r"^[A-Z]{6}\+")
_STYLES = {(False, False): "", (True, False): "-Bold", (False, True): "-Oblique",
           (True, True): "-BoldOblique"}
_TIMES = {(False, False): "Times-Roman", (True, False): "Times-Bold",
          (False, True): "Times-Italic", (True, True): "Times-BoldItalic"}


def _base14_for(name):
    """The standard-14 font MuPDF substitutes for an unembedded font of this name with no
    descriptor: an exact standard name; else the family the name contains (Arial and Helvetica,
    Courier; Symbol and Dingbats by name), Times for any other, with the bold and italic the name
    says."""
    if name in BASE14:
        return name
    low = name.lower()
    if low == "symbol":
        return "Symbol"
    if "dingbats" in low:
        return "ZapfDingbats"
    style = ("bold" in low, "italic" in low or "oblique" in low)
    if "courier" in low:
        return "Courier" + _STYLES[style]
    if "arial" in low or "helvetica" in low:
        return "Helvetica" + _STYLES[style]
    return _TIMES[style]


class _Font:
    """What the text layer reads of one font: its name (subset tag dropped), its ascender and
    descender as MuPDF reports them, and its glyph widths, read on first use."""

    __slots__ = ("raw", "name", "base_name", "asc", "desc", "_widths")

    def __init__(self, raw):
        self.raw = raw
        n = R.FPDFFont_GetBaseFontName(raw, None, 0)
        buf = ctypes.create_string_buffer(max(n, 1))
        if n:
            R.FPDFFont_GetBaseFontName(raw, buf, n)
        self.base_name = buf.value.decode("utf-8", "replace")
        self.name = _SUBSET.sub("", self.base_name)
        f = ctypes.c_float()
        asc = desc = None
        if R.FPDFFont_GetAscent(raw, ctypes.c_float(1000.0), ctypes.byref(f)):
            asc = f.value / 1000
        if R.FPDFFont_GetDescent(raw, ctypes.c_float(1000.0), ctypes.byref(f)):
            desc = f.value / 1000
        # No descriptor: PDFium then reports no weight (no StemV) and no flags but FixedPitch
        # (which it infers from equal widths), except the flags it fills in for a standard-14
        # name; a descriptor without StemV still has its own flags.
        no_descriptor = (not R.FPDFFont_GetIsEmbedded(raw) and R.FPDFFont_GetWeight(raw) == 0
                         and (R.FPDFFont_GetFlags(raw) & ~1 == 0 or self.name in BASE14))
        if no_descriptor:
            asc, desc = BASE14[_base14_for(self.name)]
        elif asc is None or desc is None or asc <= 0:
            asc, desc = DEFAULT_METRICS
        self.asc, self.desc = asc, desc
        self._widths = {}

    def advance(self, code_point):
        """The glyph width in ems of the character `code_point` maps back to, or None."""
        w = self._widths.get(code_point, False)
        if w is False:
            w = None
            if code_point <= 0xFFFF:
                f = ctypes.c_float()
                if R.FPDFFont_GetGlyphWidth(self.raw, code_point, ctypes.c_float(1000.0),
                                            ctypes.byref(f)):
                    w = f.value / 1000
            self._widths[code_point] = w
        return w


class _Run:
    """What one text object's characters share: matrix, font size, span size, direction, font,
    alpha, its place in the content (``order``), its em box (``up``, one em across the line in PDF
    space, and ``asc``/``desc``, the box's top and bottom in ems) and the text page its characters
    are read from (``tp``)."""

    __slots__ = ("m", "tf", "size", "dir", "font", "alpha", "order", "up", "asc", "desc", "tp")


class Char:
    """One character in MuPDF space: text ``c``, ``origin``, ``bbox``, the pen end after it
    (``end``) and its run (:class:`_Run`; None for the space this layer adds at a word
    break)."""

    __slots__ = ("c", "origin", "bbox", "end", "run")

    def __init__(self, c, origin, bbox, end, run):
        self.c, self.origin, self.bbox, self.end, self.run = c, origin, bbox, end, run


def _alpha(obj, mode):
    """A text object's opacity as PyMuPDF's span ``alpha``: 0 when it paints nothing."""
    if mode in (3, 7):
        return 0
    r, g, b, a = (ctypes.c_uint() for _ in range(4))
    get = R.FPDFPageObj_GetStrokeColor if mode in (1, 5) else R.FPDFPageObj_GetFillColor
    if not get(obj, r, g, b, a):
        return 255
    return a.value


def _address_returning(fn):
    """PDFium's `fn` called so that it returns its pointer result as an int (0 for NULL): a
    cheap key, where the binding's own call returns a pointer object to cast."""
    g = type(fn)(ctypes.cast(fn, ctypes.c_void_p).value)
    g.argtypes, g.restype = fn.argtypes, ctypes.c_void_p
    return g


_GET_OBJECT_ADDRESS = _address_returning(R.FPDFText_GetTextObject)


def _units(tp, n):
    """The codes of text page `tp`'s `n` characters, each as ``FPDFText_GetUnicode`` gives it,
    read in one call where that is the same: PDFium's page text has one code per character unless
    it leaves some out (then all are read one by one), and gives U+FFFE where a character's own
    code is U+0000 or PDFium's U+0002 mark for a hyphen joined across a line break (each U+FFFE is
    read again on its own). Measured on synthetic pages (every code point of the Basic
    Multilingual Plane, every surrogate in a pair and lone, a sample of the other planes, glyph
    codes with no ToUnicode entry) and on the public corpus: no other code differs."""
    buf = (ctypes.c_ushort * (n + 1))()
    if R.FPDFText_GetText(tp, 0, n, buf) != n + 1:
        return [R.FPDFText_GetUnicode(tp, k) for k in range(n)]
    units = buf[:n]
    if 0xFFFE in units:
        units = [R.FPDFText_GetUnicode(tp, k) if u == 0xFFFE else u
                 for k, u in enumerate(units)]
    return units


def _then(m, n):
    """The matrix that applies ``m`` and then ``n`` (both ``(a, b, c, d, e, f)``)."""
    a, b, c, d, e, f = m
    A, B, C, D, E, F = n
    return (a * A + b * C, a * B + b * D, c * A + d * C, c * B + d * D,
            e * A + f * C + E, e * B + f * D + F)


def page_box(page):
    """The box a page's coordinates are measured from, ``(left, bottom, right, top)`` in PDF
    space: its crop box (else its media box), inherited from the page tree when the page has
    none of its own, cut to the media box. (pypdfium2's ``get_cropbox`` reads only the page's
    own entries, and falls back to US Letter.)"""
    r = R.FS_RECTF()
    R.FPDF_GetPageBoundingBox(page.raw, r)
    return r.left, r.bottom, r.right, r.top


def _text_objects(raw_page):
    """The page's text objects in content order (form XObjects read in place), as
    ``(address, object, form matrix, index)``: the matrix that takes the object's own to page
    space (None outside forms), and its index among the page's own objects (None inside forms).
    PDFium's text page puts the objects of one line in x order; MuPDF reads them as drawn."""
    out = []
    fm = R.FS_MATRIX()

    def walk(count, get, outer):
        for i in range(count):
            obj = get(i)
            kind = R.FPDFPageObj_GetType(obj)
            if kind == R.FPDF_PAGEOBJ_TEXT:
                out.append((ctypes.cast(obj, ctypes.c_void_p).value, obj, outer,
                            i if outer is None else None))
            elif kind == R.FPDF_PAGEOBJ_FORM:
                R.FPDFPageObj_GetMatrix(obj, fm)
                m = (fm.a, fm.b, fm.c, fm.d, fm.e, fm.f)
                walk(R.FPDFFormObj_CountObjects(obj),
                     lambda j, form=obj: R.FPDFFormObj_GetObject(form, j),
                     m if outer is None else _then(m, outer))
    walk(R.FPDFPage_CountObjects(raw_page), lambda i: R.FPDFPage_GetObject(raw_page, i), None)
    return out


def surely_has_word_text(page):
    """True when the words of :class:`TextLayer` of `page` surely hold one with text (not all
    white space), found from a character or two without reading the layer; None when this
    cannot tell. A character a text object draws makes such a word when its text (as
    ``_read_glyphs`` maps it) has a character that is neither white space nor a word delimiter,
    when ``_place`` keeps it (it drops only a character whose ink box is wholly off the page) and
    when it starts a glyph (one at the origin of the character before it may join that one)."""
    raw_page = page.raw
    rot = R.FPDFPage_GetRotation(raw_page)
    if rot:
        R.FPDFPage_SetRotation(raw_page, 0)
    try:
        tp = R.FPDFText_LoadPage(raw_page)
    finally:
        if rot:
            R.FPDFPage_SetRotation(raw_page, rot)
    if not tp:
        return None
    try:
        L, B, Rr, T = page_box(page)
        n = R.FPDFText_CountChars(tp)
        x, y = ctypes.c_double(), ctypes.c_double()
        l_, r_, b_, t_ = (ctypes.c_double() for _ in range(4))
        prev = None                       # the origin of the last character a text object draws
        i = 0
        while i < n:
            u = R.FPDFText_GetUnicode(tp, i)
            j = i + 1
            if not _GET_OBJECT_ADDRESS(tp, i):
                i = j
                continue
            if 0xD800 <= u < 0xDC00 and j < n and 0xDC00 <= R.FPDFText_GetUnicode(tp, j) < 0xE000:
                text = chr(0x10000 + ((u - 0xD800) << 10) + (R.FPDFText_GetUnicode(tp, j) - 0xDC00))
                j += 1
            else:
                text = "-" if u in (2, 0xFFFE) else chr(u)
            R.FPDFText_GetCharOrigin(tp, i, x, y)
            at = (x.value, y.value)
            if at != prev and any(c not in WORD_DELIMITERS and not c.isspace() for c in text):
                if not R.FPDFText_GetCharBox(tp, i, l_, r_, b_, t_) or not (
                        r_.value < L or l_.value > Rr or t_.value < B or b_.value > T):
                    return True
            prev = at
            i = j
        return None
    finally:
        R.FPDFText_ClosePage(tp)


class TextLayer:
    """The text of one PDFium page (a ``pypdfium2.PdfPage``) as characters and lines, read once.
    :meth:`words`, :meth:`rawdict`, :meth:`text_dict` and :meth:`font_names` give PyMuPDF's
    shapes."""

    def __init__(self, page):
        self.lines = []          # [[Char, ...], ...]; a Char with run None is a word break
        self.fonts = {}          # font handle address -> _Font
        self._read(page)

    # ---- characters -------------------------------------------------------------------------
    def _read(self, page):
        raw_page = page.raw
        rot = R.FPDFPage_GetRotation(raw_page)
        if rot:
            R.FPDFPage_SetRotation(raw_page, 0)
        try:
            tp = R.FPDFText_LoadPage(raw_page)
        finally:
            if rot:
                R.FPDFPage_SetRotation(raw_page, rot)
        if not tp:
            return
        opened, undo = [tp], []        # text pages open while characters are placed; put-backs
        try:
            self._read_chars(page, tp, opened, undo)
        finally:
            for t in opened:
                R.FPDFText_ClosePage(t)
            for fn in undo:
                fn()
            for f in self.fonts.values():     # handles die with the document: keep none
                if f is not None:
                    f.raw = None

    def _read_chars(self, page, tp, opened, undo):
        L, B, Rr, T = page_box(page)
        runs = {}
        objects = _text_objects(page.raw)
        order = {obj[0]: k for k, obj in enumerate(objects)}
        glyphs = []              # (text, origin x, origin y, run, first char index), PDF space
        self._read_glyphs(tp, runs, order, glyphs)
        spaces, repeats = self._left_out(objects, runs)
        glyphs.extend(spaces)
        if repeats:
            self._read_back(page, repeats, runs, order, glyphs, opened, undo)
        glyphs.sort(key=lambda g: (g[3].order, g[4]))      # content order (stable within)
        self._place(glyphs, L, B, Rr, T)

    def _read_glyphs(self, tp, runs, order, glyphs):
        """Append text page `tp`'s glyphs to `glyphs`, the runs of their objects to `runs`."""
        n = R.FPDFText_CountChars(tp)
        if n <= 0:
            return
        units = _units(tp, n)
        x, y = ctypes.c_double(), ctypes.c_double()
        m = R.FS_MATRIX()
        get_obj, get_key, get_origin = R.FPDFText_GetTextObject, _GET_OBJECT_ADDRESS, \
            R.FPDFText_GetCharOrigin
        rect = R.FS_RECTF()
        last_box = None
        start = len(glyphs)
        i = 0
        while i < n:
            u = units[i]
            key = get_key(tp, i)
            if not key:                  # a character PDFium inferred: no text object draws it
                i += 1
                continue
            run = runs.get(key)
            if run is None:
                R.FPDFText_GetMatrix(tp, i, m)
                run = runs[key] = self._run(get_obj(tp, i), (m.a, m.b, m.c, m.d),
                                            R.FPDFText_GetFontSize(tp, i))
                run.order = order.get(key, len(order))
                run.tp = tp
            get_origin(tp, i, x, y)
            ox, oy = x.value, y.value
            j = i + 1
            if 0xD800 <= u < 0xDC00 and j < n and 0xDC00 <= units[j] < 0xE000:
                text = chr(0x10000 + ((u - 0xD800) << 10) + (units[j] - 0xDC00))
                j += 1
            else:
                text = "-" if u in (2, 0xFFFE) else chr(u)
            if (len(glyphs) > start and glyphs[-1][3] is run and glyphs[-1][1] == ox
                    and glyphs[-1][2] == oy):
                # one glyph PDFium split into several characters: same origin, same loose box
                if last_box is None:
                    R.FPDFText_GetLooseCharBox(tp, glyphs[-1][4], rect)
                    last_box = (rect.left, rect.bottom, rect.right, rect.top)
                R.FPDFText_GetLooseCharBox(tp, i, rect)
                if last_box == (rect.left, rect.bottom, rect.right, rect.top):
                    glyphs[-1] = (glyphs[-1][0] + text, ox, oy, run, glyphs[-1][4])
                    i = j
                    continue
            glyphs.append((text, ox, oy, run, i))
            last_box = None
            i = j

    def _left_out(self, objects, runs):
        """The text objects PDFium left out of its text page: a space glyph
        ``(" ", x, y, run, -1)`` at the origin of each whose bounds are a point (one glyph with no
        ink), and ``(index, address, object)`` for each with width on the page itself (a
        repeat)."""
        spaces, repeats = [], []
        fm = R.FS_MATRIX()
        l_, b_, r_, t_ = (ctypes.c_float() for _ in range(4))
        for k, (key, obj, outer, top) in enumerate(objects):
            if key in runs or not R.FPDFPageObj_GetBounds(obj, l_, b_, r_, t_):
                continue
            if r_.value - l_.value > 1e-3:
                if top is not None:   # in a form it stays left out (a known difference)
                    repeats.append((top, key, obj))
                continue
            if t_.value - b_.value > 1e-3:
                continue              # no width but tall (text up the page): a known difference
            R.FPDFPageObj_GetMatrix(obj, fm)
            m = (fm.a, fm.b, fm.c, fm.d, fm.e, fm.f)
            if outer is not None:
                m = _then(m, outer)
            size = ctypes.c_float()
            if not R.FPDFTextObj_GetFontSize(obj, size):
                continue
            run = self._run(obj, m[:4], size.value)
            run.order = k
            run.tp = None
            spaces.append((" ", m[4], m[5], run, -1))
        return spaces, repeats

    def _read_back(self, page, repeats, runs, order, glyphs, opened, undo):
        """Read the objects PDFium dropped as repeats of earlier ones (`repeats`, from
        :meth:`_left_out`): moved onto a page of their own, where nothing comes before them, read
        there (those that repeat one another in turns), and put back in place once read."""
        doc, raw_page = page.pdf.raw, page.raw
        at = R.FPDF_GetPageCount(doc)
        tmp = R.FPDFPage_New(doc, at, 612.0, 792.0)
        if not tmp:
            return
        moved = []
        for top, key, obj in sorted(repeats, key=lambda r: -r[0]):
            if R.FPDFPage_RemoveObject(raw_page, obj):
                moved.append((top, key, obj))
        moved.reverse()
        for _, _, obj in moved:
            R.FPDFPage_InsertObject(tmp, obj)
        waiting = {key: obj for _, key, obj in moved}

        def put_back():
            for obj in waiting.values():
                R.FPDFPage_RemoveObject(tmp, obj)
            for top, _, obj in moved:          # in page order: each back at its own index
                R.FPDFPage_InsertObjectAtIndex(raw_page, obj, top)
            R.FPDF_ClosePage(tmp)
            R.FPDFPage_Delete(doc, at)
        undo.append(put_back)
        while waiting:
            tp = R.FPDFText_LoadPage(tmp)
            if not tp:
                return
            opened.append(tp)
            self._read_glyphs(tp, runs, order, glyphs)
            read = [key for key in waiting if key in runs]
            if not read:
                return
            for key in read:
                R.FPDFPage_RemoveObject(tmp, waiting.pop(key))

    def _run(self, obj, m, tf):
        """The run of text object `obj`: `m` its matrix's ``(a, b, c, d)`` in page space, `tf` its
        font size."""
        run = _Run()
        a, b, c, d = run.m = m
        run.tf = tf
        run.size = tf * math.sqrt(abs(a * d - b * c))
        h = math.hypot(a, b)
        run.dir = (a / h, -b / h) if h else (1.0, 0.0)
        font = R.FPDFTextObj_GetFont(obj)
        fk = ctypes.cast(font, ctypes.c_void_p).value if font else 0
        f = self.fonts.get(fk)
        if f is None:
            f = self.fonts[fk] = _Font(font) if font else None
        run.font = f
        run.alpha = _alpha(obj, R.FPDFTextObj_GetTextRenderMode(obj))
        asc, desc = (f.asc, f.desc) if f else DEFAULT_METRICS
        span = asc - desc
        run.up = (c * tf, d * tf)            # the box through the matrix
        if 0 < span < 1:
            # exactly one em of the span size tall, straight across the line, on the side the
            # matrix's vertical points to
            asc, desc = asc / span, desc / span
            if h:
                px, py = -b / h, a / h
                if px * c + py * d < 0:
                    px, py = -px, -py
                run.up = (px * run.size, py * run.size)
        run.asc, run.desc = asc, desc
        return run

    def _place(self, glyphs, L, B, Rr, T):
        """Glyphs to characters with MuPDF's boxes, clipped, then to lines."""
        chars = []
        l_, r_, b_, t_ = (ctypes.c_double() for _ in range(4))
        for k, (text, ox, oy, run, first) in enumerate(glyphs):
            font = run.font
            a, b, c, d = run.m
            s = run.tf
            ux, uy = run.up
            asc, desc = run.asc, run.desc
            adv = None
            mark = (len(text) == 1 and text >= "\u0300" and chars
                    and unicodedata.category(text) == "Mn")
            if first < 0:                 # a glyph PDFium left out: a space with no ink
                if not (L <= ox <= Rr and B <= oy <= T):
                    continue
                adv = (font.advance(0x20) if font is not None else None) or 0.0
            elif mark and text <= "\u0900":
                adv = 0.0                 # a diacritic (U+0300 to U+0900): no advance
            elif font is not None:
                if len(text) == 1:
                    adv = font.advance(ord(text))
                    if adv == 0:          # a combining mark, or a code point the font lacks
                        adv = self._zero_checked(run.tp, first, ox, oy, a, b, s, glyphs, k)
                elif text in _LIGATURES:
                    width = font.advance(_LIGATURES[text])
                    letter = font.advance(ord(text[0]))
                    if width is not None and (letter is None or width > letter + 1e-6):
                        adv = self._ligature_advance(run.tp, first, width, ox, oy, a, b, s)
            if adv is None:
                adv = self._fallback_advance(run.tp, first, ox, oy, a, b, s, glyphs, k)
            dx, dy = a * adv * s, b * adv * s
            ex, ey = ox + dx, oy + dy                            # pen end, PDF space
            lx, ly = ox + ux * desc, oy + uy * desc              # the em box: these two corners
            hx, hy = ox + ux * asc, oy + uy * asc                # and each moved by (dx, dy)
            x0 = (lx if lx < hx else hx) + (dx if dx < 0 else 0.0)
            x1 = (hx if lx < hx else lx) + (dx if dx > 0 else 0.0)
            y0 = (ly if ly < hy else hy) + (dy if dy < 0 else 0.0)
            y1 = (hy if ly < hy else ly) + (dy if dy > 0 else 0.0)
            if first >= 0 and not (L <= x0 and x1 <= Rr and B <= y0 and y1 <= T):
                if R.FPDFText_GetCharBox(run.tp, first, l_, r_, b_, t_) and (
                        r_.value < L or l_.value > Rr or t_.value < B or b_.value > T):
                    continue             # its ink is wholly off the page
            if mark:                      # a nonspacing mark sits at the previous pen end
                at = chars[-1].end
                ox, oy = at[0] + L, T - at[1]
                lx, ly = ox + ux * desc, oy + uy * desc
                hx, hy = ox + ux * asc, oy + uy * asc
                chars.append(Char(text, at, (min(lx, hx) - L, T - max(ly, hy), max(lx, hx) - L,
                                             T - min(ly, hy)), (ox + dx - L, T - oy - dy), run))
                continue
            bbox = (x0 - L, T - y1, x1 - L, T - y0)
            end = (ex - L, T - ey)
            chars.append(Char(text[0], (ox - L, T - oy), bbox, end, run))
            if len(text) > 1:             # the rest of a glyph that maps to several characters
                fx0, fx1 = sorted((lx + dx - L, hx + dx - L))     # its far edge
                fy0, fy1 = sorted((T - ly - dy, T - hy - dy))
                zero = (fx0, fy0, fx1, fy1)
                chars.extend(Char(extra, end, zero, end, run) for extra in text[1:])
        self._lines(chars)

    @staticmethod
    def _far_side(tp, i, get_box, ox, oy, a, b, s):
        """How far char `i`'s box (`get_box`: PDFium's loose or tight box) reaches past its origin
        along its direction, in ems; 0 when it reaches no further."""
        rect = R.FS_RECTF()
        if get_box is R.FPDFText_GetLooseCharBox:
            if not get_box(tp, i, rect):
                return 0.0
            left, right, bottom, top = rect.left, rect.right, rect.bottom, rect.top
        else:
            l_, r_, b_, t_ = (ctypes.c_double() for _ in range(4))
            if not get_box(tp, i, l_, r_, b_, t_):
                return 0.0
            left, right, bottom, top = l_.value, r_.value, b_.value, t_.value
        h = math.hypot(a, b) * s
        if not h:
            return 0.0
        ux, uy = a * s / h, b * s / h
        far = max((px - ox) * ux + (py - oy) * uy for px in (left, right) for py in (bottom, top))
        return max(far, 0.0) / h

    def _zero_checked(self, tp, i, ox, oy, a, b, s, glyphs, k):
        """The advance of a char whose font width reads 0: 0 when PDFium's loose box (advance
        and ink together) reaches no further than its ink (a combining mark), else as
        :meth:`_fallback_advance` finds it (PDFium found no width for the code point, but
        positioned the glyph by its real one)."""
        loose = self._far_side(tp, i, R.FPDFText_GetLooseCharBox, ox, oy, a, b, s)
        ink = self._far_side(tp, i, R.FPDFText_GetCharBox, ox, oy, a, b, s)
        tol = 0.01 / max(math.hypot(a, b) * s, 1e-9)
        if loose <= ink + tol:
            return 0.0
        return self._fallback_advance(tp, i, ox, oy, a, b, s, glyphs, k)

    def _fallback_advance(self, tp, i, ox, oy, a, b, s, glyphs, k):
        """A glyph's advance in ems when the font's width for its text is not known: PDFium's
        loose box is the advance and the ink together, so its far side is the advance when the
        ink stops short of it; otherwise the advance is no further, and the next glyph of the
        same text object, where it starts no further either, marks it (character spacing
        aside)."""
        loose = self._far_side(tp, i, R.FPDFText_GetLooseCharBox, ox, oy, a, b, s)
        ink = self._far_side(tp, i, R.FPDFText_GetCharBox, ox, oy, a, b, s)
        h = math.hypot(a, b) * s
        tol = 0.01 / max(h, 1e-9)
        if (loose > ink + tol or not h or k + 1 >= len(glyphs)
                or glyphs[k + 1][3] is not glyphs[k][3]):
            return loose
        nx, ny = glyphs[k + 1][1], glyphs[k + 1][2]
        step = ((nx - ox) * a + (ny - oy) * b) * s / (h * h)
        return step if 0 < step <= loose + tol else loose

    def _ligature_advance(self, tp, i, width, ox, oy, a, b, s):
        """A ligature glyph's advance: the font's width for the ligature's code point when
        PDFium's loose box (the advance and the ink together) agrees with it, else None. The
        width agrees when it reaches the loose box's far side, or stops short of it where the ink
        reaches further. (PDFium maps a code point the font does not have to one it has: a
        width no wider than the ligature's first letter is not the ligature's.)"""
        loose = self._far_side(tp, i, R.FPDFText_GetLooseCharBox, ox, oy, a, b, s)
        tol = 0.01 / max(math.hypot(a, b) * s, 1e-9)        # 0.01 pt in ems
        if abs(width - loose) <= tol:
            return width
        if width < loose:
            ink = self._far_side(tp, i, R.FPDFText_GetCharBox, ox, oy, a, b, s)
            if abs(ink - loose) <= tol:
                return width
        return None

    # ---- lines ------------------------------------------------------------------------------
    def _lines(self, chars):
        lines = self.lines
        line = None
        ldx = ldy = 0.0
        prev = None
        for ch in chars:
            run = ch.run
            dx, dy = run.dir
            brk = False
            if line is not None and dx * ldx + dy * ldy >= SAME_DIR:
                em = run.size
                ox, oy = ch.origin[0] - prev.end[0], ch.origin[1] - prev.end[1]
                along = ox * ldx + oy * ldy
                perp = oy * ldx - ox * ldy
                if abs(perp) < LINE_JUMP * em and abs(along) < LINE_JUMP * em:
                    brk = along >= SPACE_GAP * em and _spaced(prev.c)
                else:
                    line = None
            else:
                line = None
            if line is None:
                line = []
                lines.append(line)
                ldx, ldy = dx, dy
            elif brk:
                (px, py), (qx, qy) = prev.end, ch.origin
                line.append(Char(" ", prev.end, (min(px, qx), min(py, qy), max(px, qx),
                                                 max(py, qy)), ch.origin, None))
            line.append(ch)
            prev = ch

    # ---- PyMuPDF's shapes -------------------------------------------------------------------
    def words(self):
        """``(x0, y0, x1, y1, text, block, line, word)`` per word, in line order (one block)."""
        out = []
        x0 = y0 = x1 = y1 = 0.0           # the open word's box, set by its first character
        for ln, line in enumerate(self.lines):
            text = []
            wn = 0
            for ch in [*line, None]:
                if ch is None or ch.c in WORD_DELIMITERS:
                    if text:
                        out.append((x0, y0, x1, y1, "".join(text), 0, ln, wn))
                        wn += 1
                        text = []
                    continue
                b = ch.bbox
                if text:
                    x0, y0 = (b[0] if b[0] < x0 else x0), (b[1] if b[1] < y0 else y0)
                    x1, y1 = (b[2] if b[2] > x1 else x1), (b[3] if b[3] > y1 else y1)
                else:
                    x0, y0, x1, y1 = b
                text.append(ch.c)
        return out

    def _spans(self, line):
        """A line's characters grouped as PyMuPDF's spans (font, size, metrics, alpha)."""
        spans = []
        key = None
        for ch in line:
            run = ch.run
            if run is not None:
                f = run.font
                k = (f.name if f else "", run.size, f.asc if f else DEFAULT_METRICS[0],
                     f.desc if f else DEFAULT_METRICS[1], run.alpha)
                if k != key:
                    key = k
                    spans.append((k, []))
            elif not spans:
                continue
            spans[-1][1].append(ch)
        return spans

    def rawdict(self):
        """``{"blocks": [{"lines": [{"dir", "spans": [{"font", "size", "ascender", "descender",
        "alpha", "chars": [{"c", "bbox", "origin"}]}]}]}]}``, one block."""
        lines = []
        for line in self.lines:
            first = next((c for c in line if c.run is not None), None)
            spans = [{"font": k[0], "size": k[1], "ascender": k[2], "descender": k[3],
                      "alpha": k[4],
                      "chars": [{"c": c.c, "bbox": c.bbox, "origin": c.origin} for c in chars]}
                     for k, chars in self._spans(line)]
            lines.append({"dir": first.run.dir if first else (1.0, 0.0), "spans": spans})
        return {"blocks": [{"lines": lines}] if lines else []}

    def text_dict(self):
        """``{"blocks": [{"lines": [{"spans": [{"font", "size", "text"}]}]}]}``, one block."""
        lines = [{"spans": [{"font": k[0], "size": k[1], "text": "".join(c.c for c in chars)}
                            for k, chars in self._spans(line)]} for line in self.lines]
        return {"blocks": [{"lines": lines}] if lines else []}

    def font_names(self):
        """The base font name of each font the page's text uses (subset tag kept)."""
        return [f.base_name for f in self.fonts.values() if f is not None]


def open_document(source):
    """A ``pypdfium2.PdfDocument`` for a path or PDF bytes."""
    return pdfium.PdfDocument(source)
