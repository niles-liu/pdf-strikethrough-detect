"""A page's drawings, paint order and image boxes read with PDFium (pypdfium2), in the shapes of
PyMuPDF's calls: ``get_drawings``, the paint log (``get_bboxlog``), the text trace
(``get_texttrace``) numbered by the same count, and the image boxes (``get_image_info``).

Every rule here was measured on PyMuPDF's output with synthetic pages and checked on the public
corpus: that output is the specification, their code is not. Coordinates are MuPDF's unrotated
page space: a point ``(x, y)`` of PDF space is ``(x - crop.left, crop.top - y)``.

- **Which paths:** those that fill or stroke, on the page and inside form XObjects (read where
  they are drawn); a path that only clips is not a drawing. A point's matrix is its object's,
  then each enclosing form object's (PDFium folds a form's /Matrix into its objects' own).
- **Items:** per subpath, a line between consecutive points and a curve as its four points. A
  line to the current point is dropped unless it follows the moveto. A subpath of a moveto and
  four lines back to its start, closed, whose first edge is horizontal and the rest alternate
  (what ``re`` draws, and ``m l l l h`` in that order) is one ``("re", Rect)`` when the matrix
  keeps the axes (no rotation or skew; flips allowed), else four lines. PDFium adds the closing
  point of a closed subpath itself, so ``m l l l l h`` back to the start reads as ``m l l l h``
  (MuPDF: four lines).
- **Box (``rect``):** the bounds of every point, curve control points included, not widened by
  the stroke.
- **Paint:** ``type`` "f", "s" or "fs"; colors are PDFium's 8-bit RGB over 255 and opacities its
  alpha over 255 (MuPDF converts colors through ICC profiles, so values can differ in the third
  decimal); ``width`` is the line width times the square root of the matrix's determinant.
- **Paint log:** one entry per painted operation in content order: a path's fill, then its
  stroke; a text object by its render mode ("fill-text", "stroke-text", or "ignore-text" for an
  invisible one; clip-only text has none); "fill-image" for an image and "fill-shade" for a
  shading. A drawing's ``seqno`` and a text object's trace ``seqno`` are their entry's index.
- **Image boxes:** images (inline ones too) and shadings, by their bounds.

Annotations. MuPDF paints each annotation's appearance after the page's own content: every
annotation but the widgets (form fields) in /Annots order, then the widgets in that order, each
placed by its appearance's /BBox and /Matrix fitted to its /Rect. It leaves out Link and Popup
annotations and those flagged Hidden, NoView or Invisible. PDFium's page leaves annotations out,
so :func:`flattened` gives a copy of the page with those appearances drawn into its content, and
the drawings, paint log, text and words are read from that copy. Optional content hidden when the
document opens is left out (:mod:`._optional_content`), as MuPDF leaves it out.

Rendering (:func:`render`) draws that same copy on white at MuPDF's pixmap size
(:func:`pixmap_size`), rotation applied; gray is converted from the RGB render as MuPDF converts
it (:func:`_gray`). A scanned page's image drawn one image pixel to one output pixel renders as
MuPDF renders it, also when its edges lie a hair outside whole pixels (:func:`_snaps`); elsewhere
the pixels differ where the libraries draw differently: edges
(anti-aliasing), images scaled up or down (resampling), the glyphs of fonts a file does not embed
(each library substitutes its own), and colors by a level here and there (MuPDF converts them
through color profiles).

Known differences: a path filled with a shading pattern reads as a white fill (MuPDF: no drawing,
a shading). An annotation with no appearance stream gets PDFium's own where it makes one (Text,
FreeText, Square, Circle, Highlight, Underline, Squiggly, StrikeOut, Ink), drawn differently from
the one MuPDF makes (a StrikeOut's line at half the height and 1 pt wide, where MuPDF's sits at
four sevenths and is a sixteenth of the height wide); MuPDF also makes one for eight more
subtypes and for a text field from its value, which are left out here. MuPDF also remakes a text
field's appearance from its value when the form asks for it (/NeedAppearances); here the stored
one is read. An appearance whose /BBox has no width or height, or that has none, is left out
(MuPDF draws it squashed onto an edge of the /Rect); one that names an appearance state it does
not have is left out (MuPDF draws a check mark for a check box); a dictionary of states with no
/AS paints one of them (MuPDF: none). Optional content: see :mod:`._optional_content`.
"""
from __future__ import annotations

import ctypes
import math
import struct

import pypdfium2 as pdfium
import pypdfium2.raw as R

from ._backend import Point, Rect
from ._textlayer import page_box

_TEXT_KINDS = {0: "fill-text", 1: "stroke-text", 2: "fill-text", 3: "ignore-text",
               4: "fill-text", 5: "stroke-text", 6: "fill-text"}     # 7: clip only, not painted


def _f32(v):
    """`v` rounded to single precision, as MuPDF keeps coordinates."""
    return struct.unpack("f", struct.pack("f", v))[0]


def _then(m, n):
    """The matrix that applies ``m`` and then ``n`` (both ``(a, b, c, d, e, f)``)."""
    a, b, c, d, e, f = m
    A, B, C, D, E, F = n
    return (a * A + b * C, a * B + b * D, c * A + d * C, c * B + d * D,
            e * A + f * C + E, e * B + f * D + F)


def _rgba(obj, get):
    """``(r, g, b, alpha)`` of a page object's fill or stroke (`get`), each over 255."""
    r, g, b, a = (ctypes.c_uint() for _ in range(4))
    if not get(obj, r, g, b, a):
        return (0.0, 0.0, 0.0), 1.0
    return (r.value / 255, g.value / 255, b.value / 255), a.value / 255


def _subpaths(obj):
    """A path object's subpaths in its own space: ``(ops, closed)``, ``ops`` a list of
    ``("m", (x, y))``, ``("l", (x, y))`` and ``("c", c1, c2, end)``."""
    out, x, y = [], ctypes.c_float(), ctypes.c_float()
    pending = []
    for k in range(R.FPDFPath_CountSegments(obj)):
        seg = R.FPDFPath_GetPathSegment(obj, k)
        R.FPDFPathSegment_GetPoint(seg, x, y)
        kind, p = R.FPDFPathSegment_GetType(seg), (x.value, y.value)
        if kind == R.FPDF_SEGMENT_MOVETO or not out:
            out.append([[("m", p)], False])
            pending = []
            continue
        ops = out[-1][0]
        if kind == R.FPDF_SEGMENT_BEZIERTO:
            pending.append(p)
            if len(pending) == 3:
                ops.append(("c", *pending))
                pending = []
        else:
            ops.append(("l", p))
        if R.FPDFPathSegment_GetClose(seg):
            out[-1][1] = True
    return out


def _as_rect(ops, closed):
    """The corners of a closed subpath that ``re`` draws (moveto, four lines back to the start,
    the first edge horizontal and the rest alternating), or None."""
    if not closed or len(ops) != 5 or any(op[0] != "l" for op in ops[1:]):
        return None
    p0, p1, p2, p3, p4 = (op[1] for op in ops)
    if p4 == p0 and p1[1] == p0[1] and p2[0] == p1[0] and p3[1] == p2[1] and p3[0] == p0[0]:
        return p0, p1, p2, p3
    return None


def _without_repeats(ops):
    """`ops` less each line to the current point that does not follow the moveto."""
    out = [ops[0]]
    for op in ops[1:]:
        if op[0] == "l" and op[1] == out[-1][-1] and out[-1][0] != "m":
            continue
        out.append(op)
    return out


def frame(page):
    """``(width, height, quarter turns)`` of a PDFium page as MuPDF measures it: its box
    (:func:`page_box`) in single precision, and its /Rotate as PDFium reads it (0 to 3). A
    /Rotate that is not a multiple of 90 (which the PDF spec does not allow) is truncated to one;
    MuPDF disagrees with itself there (its box rounds, its rotation reads 0)."""
    L, B, Rr, T = page_box(page)
    return _f32(Rr - L), _f32(T - B), R.FPDFPage_GetRotation(page.raw)


def page_rect(fr):
    """The page's displayed box ``(0, 0, w, h)`` for its :func:`frame`, rotation applied."""
    w, h, turns = fr
    return (0.0, 0.0, w, h) if turns % 2 == 0 else (0.0, 0.0, h, w)


def to_frame(fr, x0, y0, x1, y1):
    """An unrotated-space box as a box in the page's displayed (rotated) frame, normalized, with
    MuPDF's arithmetic: single precision, rounded after each operation. (When the page's height or
    width falls exactly halfway between two single-precision values, MuPDF's rotation can use the
    other neighbour: the last bit can differ on a rotated page.)"""
    w, h, turns = fr
    x0, y0, x1, y1 = _f32(x0), _f32(y0), _f32(x1), _f32(y1)
    if turns == 1:
        x0, y0, x1, y1 = _f32(h - y1), x0, _f32(h - y0), x1
    elif turns == 2:
        x0, y0, x1, y1 = _f32(w - x1), _f32(h - y1), _f32(w - x0), _f32(h - y0)
    elif turns == 3:
        x0, y0, x1, y1 = y0, _f32(w - x1), y1, _f32(w - x0)
    return min(x0, x1), min(y0, y1), max(x0, x1), max(y0, y1)


def _from_frame(fr, x0, y0, x1, y1):
    """The inverse of :func:`to_frame`: a box in the page's displayed frame as a box in unrotated
    space."""
    w, h, turns = fr
    if turns == 1:
        return y0, h - x1, y1, h - x0
    if turns == 2:
        return w - x1, h - y1, w - x0, h - y0
    if turns == 3:
        return w - y1, x0, w - y0, x1
    return x0, y0, x1, y1


def _side(n, zoom):
    """One side of a render in pixels: `n` points at `zoom` pixels per point, in single precision,
    rounded up once 0.001 is taken off (MuPDF's pixmap sizes, measured)."""
    return math.ceil(_f32(_f32(n * _f32(zoom)) - 0.001))


def pixmap_size(fr, zoom):
    """``(width, height)`` in pixels of the page of :func:`frame` `fr` rendered at `zoom` pixels
    per point, rotation applied, as MuPDF sizes it."""
    _, _, w, h = page_rect(fr)
    return _side(w, zoom), _side(h, zoom)


# An image drawn without rotation or skew at one image pixel to one output pixel, whose edges lie
# outside whole pixels by at most this many pixels, is drawn on those pixels. Measured: MuPDF
# copies pixel for pixel a scan drawn a single-precision step larger than its page (as a writer
# working in single precision leaves one), at every rotation and mirrored, where PDFium resamples
# an image once an edge lies outside its pixel at all (3 to 4% of such a scan's pixels then move,
# by up to 208 levels). For an image placed off its pixels by hand, MuPDF's choice follows its own
# single-precision arithmetic (it copies some within 0.001 px and resamples others); this rule
# takes every edge alike, 0.001 px being more than a single-precision step of a page's size at
# the resolutions rendered here.
_SNAP = 0.001
# where a moved edge is put: this far inside its pixel, clear of PDFium's single-precision
# rounding (PDFium copies an image whose edges lie inside its pixels; measured to 0.4 px)
_INSET = 0.01


def _snaps(page, fr, zoom):
    """The images drawn on `page` (a ``pypdfium2.PdfPage``; not those inside a form XObject) that
    :data:`_SNAP` moves at `zoom` pixels per point: ``(object, its matrix, the matrix to draw it
    with)`` each, the new matrix placing its edges :data:`_INSET` inside the whole pixels."""
    L, _B, _R, T = page_box(page)
    raw = page.raw
    out = []
    for i in range(R.FPDFPage_CountObjects(raw)):
        obj = R.FPDFPage_GetObject(raw, i)
        if R.FPDFPageObj_GetType(obj) != R.FPDF_PAGEOBJ_IMAGE:
            continue
        m = R.FS_MATRIX()
        if not R.FPDFPageObj_GetMatrix(obj, m) or m.b != 0 or m.c != 0 or m.a == 0 or m.d == 0:
            continue
        w, h = ctypes.c_uint(), ctypes.c_uint()
        if not R.FPDFImageObj_GetImagePixelSize(obj, w, h):
            continue
        x0, x1 = sorted((m.e - L, m.e + m.a - L))
        y0, y1 = sorted((T - m.f, T - m.f - m.d))
        box = [v * zoom for v in to_frame(fr, x0, y0, x1, y1)]
        whole = [round(v) for v in box]
        size = (w.value, h.value) if fr[2] % 2 == 0 else (h.value, w.value)
        if (whole[2] - whole[0], whole[3] - whole[1]) != size:
            continue
        past = max(whole[0] - box[0], whole[1] - box[1], box[2] - whole[2], box[3] - whole[3])
        if not 0 < past <= _SNAP:
            continue
        x0, y0, x1, y1 = _from_frame(fr, *((v + d) / zoom for v, d in
                                           zip(whole, (_INSET, _INSET, -_INSET, -_INSET))))
        left, right, bottom, top = x0 + L, x1 + L, T - y1, T - y0
        out.append((obj, m, R.FS_MATRIX(
            right - left if m.a > 0 else left - right, 0, 0,
            top - bottom if m.d > 0 else bottom - top,
            left if m.a > 0 else right, bottom if m.d > 0 else top)))
    return out


def render(page, fr, dpi, gray):
    """`page` (a ``pypdfium2.PdfPage``, as MuPDF paints it: annotations drawn in, hidden optional
    content left out) rendered at `dpi` on white, rotation applied, at MuPDF's size
    (:func:`pixmap_size`): a uint8 numpy array, (H, W) gray or (H, W, 3) RGB. Gray is converted
    from the RGB render as MuPDF converts it (:func:`_gray`). An image that :func:`_snaps` moves
    is drawn moved and put back after the draw. Raises MemoryError when PDFium cannot make a
    bitmap that size."""
    import numpy as np
    w, h = pixmap_size(fr, dpi / 72)
    if w <= 0 or h <= 0:
        rgb = np.full((max(h, 0), max(w, 0), 3), 255, np.uint8)
        return rgb[..., 0].copy() if gray else rgb
    bitmap = R.FPDFBitmap_Create(w, h, 0)
    if not bitmap:
        raise MemoryError(f"cannot render a {w}x{h} pixel page")
    try:
        R.FPDFBitmap_FillRect(bitmap, 0, 0, w, h, 0xFFFFFFFF)
        z = dpi / 72          # PDFium's matrix starts from the page's displayed frame, in points
        moves = _snaps(page, fr, z)
        for obj, _old, new in moves:
            R.FPDFPageObj_SetMatrix(obj, new)
        try:
            # PDFium draws the text itself on every system: on macOS it would otherwise hand most
            # of it to the system's text drawing (CoreGraphics), whose pixels differ from its
            # own. A luminosity soft mask is drawn without the flag, so on macOS text in one
            # still goes there
            R.FPDF_RenderPageBitmapWithMatrix(bitmap, page.raw, R.FS_MATRIX(z, 0, 0, z, 0, 0),
                                              R.FS_RECTF(0, 0, w, h), R.FPDF_NO_NATIVETEXT)
        finally:
            for obj, old, _new in moves:
                R.FPDFPageObj_SetMatrix(obj, old)
        stride = R.FPDFBitmap_GetStride(bitmap)
        buf = ctypes.cast(R.FPDFBitmap_GetBuffer(bitmap),
                          ctypes.POINTER(ctypes.c_ubyte * (stride * h))).contents
        bgrx = np.frombuffer(buf, np.uint8).reshape(h, stride)[:, :w * 4].reshape(h, w, 4)
        # gray straight from the bitmap's channels (no RGB copy); read before the bitmap goes
        return (_gray_of(bgrx[..., 2], bgrx[..., 1], bgrx[..., 0]) if gray
                else bgrx[..., 2::-1].copy())
    finally:
        R.FPDFBitmap_Destroy(bitmap)


# sRGB's colorants' luminance against a D50 white, as MuPDF's gray render weighs them (measured)
_LUMA = (0.2225, 0.7169, 0.0606)


def _gray(rgb):
    """An RGB render's gray as MuPDF renders a page gray: the sRGB-encoded luminance of the
    linear sRGB color, weighted by :data:`_LUMA`, rounded; a pixel whose three channels are equal
    keeps its value. Measured: on scanned pages, the same as MuPDF's gray but for one level on a
    few percent of the colored pixels (MuPDF's color management works from tables); on flat fills
    within one level."""
    return _gray_of(rgb[..., 0], rgb[..., 1], rgb[..., 2])


def _gray_of(r, g, b):
    """:func:`_gray` of the RGB image whose channels are the (H, W) arrays `r`, `g`, `b` (views
    are fine): a new uint8 array."""
    import numpy as np
    out = r.copy()
    colored = (r != g) | (g != b)
    if colored.any():
        c = np.arange(256) / 255.0
        linear = np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)
        y = (linear[r[colored]] * _LUMA[0] + linear[g[colored]] * _LUMA[1]
             + linear[b[colored]] * _LUMA[2])
        v = np.where(y <= 0.0031308, 12.92 * y, 1.055 * np.maximum(y, 0) ** (1 / 2.4) - 0.055)
        out[colored] = np.clip(np.rint(v * 255), 0, 255).astype(np.uint8)
    return out


def image_boxes(page):
    """:class:`PageGraphics`' ``images`` for `page`, read alone: the same walk with the paths
    and the text left unread."""
    graphics = PageGraphics.__new__(PageGraphics)
    graphics._read(page, images_only=True)
    return graphics.images


class PageGraphics:
    """What one PDFium page (a ``pypdfium2.PdfPage``) paints, read once: ``drawings`` (dicts in
    ``get_drawings``' shape), ``log`` (``(kind, box)`` per painted operation), ``images`` (boxes)
    and ``text_ops`` (per text object in content order, ``(log index, render mode, opacity)``;
    None for clip-only text)."""

    def __init__(self, page):
        self._read(page, images_only=False)

    def _read(self, page, images_only):
        self.drawings, self.log, self.images, self.text_ops = [], [], [], []
        self._images_only = images_only
        L, _B, _R, T = page_box(page)
        self._L, self._T = L, T
        raw = page.raw
        self._walk(R.FPDFPage_CountObjects(raw), lambda i: R.FPDFPage_GetObject(raw, i), None)

    def _point(self, m, p):
        x, y = p
        a, b, c, d, e, f = m
        return Point(_f32(a * x + c * y + e - self._L), _f32(self._T - (b * x + d * y + f)))

    def _box(self, obj, outer):
        """An object's bounds (in its parent's space) as a box in MuPDF space."""
        left, bottom, right, top = (ctypes.c_float() for _ in range(4))
        if not R.FPDFPageObj_GetBounds(obj, left, bottom, right, top):
            return None
        m = outer or (1, 0, 0, 1, 0, 0)
        pts = [self._point(m, (x, y)) for x in (left.value, right.value)
               for y in (bottom.value, top.value)]
        return (min(p.x for p in pts), min(p.y for p in pts), max(p.x for p in pts),
                max(p.y for p in pts))

    def _walk(self, count, get, outer):
        fm = R.FS_MATRIX()
        for i in range(count):
            obj = get(i)
            kind = R.FPDFPageObj_GetType(obj)
            if kind in (R.FPDF_PAGEOBJ_PATH, R.FPDF_PAGEOBJ_TEXT) and self._images_only:
                continue
            if kind == R.FPDF_PAGEOBJ_PATH:
                self._path(obj, outer)
            elif kind == R.FPDF_PAGEOBJ_TEXT:
                mode = R.FPDFTextObj_GetTextRenderMode(obj)
                op = _TEXT_KINDS.get(mode)
                if op is None:
                    self.text_ops.append(None)
                    continue
                paint = (R.FPDFPageObj_GetStrokeColor if mode in (1, 5)
                         else R.FPDFPageObj_GetFillColor)
                self.text_ops.append((len(self.log), mode, _rgba(obj, paint)[1]))
                self.log.append((op, self._box(obj, outer)))
            elif kind in (R.FPDF_PAGEOBJ_IMAGE, R.FPDF_PAGEOBJ_SHADING):
                box = self._box(obj, outer)
                if box is not None:
                    self.images.append(box)
                self.log.append(("fill-image" if kind == R.FPDF_PAGEOBJ_IMAGE else "fill-shade",
                                 box))
            elif kind == R.FPDF_PAGEOBJ_FORM:
                R.FPDFPageObj_GetMatrix(obj, fm)
                m = (fm.a, fm.b, fm.c, fm.d, fm.e, fm.f)
                self._walk(R.FPDFFormObj_CountObjects(obj),
                           lambda j, form=obj: R.FPDFFormObj_GetObject(form, j),
                           m if outer is None else _then(m, outer))

    def _path(self, obj, outer):
        fill_mode, stroke = ctypes.c_int(), ctypes.c_int()
        if not R.FPDFPath_GetDrawMode(obj, fill_mode, stroke):
            return
        fills, strokes = fill_mode.value != R.FPDF_FILLMODE_NONE, bool(stroke.value)
        if not (fills or strokes):
            return
        om = R.FS_MATRIX()
        R.FPDFPageObj_GetMatrix(obj, om)
        m = (om.a, om.b, om.c, om.d, om.e, om.f)
        if outer is not None:
            m = _then(m, outer)
        keeps_axes = m[1] == 0 and m[2] == 0
        items, points = [], []
        for ops, closed in _subpaths(obj):
            corners = _as_rect(ops, closed)
            if corners is None:
                ops = _without_repeats(ops)
                corners = _as_rect(ops, closed)
            if corners is not None and keeps_axes:
                pts = [self._point(m, p) for p in corners]
                xs, ys = [p.x for p in pts], [p.y for p in pts]
                items.append(("re", Rect(min(xs), min(ys), max(xs), max(ys))))
                points += pts
                continue
            last = self._point(m, ops[0][1])
            points.append(last)
            for op in ops[1:]:
                pts = [self._point(m, p) for p in op[1:]]
                items.append((op[0], last, *pts))
                points += pts
                last = pts[-1]
        if not points:
            return
        rect = Rect(min(p.x for p in points), min(p.y for p in points),
                    max(p.x for p in points), max(p.y for p in points))
        d = {"seqno": len(self.log), "type": ("f" if fills else "") + ("s" if strokes else ""),
             "rect": rect, "items": items, "color": None, "width": None,
             "stroke_opacity": None, "fill": None, "fill_opacity": None,
             "even_odd": fill_mode.value == R.FPDF_FILLMODE_ALTERNATE if fills else None}
        if fills:
            d["fill"], d["fill_opacity"] = _rgba(obj, R.FPDFPageObj_GetFillColor)
            self.log.append(("fill-path", tuple(rect)))
        if strokes:
            d["color"], d["stroke_opacity"] = _rgba(obj, R.FPDFPageObj_GetStrokeColor)
            w = ctypes.c_float()
            R.FPDFPageObj_GetStrokeWidth(obj, w)
            d["width"] = _f32(w.value * math.sqrt(abs(m[0] * m[3] - m[1] * m[2])))
            h = d["width"] / 2
            self.log.append(("stroke-path", (rect.x0 - h, rect.y0 - h, rect.x1 + h, rect.y1 + h)))
        self.drawings.append(d)

    def text_trace(self, layer):
        """``get_texttrace``'s shape from the text layer (a :class:`_textlayer.TextLayer` of the
        same page): one span per painted text object, ``{"seqno": its log index, "type": its
        render mode, "opacity": its fill alpha (stroke alpha for stroked text), "chars": [...]}``,
        each character ``(code point, None, origin, bbox)``."""
        chars = {}
        for line in layer.lines:
            for ch in line:
                if ch.run is not None and ch.c:
                    chars.setdefault(ch.run.order, []).append(
                        (ord(ch.c[0]), None, ch.origin, ch.bbox))
        return [{"seqno": t[0], "type": t[1], "opacity": t[2], "chars": chars.get(k, [])}
                for k, t in enumerate(self.text_ops) if t is not None]


# ---- annotations ------------------------------------------------------------------------------
_NOT_PAINTED = (R.FPDF_ANNOT_LINK, R.FPDF_ANNOT_POPUP)
_LEFT_OUT = R.FPDF_ANNOT_FLAG_INVISIBLE | R.FPDF_ANNOT_FLAG_HIDDEN | R.FPDF_ANNOT_FLAG_NOVIEW


def _annotations(raw_page):
    """``(subtype, flags, has an /AP)`` per annotation of a page, in /Annots order (None for one
    PDFium cannot open)."""
    out = []
    for i in range(R.FPDFPage_GetAnnotCount(raw_page)):
        annot = R.FPDFPage_GetAnnot(raw_page, i)
        if not annot:
            out.append(None)
            continue
        try:
            out.append((R.FPDFAnnot_GetSubtype(annot), R.FPDFAnnot_GetFlags(annot),
                        bool(R.FPDFAnnot_HasKey(annot, b"AP"))))
        finally:
            R.FPDFPage_CloseAnnot(annot)
    return out


def _painted(info):
    return info is not None and info[0] not in _NOT_PAINTED and not info[1] & _LEFT_OUT


def paints_annotations(page):
    """Whether MuPDF paints any of the page's annotations (see the module docstring)."""
    return any(_painted(a) for a in _annotations(page.raw))


def new_document():
    """An empty PDFium document, for :func:`flattened`'s copies."""
    return pdfium.PdfDocument.new()


def _keep_painted(raw_page, need_appearance):
    """Remove the page's annotations MuPDF does not paint (and, with `need_appearance`, those
    with no appearance stream); return the rest as :func:`_annotations` reads them."""
    kept = []
    for i, info in reversed(list(enumerate(_annotations(raw_page)))):
        if _painted(info) and (info[2] or not need_appearance):
            kept.append(info)
        else:
            R.FPDFPage_RemoveAnnot(raw_page, i)
    kept.reverse()
    return kept


def _make_appearances(raw_page):
    """Have PDFium write the appearance streams it makes for annotations that have none: it does
    when it renders the page with its annotations (here into one pixel)."""
    bitmap = R.FPDFBitmap_Create(1, 1, 0)
    if not bitmap:
        return
    try:
        R.FPDF_RenderPageBitmap(bitmap, raw_page, 0, 0, 1, 1, 0, R.FPDF_ANNOT)
    finally:
        R.FPDFBitmap_Destroy(bitmap)


def _widgets_last(raw_page, widgets):
    """Move the flattened widgets' appearances after every other annotation's. Flattening draws
    the appearances inside one form, the page's last object (drawn with no transform), one form
    each in /Annots order (`widgets`: whether each is a widget); a page that does not hold that
    keeps /Annots order."""
    n = R.FPDFPage_CountObjects(raw_page)
    outer = R.FPDFPage_GetObject(raw_page, n - 1) if n else None
    if (not outer or R.FPDFPageObj_GetType(outer) != R.FPDF_PAGEOBJ_FORM
            or R.FPDFFormObj_CountObjects(outer) != len(widgets)):
        return
    m = R.FS_MATRIX()
    R.FPDFPageObj_GetMatrix(outer, m)
    if (m.a, m.b, m.c, m.d, m.e, m.f) != (1, 0, 0, 1, 0, 0):
        return
    forms = [R.FPDFFormObj_GetObject(outer, j) for j in range(len(widgets))]
    if any(R.FPDFPageObj_GetType(f) != R.FPDF_PAGEOBJ_FORM for f in forms):
        return
    moving = [f for f, w in zip(forms, widgets) if w]
    for f in moving:
        R.FPDFFormObj_RemoveObject(outer, f)
    for f in moving:
        R.FPDFPage_InsertObject(raw_page, f)


def flattened(page, index, into):
    """`page` (a ``pypdfium2.PdfPage``, page `index` of its document) as MuPDF paints it, with
    its annotations' appearances drawn after its content (see the module docstring): a copy
    imported into the document `into` (:func:`new_document`) with the appearances flattened into
    its content, or None when the page has no annotation MuPDF paints. The page itself is not
    changed."""
    if not paints_annotations(page):
        return None
    at = R.FPDF_GetPageCount(into.raw)
    if not R.FPDF_ImportPagesByIndex(into.raw, page.pdf.raw, (ctypes.c_int * 1)(index), 1, at):
        return None
    copy = into[at]
    kept = _keep_painted(copy.raw, need_appearance=False)
    if not all(has_ap for _, _, has_ap in kept):
        _make_appearances(copy.raw)
        kept = _keep_painted(copy.raw, need_appearance=True)
    done = bool(kept) and R.FPDFPage_Flatten(copy.raw, R.FLAT_NORMALDISPLAY) == R.FLATTEN_SUCCESS
    copy.close()                         # flattening rewrites the page: read it again
    if not done:
        R.FPDFPage_Delete(into.raw, at)
        return None
    copy = into[at]
    widgets = [sub == R.FPDF_ANNOT_WIDGET for sub, _, _ in kept]
    if widgets != sorted(widgets):       # a widget before another annotation
        _widgets_last(copy.raw, widgets)
    return copy
