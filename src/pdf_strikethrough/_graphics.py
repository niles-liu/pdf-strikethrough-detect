"""A page's drawings, paint order and image boxes read with PDFium (pypdfium2), in the shapes the
package reads from PyMuPDF: ``get_drawings``, the paint log (``get_bboxlog``), the text trace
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

Known differences: a path filled with a shading pattern reads as a white fill (MuPDF: no drawing,
a shading); content in a hidden optional-content group is read (MuPDF leaves it out).
"""
from __future__ import annotations

import ctypes
import math
import struct

import pypdfium2.raw as R

from ._backend import Point, Rect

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


class PageGraphics:
    """What one PDFium page (a ``pypdfium2.PdfPage``) paints, read once: ``drawings`` (dicts in
    ``get_drawings``' shape), ``log`` (``(kind, box)`` per painted operation), ``images`` (boxes)
    and ``text_ops`` (per text object in content order, ``(log index, render mode, opacity)``;
    None for clip-only text)."""

    def __init__(self, page):
        self.drawings, self.log, self.images, self.text_ops = [], [], [], []
        L, _B, _R, T = page.get_cropbox()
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
