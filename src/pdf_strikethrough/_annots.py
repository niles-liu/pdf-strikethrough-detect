"""A page's markup annotations read from the document's structure with pypdf, in the shape
``_backend.Page.annotations`` gives (PyMuPDF's ``annots()`` as the package reads it).

Every rule here was measured on PyMuPDF's output with synthetic pages: that output is the
specification, its code is not. Coordinates are MuPDF's unrotated page space: a point ``(x, y)``
of PDF space is ``(x - left, top - y)`` of the page's box (:func:`_textlayer.page_box`), whatever
the page's rotation, in MuPDF's arithmetic, single precision rounded after each operation (on a
rotated page this can differ in the last bit from subtracting directly). With `shown` the matrix
from PDF space to the page's displayed (rotated) frame and `back` the one from that frame to the
unrotated one: a QuadPoints point goes through their product; the /Rect goes through `shown`,
is normalized, and goes through `back`.

- **Which:** each dictionary in the page's /Annots whose /Subtype is the one asked for.
- **Hidden:** flagged Hidden (2) or NoView (32), or hidden by its /OC (optional content, by the
  rules of :mod:`._optional_content`); a hidden one gives no other field.
- **vertices:** its /QuadPoints in pairs, an entry that is not a number read as 0 and an odd last
  one dropped; empty without /QuadPoints. **rect:** its /Rect, normalized.
- **info:** ``title`` (/T), ``creationDate`` (/CreationDate), ``modDate`` (/M) and ``id`` (/NM),
  each a text string or "" (any other kind of value reads as "").
- **stroke:** its /C, every component as stored in single precision (an entry that is not a
  number read as 0), whatever their count; ``[]`` without an array.

Known differences: MuPDF lists an annotation hidden by its /OC as shown. On a rotated page whose
box's height or width falls exactly halfway between two single-precision values, MuPDF's
coordinates can differ in the last bits (its rotation uses the other neighbour). An annotation with no
appearance stream gets one from MuPDF, which widens its /Rect by half its line width; here the
/Rect is read as stored (it matters only without /QuadPoints).
"""
from __future__ import annotations

import struct

from pypdf.generic import FloatObject, NumberObject, TextStringObject

_HIDE = 2 | 32                          # Hidden, NoView


def _f32(v):
    return struct.unpack("f", struct.pack("f", v))[0]


def _resolved(v):
    return v.get_object() if hasattr(v, "get_object") else v


def _number(v):
    v = _resolved(v)
    return float(v) if isinstance(v, (NumberObject, FloatObject)) else 0.0


def _text(v):
    """A text string's value. One that starts with the UTF-8 byte order mark is UTF-8 (PDF 2.0), a
    byte that is not valid UTF-8 kept as a lone surrogate (U+DC80 plus the byte): pypdf 6.0 and
    earlier read such a string as PDFDocEncoding, and 7.3 still does when a byte is not valid."""
    v = _resolved(v)
    if not isinstance(v, TextStringObject):
        return ""
    raw = v.get_original_bytes()
    return raw[3:].decode("utf-8", "surrogateescape") if raw[:3] == b"\xef\xbb\xbf" else str(v)


def _times(m, n):
    """The matrix that applies `m` and then `n`, in single precision."""
    a, b, c, d, e, f = m
    A, B, C, D, E, F = n
    return (_f32(a * A + b * C), _f32(a * B + b * D), _f32(c * A + d * C), _f32(c * B + d * D),
            _f32(_f32(_f32(e * A) + _f32(f * C)) + E), _f32(_f32(_f32(e * B) + _f32(f * D)) + F))


def _matrices(box, turns):
    """``(shown, back)`` for a page with box `box` (``(left, bottom, right, top)``) and `turns`
    quarter turns (see the module docstring)."""
    L, B, Rr, T = (_f32(v) for v in box)
    W, H = _f32(Rr - L), _f32(T - B)
    shown = {0: (1, 0, 0, -1, -L, T), 1: (0, 1, 1, 0, -B, -L), 2: (-1, 0, 0, 1, Rr, -B),
             3: (0, -1, -1, 0, T, Rr)}[turns % 4]
    back = {0: (1, 0, 0, 1, 0, 0), 1: (0, -1, 1, 0, 0, H), 2: (-1, 0, 0, -1, W, H),
            3: (0, 1, -1, 0, W, 0)}[turns % 4]
    return shown, back


def _apply(m, x, y):
    a, b, c, d, e, f = m
    return (_f32(_f32(_f32(x * a) + _f32(y * c)) + e),
            _f32(_f32(_f32(x * b) + _f32(y * d)) + f))


def _box(p, q):
    return min(p[0], q[0]), min(p[1], q[1]), max(p[0], q[0]), max(p[1], q[1])


def read(reader, index, box, turns, kind, states):
    """The annotations of subtype `kind` (``"StrikeOut"``) on page `index` of the document pypdf's
    `reader` reads, as ``(hidden, vertices, rect, info, stroke)`` tuples (see the module
    docstring); `box` the page's ``(left, bottom, right, top)`` and `turns` its quarter turns,
    `states` its optional content (:func:`_optional_content.states`, None without any)."""
    try:
        annots = _resolved(reader.pages[index].get("/Annots"))
    except Exception:       # noqa: BLE001  (a page pypdf cannot read has none to give)
        return []
    if not isinstance(annots, list):
        return []
    shown, back = _matrices(box, turns)
    both = _times(shown, back)

    def point(x, y):
        return _apply(both, _f32(x), _f32(y))

    want = "/" + kind
    out = []
    for entry in annots:
        annot = _resolved(entry)
        if not isinstance(annot, dict) or _resolved(annot.get("/Subtype")) != want:
            continue
        oc = annot.get("/OC")
        if (int(_number(annot.get("/F"))) & _HIDE
                or (states is not None and oc is not None and not states.visible(oc))):
            out.append((True, [], None, {}, None))
            continue
        quads = _resolved(annot.get("/QuadPoints"))
        nums = [_number(v) for v in quads] if isinstance(quads, list) else []
        vertices = [point(nums[i], nums[i + 1]) for i in range(0, len(nums) - 1, 2)]
        r = _resolved(annot.get("/Rect"))
        r = [_number(v) for v in r][:4] if isinstance(r, list) else []
        r += [0.0] * (4 - len(r))
        x0, y0, x1, y1 = _box(_apply(shown, _f32(r[0]), _f32(r[1])),
                              _apply(shown, _f32(r[2]), _f32(r[3])))
        rect = _box(_apply(back, x0, y0), _apply(back, x1, y1))
        info = {"title": _text(annot.get("/T")), "creationDate": _text(annot.get("/CreationDate")),
                "modDate": _text(annot.get("/M")), "id": _text(annot.get("/NM"))}
        c = _resolved(annot.get("/C"))
        stroke = [_f32(_number(v)) for v in c] if isinstance(c, list) else []
        out.append((False, vertices, rect, info, stroke))
    return out
