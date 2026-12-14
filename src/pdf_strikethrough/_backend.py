"""The PDF library behind the package, and the only module that imports it (PyMuPDF for now).

The rest of the package reads a page through :class:`Page`, which gives it MuPDF's data shapes
(``get_text`` words and rawdict, ``get_drawings``, the paint log and the text trace) as plain
values: tuples, numbers, strings, dicts and lists of them, and the :class:`Point`, :class:`Rect`
and :class:`Quad` here, never a library object. A function of the public API that is handed a
library page wraps it with :func:`page`.
"""
from __future__ import annotations

import contextlib
import os
import re
import sys
import threading
from typing import NamedTuple

import pymupdf

from ._document import BrokenTree, NeedsPassword, Unreadable  # noqa: F401  (detect catches them)

# Which library reads the text side (words, rawdict, dict, font names): "mupdf", or "pdfium"
# for the pypdfium2 text layer in _textlayer.py while the two are compared.
TEXT_LIBRARY = "mupdf"
# Which library reads what the page paints (drawings, the paint log, the text trace, image
# boxes), renders it, gives its geometry (rect, to_page_frame) and reads its annotations:
# "mupdf", or "pdfium" for _graphics.py and _annots.py (pypdf; the text trace comes from the
# PDFium text layer, whichever library reads the text).
GRAPHICS_LIBRARY = "mupdf"
# Which library opens a document: "mupdf", or "pdfium" for PDFium and pypdf (_document.py, which
# also repairs a damaged file and walks its page tree), with both switches above on "pdfium".
DOCUMENT_LIBRARY = "mupdf"
_PDFIUM_ATTR = "_pdf_strikethrough_pdfium"     # the PDFium document kept on a MuPDF document
_LAYER_ATTR = "_pdf_strikethrough_text"        # the text layer kept on a MuPDF page
_GRAPHICS_ATTR = "_pdf_strikethrough_graphics"  # the PDFium graphics kept on a MuPDF page
_FRAME_ATTR = "_pdf_strikethrough_frame"        # the PDFium page frame kept on a MuPDF page


class Point(NamedTuple):
    """A point ``(x, y)`` in PDF points."""
    x: float
    y: float


class Rect:
    """An axis-aligned box ``(x0, y0, x1, y1)`` in PDF points, also a sequence of those four
    numbers. ``width`` and ``height`` are 0 for an inverted box; a box with no area is empty."""

    __slots__ = ("x0", "y0", "x1", "y1")

    def __init__(self, x0, y0=None, x1=None, y1=None):
        if y0 is None:                         # one argument: a sequence of four numbers
            x0, y0, x1, y1 = x0
        self.x0, self.y0, self.x1, self.y1 = float(x0), float(y0), float(x1), float(y1)

    @property
    def width(self):
        return max(self.x1 - self.x0, 0)

    @property
    def height(self):
        return max(self.y1 - self.y0, 0)

    @property
    def is_empty(self):
        return self.x0 >= self.x1 or self.y0 >= self.y1

    def intersects(self, other):
        """Whether the two boxes share area (touching edges do not count; an empty box shares
        none)."""
        o = other if isinstance(other, Rect) else Rect(other)
        return (not self.is_empty and not o.is_empty and self.x0 < o.x1 and o.x0 < self.x1
                and self.y0 < o.y1 and o.y0 < self.y1)

    def __len__(self):
        return 4

    def __getitem__(self, i):
        return (self.x0, self.y0, self.x1, self.y1)[i]

    def __iter__(self):
        return iter((self.x0, self.y0, self.x1, self.y1))

    def __and__(self, other):
        """The two boxes' intersection (empty when they do not overlap)."""
        o = other if isinstance(other, Rect) else Rect(other)
        return Rect(max(self.x0, o.x0), max(self.y0, o.y0), min(self.x1, o.x1),
                    min(self.y1, o.y1))

    def __eq__(self, other):
        try:
            return len(other) == 4 and tuple(self) == tuple(other)
        except TypeError:
            return NotImplemented

    __hash__ = None

    def __repr__(self):
        return f"Rect({self.x0}, {self.y0}, {self.x1}, {self.y1})"


class Quad(NamedTuple):
    """Four corners (upper left, upper right, lower left, lower right) of a possibly rotated
    box; ``rect`` is the smallest Rect holding them."""
    ul: Point
    ur: Point
    ll: Point
    lr: Point

    @property
    def rect(self):
        xs, ys = [p.x for p in self], [p.y for p in self]
        return Rect(min(xs), min(ys), max(xs), max(ys))


class Annot(NamedTuple):
    """A markup annotation: ``hidden`` when it paints no ink (/Hidden or /NoView), ``vertices``
    its QuadPoints as ``(x, y)`` pairs (empty when it has none), ``rect`` its /Rect, ``info`` its
    author, dates and id as MuPDF names them (``title``, ``creationDate``, ``modDate``, ``id``),
    ``stroke`` its stroke color or None."""
    hidden: bool
    vertices: list
    rect: Rect
    info: dict
    stroke: tuple | None


def _plain(v):
    """A drawing item's library value as Point, Rect or Quad; anything else as it is."""
    if isinstance(v, pymupdf.Point):
        return Point(v.x, v.y)
    if isinstance(v, pymupdf.Quad):
        return Quad(*(Point(p.x, p.y) for p in (v.ul, v.ur, v.ll, v.lr)))
    if isinstance(v, pymupdf.Rect):
        return Rect(v.x0, v.y0, v.x1, v.y1)
    return v


class _Pdfium:
    """The PDFium side of one MuPDF document: its PDFium document (``doc``), the pages loaded
    from it (``pages``) and those as MuPDF paints them (``painted``), all by page number, the
    document holding the copies of pages with annotations flattened in (``copies``, made on
    first need), whether ``doc`` is a copy with hidden optional content marked (``hidden``:
    :func:`_optional_content.visible_copy`), pypdf's reader of the original (``reader``, None
    when pypdf cannot read it) and its optional content's states (``states``, None without
    any)."""

    __slots__ = ("doc", "pages", "painted", "copies", "hidden", "reader", "states")

    def __init__(self, doc, hidden=False, reader=None, states=None):
        self.doc, self.pages, self.painted, self.copies = doc, {}, {}, None
        self.hidden, self.reader, self.states = hidden, reader, states


# One character pass at a time while PyMuPDF's process-wide quad-corrections switch is flipped.
_QUAD_LOCK = threading.Lock()

STRIKEOUT_FLAG = pymupdf.mupdf.FZ_STEXT_STRIKEOUT     # a span's char_flags bit (strikeout_dict)


class Page:
    """One page of an open document, read in MuPDF's shapes with plain values (see the module
    docstring). Holds no state of its own, so wrapping a page again costs nothing but the
    wrapper."""

    __slots__ = ("_p",)

    def __init__(self, lib_page):
        self._p = lib_page

    @property
    def number(self):
        return self._p.number

    @property
    def rect(self):
        """The page's box as it displays (its rotation applied)."""
        if GRAPHICS_LIBRARY == "pdfium":
            from . import _graphics
            return Rect(*_graphics.page_rect(self._frame()))
        r = self._p.rect
        return Rect(r.x0, r.y0, r.x1, r.y1)

    def _frame(self):
        """:func:`_graphics.frame` of this page, read once per page object."""
        fr = getattr(self._p, _FRAME_ATTR, None)
        if fr is None:
            from . import _graphics
            fr = _graphics.frame(self._pdfium_page())
            setattr(self._p, _FRAME_ATTR, fr)
        return fr

    def to_page_frame(self, x0, y0, x1, y1):
        """An unrotated-space box (the frame text and drawings come in) as a Rect in the page's
        displayed (rotated) frame, normalized."""
        if GRAPHICS_LIBRARY == "pdfium":
            from . import _graphics
            return Rect(*_graphics.to_frame(self._frame(), x0, y0, x1, y1))
        r = pymupdf.Rect(x0, y0, x1, y1) * self._p.rotation_matrix
        r.normalize()
        return Rect(r.x0, r.y0, r.x1, r.y1)

    def _pdfium(self):
        """The PDFium side of this page's document (:class:`_Pdfium`), opened once per MuPDF
        document: from its file, or from MuPDF's own copy of it (its bytes, or a PDF made from
        another format) when it has no file, was changed in memory or was repaired on opening,
        so both read the same pages. When some optional content is hidden, the copy
        :func:`_optional_content.visible_copy` writes of it instead."""
        lib = self._p.parent
        held = getattr(lib, _PDFIUM_ATTR, None)
        if held is None:
            from . import _optional_content, _textlayer
            name = getattr(lib, "name", "") or ""
            if not lib.is_pdf:
                source = lib.convert_to_pdf()
            elif name and os.path.isfile(name) and not (lib.is_dirty or lib.is_repaired):
                source = name
            else:
                source = lib.tobytes()
            reader = _optional_content.open_reader(source)
            copy = None if reader is None else _optional_content.visible_copy(reader)
            held = _Pdfium(_textlayer.open_document(source if copy is None else copy),
                           hidden=copy is not None, reader=reader,
                           states=None if reader is None else _optional_content.states(reader))
            setattr(lib, _PDFIUM_ATTR, held)
        return held

    def _pdfium_page(self):
        """This page in PDFium, loaded once."""
        held, pno = self._pdfium(), self._p.number
        if pno not in held.pages:
            held.pages[pno] = held.doc[pno]
        return held.pages[pno]

    def _painted_page(self):
        """This page in PDFium as MuPDF paints it, read once: when MuPDF paints any of its
        annotations, a copy with their appearances flattened into its content
        (:func:`_graphics.flattened`), else the page itself; without the objects in hidden
        optional content (:func:`_optional_content.drop_hidden`). Text and graphics are read
        from it."""
        held, pno = self._pdfium(), self._p.number
        if pno not in held.painted:
            from . import _graphics
            page, copy = self._pdfium_page(), None
            if _graphics.paints_annotations(page):
                if held.copies is None:
                    held.copies = _graphics.new_document()
                copy = _graphics.flattened(page, pno, held.copies)
            painted = page if copy is None else copy
            if held.hidden:
                from . import _optional_content
                _optional_content.drop_hidden(painted.raw)
            held.painted[pno] = painted
        return held.painted[pno]

    def _layer(self):
        """This page's PDFium text layer, read once per page object."""
        layer = getattr(self._p, _LAYER_ATTR, None)
        if layer is None:
            from . import _textlayer
            layer = _textlayer.TextLayer(self._painted_page())
            setattr(self._p, _LAYER_ATTR, layer)
        return layer

    def _graphics(self):
        """What this page paints, read with PDFium once per page object."""
        graphics = getattr(self._p, _GRAPHICS_ATTR, None)
        if graphics is None:
            from . import _graphics
            graphics = _graphics.PageGraphics(self._painted_page())
            setattr(self._p, _GRAPHICS_ATTR, graphics)
        return graphics

    def is_live(self):
        """Whether this page object still belongs to its document: PyMuPDF cuts every page
        object loose when pages are added, deleted or moved."""
        return self._p.parent is not None

    def reads_held(self):
        """How much this page object keeps of what it read with PDFium (its text layer and its
        graphics), as a count of characters and paint operations: 0 when it keeps nothing, as
        with MuPDF reading it. What keeping the object costs (about 500 bytes each)."""
        layer = getattr(self._p, _LAYER_ATTR, None)
        graphics = getattr(self._p, _GRAPHICS_ATTR, None)
        return ((0 if layer is None else sum(map(len, layer.lines)))
                + (0 if graphics is None else len(graphics.log)))

    def words(self):
        """``get_text("words")``: ``(x0, y0, x1, y1, text, block, line, word)`` per word."""
        if TEXT_LIBRARY == "pdfium":
            return self._layer().words()
        return self._p.get_text("words")

    def rawdict(self):
        """The page's rawdict (per-character boxes and origins) with PyMuPDF's quad corrections
        on, whatever the caller's setting: importing pymupdf4llm turns them off for the whole
        process, and every span then reports MuPDF's default ascender and descender whatever its
        font. The caller's setting is restored after; calls here run one at a time, though other
        threads' PyMuPDF calls still see the switch while it is flipped (PyMuPDF is not
        thread-safe anyway)."""
        if TEXT_LIBRARY == "pdfium":
            return self._layer().rawdict()
        with _QUAD_LOCK:
            off = pymupdf.TOOLS.unset_quad_corrections()
            if not off:
                return self._p.get_text("rawdict", flags=pymupdf.TEXTFLAGS_WORDS)
            pymupdf.TOOLS.unset_quad_corrections(False)
            try:
                return self._p.get_text("rawdict", flags=pymupdf.TEXTFLAGS_WORDS)
            finally:
                pymupdf.TOOLS.unset_quad_corrections(off)

    def text_dict(self):
        """``get_text("dict")`` (spans with their text and font), with the words pass's flags."""
        if TEXT_LIBRARY == "pdfium":
            return self._layer().text_dict()
        return self._p.get_text("dict", flags=pymupdf.TEXTFLAGS_WORDS)

    def strikeout_dict(self):
        """``get_text("dict")`` with styles and vectors collected, so a span MuPDF judges struck
        has STRIKEOUT_FLAG in its ``char_flags``."""
        if isinstance(self._p, _PageRef):
            raise NotImplementedError("MuPDF's strikeout flag needs a document MuPDF opened")
        flags = pymupdf.TEXTFLAGS_DICT | pymupdf.TEXT_COLLECT_STYLES | pymupdf.TEXT_COLLECT_VECTORS
        return self._p.get_text("dict", flags=flags)

    def font_names(self):
        """The base font name of each font the page uses."""
        if TEXT_LIBRARY == "pdfium":
            return self._layer().font_names()
        return [f[3] for f in self._p.get_fonts()]

    def drawings(self):
        """``get_drawings()``: one dict per path, its ``rect`` a Rect and its ``items`` tuples of
        Point, Rect and Quad."""
        if GRAPHICS_LIBRARY == "pdfium":
            return list(self._graphics().drawings)
        out = []
        for d in self._p.get_drawings():
            d = dict(d)
            if "rect" in d:
                d["rect"] = _plain(d["rect"])
            if "items" in d:
                d["items"] = [tuple(_plain(v) for v in it) for it in d["items"]]
            out.append(d)
        return out

    def has_drawings(self):
        """Whether the page draws any path."""
        if GRAPHICS_LIBRARY == "pdfium":
            return bool(self._graphics().drawings)
        return bool(self._p.get_drawings())

    def image_boxes(self):
        """The box of each image the page draws, in unrotated space."""
        if GRAPHICS_LIBRARY == "pdfium":
            return list(self._graphics().images)
        return [info["bbox"] for info in self._p.get_image_info()]

    def pixmap_size(self, zoom):
        """``(width, height)`` in pixels of the page rendered at `zoom` (pixels per point)."""
        if GRAPHICS_LIBRARY == "pdfium":
            from . import _graphics
            return _graphics.pixmap_size(self._frame(), zoom)
        box = (self._p.rect * pymupdf.Matrix(zoom, zoom)).irect
        return box.width, box.height

    def render(self, dpi, gray):
        """The page rendered at `dpi` as a uint8 numpy array: (H, W) gray, or (H, W, 3) RGB."""
        if GRAPHICS_LIBRARY == "pdfium":
            from . import _graphics
            return _graphics.render(self._painted_page(), self._frame(), dpi, gray)
        import numpy as np
        pix = self._p.get_pixmap(dpi=dpi, colorspace=pymupdf.csGRAY if gray else pymupdf.csRGB)
        a = np.frombuffer(pix.samples, dtype=np.uint8)
        return a.reshape(pix.height, pix.width) if gray else a.reshape(pix.height, pix.width, 3)

    def paint_log(self):
        """``get_bboxlog()``: ``(kind, (x0, y0, x1, y1))`` per paint operation, in order."""
        if GRAPHICS_LIBRARY == "pdfium":
            return list(self._graphics().log)
        return self._p.get_bboxlog()

    def text_trace(self):
        """``get_texttrace()``: one dict per text span, numbered (``seqno``) as the paint log
        counts."""
        if GRAPHICS_LIBRARY == "pdfium":
            return self._graphics().text_trace(self._layer())
        return self._p.get_texttrace()

    def annotations(self, kind):
        """The page's annotations of this subtype (``"StrikeOut"``) as :class:`Annot`; one whose
        subtype cannot be read is left out."""
        if GRAPHICS_LIBRARY == "pdfium":
            from . import _annots, _textlayer
            held = self._pdfium()
            if held.reader is None:
                return []
            page = self._pdfium_page()
            box, turns = _textlayer.page_box(page), self._frame()[2]
            return [Annot(h, v, None if r is None else Rect(*r), i, c) for h, v, r, i, c
                    in _annots.read(held.reader, self._p.number, box, turns, kind, held.states)]
        hide = pymupdf.PDF_ANNOT_IS_HIDDEN | pymupdf.PDF_ANNOT_IS_NO_VIEW
        out = []
        for a in self._p.annots():
            try:
                if a.type[1] != kind:
                    continue
            except (AttributeError, IndexError, TypeError):
                continue
            if a.flags & hide:
                out.append(Annot(True, [], None, {}, None))
                continue
            r = a.rect
            out.append(Annot(False, a.vertices or [], Rect(r.x0, r.y0, r.x1, r.y1),
                             a.info or {}, (a.colors or {}).get("stroke")))
        return out


def page(obj):
    """`obj` as a :class:`Page`: one already is; a library page (one a caller of the public API
    passes) is wrapped."""
    return obj if isinstance(obj, Page) else Page(obj)


FileDataError = pymupdf.FileDataError     # the library's error for a file it cannot read
# what reading a broken page tree raises (MuPDF's own errors, and PyMuPDF's for a bad index)
TREE_ERRORS = (RuntimeError, ValueError, IndexError, pymupdf.mupdf.FzErrorBase)
NOTE_ATTR = "_pdf_strikethrough_page_tree_note"   # set on a document by its first walk
_WALK_PAST, _WALK_MOST = 1000, 10_000     # kids tree_pages reads past MuPDF's count, and in all


def _ref(text):
    """The object number an indirect reference's text (``"12 0 R"``) names, or None."""
    m = re.fullmatch(r"\s*(\d+)\s+\d+\s+R\s*", text)
    return int(m.group(1)) if m else None


class Doc:
    """An open document (``lib`` is the library's own). Pages come out as :class:`Page`; the
    rest is what the package reads of a document: its page count, kind, encryption, whether the
    library repaired it, and its page tree's claims."""

    __slots__ = ("lib",)

    def __init__(self, lib_doc):
        self.lib = lib_doc

    @property
    def page_count(self):
        return self.lib.page_count

    def __getitem__(self, pno):
        return Page(self.lib[pno])

    def load_page(self, pno):
        return Page(self.lib.load_page(pno))

    def close(self):
        self.lib.close()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()

    @property
    def is_closed(self):
        return getattr(self.lib, "is_closed", False)

    @property
    def name(self):
        return getattr(self.lib, "name", None)

    @property
    def is_pdf(self):
        return self.lib.is_pdf

    @property
    def format(self):
        """The format the library read the file as ("PDF 1.7", "PNG", ...), or None."""
        return (self.lib.metadata or {}).get("format")

    @property
    def is_encrypted(self):
        """Whether the document still needs a password (False once authenticated)."""
        return getattr(self.lib, "is_encrypted", False)

    @property
    def is_repaired(self):
        """Whether MuPDF rebuilt the file's cross-reference table to read it."""
        return getattr(self.lib, "is_repaired", False)

    @property
    def opened_by_pdfium(self):
        """Whether PDFium and pypdf opened the document (DOCUMENT_LIBRARY "pdfium")."""
        return isinstance(self.lib, _Opened)

    @property
    def tree_notes(self):
        """The warnings the page tree of a document PDFium opened gives (``_document.notes``),
        or None for a document MuPDF opened."""
        return self.lib.tree_notes if isinstance(self.lib, _Opened) else None

    @property
    def note(self):
        """What the package's first page-tree walk kept on the document, or None."""
        return getattr(self.lib, NOTE_ATTR, None)

    @note.setter
    def note(self, value):
        setattr(self.lib, NOTE_ATTR, value)

    def claimed_pages(self):
        """The page count a PDF's page tree claims (the root /Count, read through a reference to
        an object holding it), or None."""
        doc = self.lib
        if not doc.is_pdf:
            return None
        try:
            kind, value = doc.xref_get_key(-1, "Root/Pages/Count")
            if kind == "xref" and _ref(value) is not None:
                value = doc.xref_object(_ref(value)).strip()
                kind = "int" if re.fullmatch(r"-?\d+", value) else kind
        except pymupdf.mupdf.FzErrorSystem:     # MuPDF ran out of memory: not the file's fault
            raise
        except TREE_ERRORS:
            return None
        return int(value) if kind == "int" else None

    def page_map_loaded(self):
        """Whether MuPDF built its page map when it loaded the first page. It builds it by reading
        the whole page tree, every node a /Pages and every page a /Page, and counts the pages it
        found, so the tree then holds no page MuPDF does not read. Anything else (a node or page of
        another /Type, a kid that names no object, more pages than the root's /Count) makes it
        look each page up along the tree's /Count entries instead. Read from MuPDF's document
        struct: False when this PyMuPDF does not show it."""
        try:
            return pymupdf._as_pdf_document(self.lib).m_internal.fwd_page_map is not None
        except Exception:            # noqa: BLE001  a PyMuPDF without the field: walk
            return False

    def tree_pages(self, found):
        """Walk a page tree MuPDF did not map (:meth:`page_map_loaded`), from the root /Pages
        along each node's /Kids, for what MuPDF, reading `found` pages, misses. A kid whose /Type
        is /Pages, or that has /Kids and is not a /Page, is a node; any other kid is a page, one
        that names no object too (MuPDF reads it as a blank page). MuPDF reads a node of another
        /Type, or an untyped one with a /MediaBox, as one blank page instead, so the walk counts
        its pages as a lower bound.

        Returns ``(lost, exact, blank, named)``: the pages the walk reaches at index `found` or
        past, which MuPDF does not read, and whether that count is exact (not when the walk
        stopped early or met such a node); the indices below `found` of kids that name no object,
        and whether MuPDF reads the first ten of them at those indices. None for a tree MuPDF
        mapped, or one the walk does not compare: an object reached twice (MuPDF reads a page
        listed twice twice), a /Kids that is not a list of references, a root that is not a node,
        or an entry it cannot read.

        It reads the kids one at a time through MuPDF's array calls and stops after _WALK_PAST
        kids past `found`, or _WALK_MOST in all, so a long /Kids or a deep tree costs no more.
        MuPDF stops reading a tree it cannot map at the first entry it cannot take, then reads
        only the path to each page it looks up, so the walk reads objects MuPDF has not and can
        set off a repair: the package's ``_settle_page_count`` checks the page count after it."""
        if not self.lib.is_pdf or self.page_map_loaded():
            return None
        mu = pymupdf.mupdf
        errors = (AttributeError, TypeError, *TREE_ERRORS)     # also a PyMuPDF whose calls differ
        try:
            TYPE, KIDS, PAGE, PAGES, BOX = (mu.PdfObj(getattr(mu, f"PDF_ENUM_NAME_{n}"))
                                            for n in ("Type", "Kids", "Page", "Pages", "MediaBox"))
            pdf = pymupdf._as_pdf_document(self.lib)
            root = mu.pdf_dict_getp(mu.pdf_trailer(pdf), "Root/Pages")
            if not mu.pdf_is_indirect(root) or mu.pdf_name_eq(mu.pdf_dict_get(root, TYPE), PAGE):
                return None
            kids = mu.pdf_dict_get(root, KIDS)
            if not mu.pdf_is_array(kids):
                return None
            size, seen = mu.pdf_xref_len(pdf), {mu.pdf_to_num(root)}
            budget = min(found + _WALK_PAST, _WALK_MOST)
            stack, pages, lost, exact, blank = [[kids, 0, mu.pdf_array_len(kids)]], 0, 0, True, []
            while stack:
                frame = stack[-1]
                if frame[1] == frame[2]:
                    stack.pop()
                    continue
                kid = mu.pdf_array_get(frame[0], frame[1])
                frame[1] += 1
                x = mu.pdf_to_num(kid)
                if not mu.pdf_is_indirect(kid) or x in seen:
                    return None
                if len(seen) > budget:
                    exact = False
                    break
                seen.add(x)
                typ = mu.pdf_dict_get(kid, TYPE) if 0 < x < size else None
                if typ is None or (not mu.pdf_name_eq(typ, PAGE)
                                   and mu.pdf_is_null(mu.pdf_resolve_indirect(kid))):
                    if pages < found:               # no such object: read as a blank page
                        blank.append((pages, x))
                    pages += 1
                    continue
                node = not mu.pdf_name_eq(typ, PAGE)
                sub = mu.pdf_dict_get(kid, KIDS) if node else None
                if not node or (not mu.pdf_name_eq(typ, PAGES) and mu.pdf_is_null(sub)):
                    lost += pages >= found
                    pages += 1
                    continue
                if not mu.pdf_is_array(sub):
                    return None
                if not mu.pdf_name_eq(typ, PAGES) and not (
                        mu.pdf_is_null(typ) and mu.pdf_is_null(mu.pdf_dict_get(kid, BOX))):
                    exact = False                   # MuPDF reads this node as one blank page
                stack.append([sub, 0, mu.pdf_array_len(sub)])
        except errors:
            return None
        try:
            named = bool(blank) and all(mu.pdf_to_num(mu.pdf_lookup_page_obj(pdf, i)) == x
                                        for i, x in blank[:10])
        except errors:
            named = False
        return lost, exact, [i for i, _ in blank], named


def doc(obj):
    """`obj` as a :class:`Doc`: one already is; a library document (one a caller of the public
    API passes) is wrapped."""
    return obj if isinstance(obj, Doc) else Doc(obj)


class _PageRef:
    """A page of a document PDFium opened (:class:`_Opened`), as :class:`Page` wraps it: its
    ``parent`` and ``number``; what :class:`Page` reads of it is kept on it, as on a MuPDF page."""

    def __init__(self, parent, number):
        self.parent, self.number = parent, number


class _Opened:
    """A document PDFium and pypdf opened (:func:`_document.open_pdf`), with what :class:`Doc`
    reads of a library document: ``page_count``, pages by number, ``is_pdf``, ``metadata``
    (its format), ``is_encrypted`` (False: one that needs a password does not open),
    ``is_repaired`` (the file was damaged), ``name`` and ``tree_notes`` (its page tree's
    warnings). The PDFium side (:class:`_Pdfium`) is kept on it as on a MuPDF document; when some
    optional content is hidden PDFium reads :func:`_optional_content.visible_copy` instead."""

    is_pdf = True
    is_encrypted = False

    def __init__(self, opened, name):
        from . import _optional_content
        self._count, self.name, self.is_closed = opened.count, name or "", False
        self.is_repaired, self.tree_notes = opened.repaired, opened.notes
        self.metadata = {"format": f"PDF {opened.version}" if opened.version else "PDF"}
        held, reader = None, opened.reader
        if opened.pdf is not None:
            copy = None if reader is None else _optional_content.visible_copy(reader)
            pdf = opened.pdf
            if copy is not None:
                import pypdfium2
                pdf = pypdfium2.PdfDocument(copy)
                opened.pdf.close()
            held = _Pdfium(pdf, hidden=copy is not None, reader=reader,
                           states=None if reader is None else _optional_content.states(reader))
        setattr(self, _PDFIUM_ATTR, held)

    @property
    def page_count(self):
        return self._count

    def load_page(self, pno):
        if self.is_closed:
            raise ValueError("document closed")
        n = self._count
        if not -n <= pno < n:
            raise IndexError("page not in document")
        return _PageRef(self, pno % n)

    __getitem__ = load_page

    def close(self):
        held = getattr(self, _PDFIUM_ATTR, None)
        setattr(self, _PDFIUM_ATTR, None)
        self.is_closed = True
        if held is not None:
            for page in (*held.painted.values(), *held.pages.values()):
                page.close()
            if held.copies is not None:
                held.copies.close()
            held.doc.close()


def open_source(source):
    """A PDF from bytes, an open binary file or a path, as a :class:`Doc`. With MuPDF, the
    library's FileDataError when it cannot open it, and it can also read a non-PDF (see
    ``Doc.is_pdf``); with PDFium (DOCUMENT_LIBRARY), ``_document``'s Unreadable, NeedsPassword or
    BrokenTree."""
    if DOCUMENT_LIBRARY == "pdfium":
        return _open_with_pdfium(source)
    if isinstance(source, (bytes, bytearray)):
        return Doc(pymupdf.open(stream=bytes(source), filetype="pdf"))
    if hasattr(source, "read"):                 # io.BytesIO, open(path, "rb")
        return Doc(pymupdf.open(stream=source.read(), filetype="pdf"))
    return Doc(pymupdf.open(source))


def _open_with_pdfium(source):
    if TEXT_LIBRARY != "pdfium" or GRAPHICS_LIBRARY != "pdfium":
        raise RuntimeError('DOCUMENT_LIBRARY "pdfium" needs TEXT_LIBRARY and GRAPHICS_LIBRARY '
                           '"pdfium"')
    from . import _document
    opened = _document.open_pdf(source)
    name = os.fspath(source) if isinstance(source, (str, os.PathLike)) else getattr(
        source, "name", None)
    return Doc(_Opened(opened, name if isinstance(name, str) else None))


def open_any(source):
    """A path, or bytes read as a PDF, opened as any format MuPDF reads (the CLI's way), as a
    :class:`Doc`; with PDFium (DOCUMENT_LIBRARY), a PDF only, as :func:`open_source` opens it.
    The caller closes it."""
    if DOCUMENT_LIBRARY == "pdfium":
        return _open_with_pdfium(source)
    if isinstance(source, (bytes, bytearray)):
        return Doc(pymupdf.open(stream=bytes(source), filetype="pdf"))
    return Doc(pymupdf.open(source))


def small_glyph_heights():
    """Whether PyMuPDF makes each glyph box exactly 1 em tall (its process-wide setting); the
    PDFium text layer ignores this setting."""
    if TEXT_LIBRARY == "pdfium":
        return False
    return pymupdf.TOOLS.set_small_glyph_heights()


def library_version():
    """(major, minor, patch) of the installed PyMuPDF binding, or None if it cannot be parsed. A
    missing patch reads as 0 (PyMuPDF 2.0 reports "2.0"); anything after the third number is
    ignored."""
    raw = getattr(pymupdf, "VersionBind", None) or getattr(pymupdf, "__version__", "")
    m = re.match(r"(\d+)\.(\d+)(?:\.(\d+))?", str(raw))
    return tuple(int(g or 0) for g in m.groups()) if m else None


# One pymupdf4llm call at a time: _stdout_to_stderr() switches process-wide streams, and two calls
# that overlapped would each restore what the other switched in, leaving stdout on stderr for good.
# PyMuPDF is not thread-safe either, so this costs no real parallelism.
_MARKDOWN_LOCK = threading.Lock()


@contextlib.contextmanager
def _stdout_to_stderr():
    """Send what pymupdf4llm prints to stderr instead of stdout while it runs. On PyMuPDF 2.0 its
    layout parser ends every call with a "=== Document parser messages ===" banner ("RapidOCR is
    missing" without RapidOCR, "Using RapidOCR" with it), written with print() and
    pymupdf.message(), and older releases print a hint on their first call; a library call must not
    write to its caller's stdout. pymupdf.message() writes to the stream PyMuPDF captured at import,
    so redirecting sys.stdout alone misses it; that stream is switched only while it is still the
    default, so a caller who routed PyMuPDF's messages elsewhere keeps that, and only to a stderr
    with the flush() set_messages() asserts on. Both switches are process-wide while they last:
    callers hold _MARKDOWN_LOCK."""
    prev = getattr(pymupdf, "_g_out_message", None)     # PyMuPDF has no public getter
    swap = (prev is not None and hasattr(sys.stderr, "flush")
            and (prev is sys.stdout or prev is sys.__stdout__))
    if swap:
        pymupdf.set_messages(stream=sys.stderr)
    try:
        with contextlib.redirect_stdout(sys.stderr):
            yield
    finally:
        if swap:
            pymupdf.set_messages(stream=prev)


def markdown(doc):
    """pymupdf4llm's markdown for the whole document (struck spans as ~~text~~). Requires the
    ``[markdown]`` extra; anything pymupdf4llm prints goes to stderr, and calls from several
    threads run one at a time."""
    if isinstance(doc, _Opened):
        raise NotImplementedError("pymupdf4llm's markdown needs a document MuPDF opened")
    with _MARKDOWN_LOCK, _stdout_to_stderr():
        try:
            import pymupdf4llm
        except ImportError as e:
            raise ImportError(
                "native_markdown/clean_markdown require the [markdown] extra: "
                'pip install "pdf-strikethrough-detect[markdown]"') from e
        return pymupdf4llm.to_markdown(doc, show_progress=False)
