"""How the package reads a document: with PDFium (pypdfium2) and pypdf, through this module.

The rest of the package reads a page through :class:`Page`, which gives it the data shapes of
PyMuPDF's calls, which the package was built on (``get_text`` words and rawdict,
``get_drawings``, the paint log and the text trace), as plain values: tuples, numbers, strings,
dicts and lists of them, and the :class:`Point`, :class:`Rect` and :class:`Quad` here, never a
library object. ``_textlayer``, ``_graphics``, ``_annots`` and ``_optional_content`` read them, to
rules measured on PyMuPDF's output; ``_document`` opens the file. The public API's own types
(``_pages.Document`` and ``_pages.Page``) wrap :class:`Doc` and :class:`Page`; :func:`public_doc`
and :func:`public_page` unwrap them where a public function takes one, and refuse a library
object.
"""
from __future__ import annotations

import os
from typing import NamedTuple

from . import _pages
from ._document import BrokenTree, NeedsPassword, Unreadable  # noqa: F401  (detect catches them)

_PDFIUM_ATTR = "_pdf_strikethrough_pdfium"      # the PDFium side kept on an opened document
_LAYER_ATTR = "_pdf_strikethrough_text"         # the text layer kept on a page
_GRAPHICS_ATTR = "_pdf_strikethrough_graphics"  # the PDFium graphics kept on a page
_FRAME_ATTR = "_pdf_strikethrough_frame"        # the PDFium page frame kept on a page
_IMAGES_ATTR = "_pdf_strikethrough_images"      # its image boxes, read alone, kept on a page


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
    """A markup annotation: ``hidden`` when it paints no ink (/Hidden or /NoView, or a layer
    hidden when the document opens), ``vertices`` its QuadPoints as ``(x, y)`` pairs (empty when
    it has none), ``rect`` its /Rect, ``info`` its author, dates and id as MuPDF names them
    (``title``, ``creationDate``, ``modDate``, ``id``), ``stroke`` its /C components (``[]``
    without /C; None when hidden)."""
    hidden: bool
    vertices: list
    rect: Rect
    info: dict
    stroke: list | None


class _Pdfium:
    """The PDFium side of one opened document (:class:`_Opened`): its PDFium document (``doc``),
    the pages loaded from it (``pages``) and those as they paint (``painted``: see
    :meth:`Page._painted_page`), all by page number, the document holding the copies of pages
    with annotations flattened in (``copies``, made on first need), whether ``doc`` is a copy
    with hidden optional content marked (``hidden``: :func:`_optional_content.visible_copy`),
    pypdf's reader of the original (``reader``, None when pypdf cannot read it) and its optional
    content's states (``states``, None without any)."""

    __slots__ = ("doc", "pages", "painted", "copies", "hidden", "reader", "states")

    def __init__(self, doc, hidden=False, reader=None, states=None):
        self.doc, self.pages, self.painted, self.copies = doc, {}, {}, None
        self.hidden, self.reader, self.states = hidden, reader, states


class Page:
    """One page of an open document, read in PyMuPDF's shapes with plain values (see the module
    docstring). Holds no state of its own, so wrapping a page again costs nothing but the
    wrapper."""

    __slots__ = ("_p",)

    def __init__(self, ref):
        self._p = ref

    @property
    def number(self):
        return self._p.number

    @property
    def rect(self):
        """The page's box as it displays (its rotation applied)."""
        from . import _graphics
        return Rect(*_graphics.page_rect(self._frame()))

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
        from . import _graphics
        return Rect(*_graphics.to_frame(self._frame(), x0, y0, x1, y1))

    def _pdfium(self):
        """The PDFium side of this page's document (:class:`_Pdfium`)."""
        return getattr(self._p.parent, _PDFIUM_ATTR)

    def _pdfium_page(self):
        """This page in PDFium, loaded once."""
        held, pno = self._pdfium(), self._p.number
        if pno not in held.pages:
            held.pages[pno] = held.doc[pno]
        return held.pages[pno]

    def _painted_page(self):
        """This page in PDFium as it paints, read once: when it paints any of its annotations as
        MuPDF does (:func:`_graphics.paints_annotations`), a copy with their appearances
        flattened into its content (:func:`_graphics.flattened`), else the page itself; without
        the objects in hidden optional content (:func:`_optional_content.drop_hidden`). Text and
        graphics are read from it."""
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

    def reads_held(self):
        """How much this page object keeps of what it read with PDFium (its text layer and its
        graphics), as a count of characters and paint operations: 0 when it keeps nothing. What
        keeping the object costs (about 500 bytes each)."""
        layer = getattr(self._p, _LAYER_ATTR, None)
        graphics = getattr(self._p, _GRAPHICS_ATTR, None)
        return ((0 if layer is None else sum(map(len, layer.lines)))
                + (0 if graphics is None else len(graphics.log)))

    def words(self):
        """PyMuPDF's ``get_text("words")``: ``(x0, y0, x1, y1, text, block, line, word)`` per
        word."""
        return self._layer().words()

    def rawdict(self):
        """PyMuPDF's rawdict (per-character boxes and origins), as it gives it with its quad
        corrections on."""
        return self._layer().rawdict()

    def text_dict(self):
        """PyMuPDF's ``get_text("dict")`` (spans with their text and font)."""
        return self._layer().text_dict()

    def font_names(self):
        """The base font name of each font the page uses."""
        return self._layer().font_names()

    def drawings(self):
        """PyMuPDF's ``get_drawings()``: one dict per path, its ``rect`` a Rect and its ``items``
        tuples of Point, Rect and Quad."""
        return list(self._graphics().drawings)

    def has_drawings(self):
        """Whether the page draws any path."""
        return bool(self._graphics().drawings)

    def image_boxes(self):
        """The box of each image the page draws, in unrotated space. Read alone (and kept) while
        the page's graphics are not read: the same boxes, without the paths."""
        graphics = getattr(self._p, _GRAPHICS_ATTR, None)
        if graphics is not None:
            return list(graphics.images)
        images = getattr(self._p, _IMAGES_ATTR, None)
        if images is None:
            from . import _graphics
            images = _graphics.image_boxes(self._painted_page())
            setattr(self._p, _IMAGES_ATTR, images)
        return list(images)

    def surely_has_word_text(self):
        """True when :meth:`words` surely holds a word with text (not all white space), told from
        a character or two while the text layer is not read (exactly, once it is); None when
        that cannot be told without reading it."""
        layer = getattr(self._p, _LAYER_ATTR, None)
        if layer is not None:
            return any(w[4].strip() for w in layer.words()) or None
        from . import _textlayer
        return _textlayer.surely_has_word_text(self._painted_page())

    def pixmap_size(self, zoom):
        """``(width, height)`` in pixels of the page rendered at `zoom` (pixels per point)."""
        from . import _graphics
        return _graphics.pixmap_size(self._frame(), zoom)

    def render(self, dpi, gray):
        """The page rendered at `dpi` as a uint8 numpy array: (H, W) gray, or (H, W, 3) RGB."""
        from . import _graphics
        return _graphics.render(self._painted_page(), self._frame(), dpi, gray)

    def paint_log(self):
        """PyMuPDF's ``get_bboxlog()``: ``(kind, (x0, y0, x1, y1))`` per paint operation, in
        order."""
        return list(self._graphics().log)

    def text_trace(self):
        """PyMuPDF's ``get_texttrace()``: one dict per text span, numbered (``seqno``) as the
        paint log counts."""
        return self._graphics().text_trace(self._layer())

    def annotations(self, kind):
        """The page's annotations of this subtype (``"StrikeOut"``) as :class:`Annot`; one whose
        subtype cannot be read is left out."""
        from . import _annots, _textlayer
        held = self._pdfium()
        if held.reader is None:
            return []
        page = self._pdfium_page()
        box, turns = _textlayer.page_box(page), self._frame()[2]
        return [Annot(h, v, None if r is None else Rect(*r), i, c) for h, v, r, i, c
                in _annots.read(held.reader, self._p.number, box, turns, kind, held.states)]


def page(obj):
    """`obj` as a :class:`Page`: one already is; the public type's (``_pages.Page``) is unwrapped;
    a page reference (:class:`_PageRef`) is wrapped."""
    if isinstance(obj, Page):
        return obj
    if isinstance(obj, _pages.Page):
        return obj._backend_page()
    return Page(obj)


def _from_pymupdf(obj):
    """Whether `obj` is a PyMuPDF object (judged by its type's module, so PyMuPDF need not be
    installed)."""
    return type(obj).__module__.partition(".")[0] in ("pymupdf", "fitz")


def public_page(obj):
    """For a public function that takes a page: the :class:`Page` behind `obj`, a ``_pages.Page``
    (or one of these, from the package's own calls). TypeError for anything else, with how to
    move on from a PyMuPDF page."""
    if isinstance(obj, Page):
        return obj
    if isinstance(obj, _pages.Page):
        return obj._backend_page()
    if _from_pymupdf(obj):
        raise TypeError("pdf_strikethrough no longer takes a PyMuPDF page (since 0.15.0): open "
                        "the PDF with pdf_strikethrough.open_pdf(doc.tobytes()) and pass its pages")
    raise TypeError(f"expected a page of a document pdf_strikethrough.open_pdf() opened, not "
                    f"{type(obj).__name__}")


def pymupdf_document_error(obj):
    """The TypeError for a PyMuPDF document handed to a public function, or None for anything
    else."""
    if not _from_pymupdf(obj):
        return None
    return TypeError("pdf_strikethrough no longer takes a PyMuPDF document (since 0.15.0): pass "
                     "its bytes, doc.tobytes(), or the file's path")


class Doc:
    """An open document (``lib``: an :class:`_Opened`). Pages come out as :class:`Page`; the
    rest is what the package reads of a document: its page count, whether the file was repaired,
    and the warnings its page tree gives."""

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
        return self.lib.is_closed

    @property
    def name(self):
        return self.lib.name

    @property
    def is_repaired(self):
        """Whether the file was damaged, and is read as PDFium repaired it."""
        return self.lib.is_repaired

    @property
    def tree_notes(self):
        """The warnings the document's page tree gives (``_document.notes``)."""
        return self.lib.tree_notes


def doc(obj):
    """`obj` as a :class:`Doc`: one already is; the public type's (``_pages.Document``) is
    unwrapped; an opened document (:class:`_Opened`) is wrapped."""
    if isinstance(obj, Doc):
        return obj
    if isinstance(obj, _pages.Document):
        return obj._doc
    return Doc(obj)


def public_doc(obj):
    """For a public function that takes an open document: the :class:`Doc` behind `obj`, a
    ``_pages.Document`` (or one of these, from the package's own calls). TypeError for anything
    else."""
    if isinstance(obj, (Doc, _pages.Document)):
        return doc(obj)
    raise pymupdf_document_error(obj) or TypeError(
        f"expected a document pdf_strikethrough.open_pdf() opened, not {type(obj).__name__}")


class _PageRef:
    """A page of an opened document (:class:`_Opened`), as :class:`Page` wraps it: its
    ``parent`` and ``number``; what :class:`Page` reads of it is kept on it."""

    def __init__(self, parent, number):
        self.parent, self.number = parent, number


class _Opened:
    """A document PDFium and pypdf opened (:func:`_document.open_pdf`), with what :class:`Doc`
    reads of it: ``page_count``, pages by number, ``is_repaired`` (the file was damaged),
    ``name`` and ``tree_notes`` (its page tree's warnings). Its PDFium side (:class:`_Pdfium`) is
    kept on it; when some optional content is hidden PDFium reads
    :func:`_optional_content.visible_copy` instead."""

    def __init__(self, opened, name):
        from . import _optional_content
        self._count, self.name, self.is_closed = opened.count, name or "", False
        self.is_repaired, self.tree_notes = opened.repaired, opened.notes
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
    """A PDF from bytes, an open binary file or a path, opened with PDFium and pypdf
    (:func:`_document.open_pdf`), as a :class:`Doc`. Raises ``_document``'s Unreadable,
    NeedsPassword or BrokenTree."""
    from . import _document
    opened = _document.open_pdf(source)
    name = os.fspath(source) if isinstance(source, (str, os.PathLike)) else getattr(
        source, "name", None)
    return Doc(_Opened(opened, name if isinstance(name, str) else None))
