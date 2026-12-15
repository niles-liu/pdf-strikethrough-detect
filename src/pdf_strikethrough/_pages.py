"""The package's own document and page types: what :func:`pdf_strikethrough.open_pdf` returns and
what the page functions take. They wrap the backend's
(``_backend.Doc`` and ``_backend.Page``), so their public surface is only what is documented here.
"""


class Page:
    """One page of a :class:`Document`: ``number`` (0-based) and ``rect``, the page's box in PDF
    points as it displays (rotation applied), with ``x0``, ``y0``, ``x1``, ``y1``, ``width`` and
    ``height`` (also a sequence of the four numbers).

    Pass it to ``classify_page_source``, ``render_page_gray`` and the native page detectors
    (``page_strikes``, ``native_page_strikes``, ``native_annot_strikes``). It keeps what it has read
    of the page, so a second call on the same page does not read it again."""

    __slots__ = ("_page", "_doc")

    def __init__(self, page, doc):
        self._page, self._doc = page, doc

    def _backend_page(self):
        """The backend's page behind this one; ValueError once its document is closed."""
        if self._doc.is_closed:
            raise ValueError("document closed")
        return self._page

    @property
    def number(self):
        return self._page.number

    @property
    def rect(self):
        return self._backend_page().rect

    def __repr__(self):
        return f"<Page {self.number} of {self._doc!r}>"


class Document:
    """A PDF :func:`pdf_strikethrough.open_pdf` opened: ``page_count`` (also ``len(doc)``),
    ``doc[i]`` for page ``i`` as a :class:`Page` (a negative ``i`` counts from the end), its pages
    in order when iterated, and ``close()`` / ``is_closed``. Used in a ``with`` statement it is
    closed at the end.

    ``detect_pdf``, ``strikethroughs_in_pdf``, ``render_overlay``, ``save_overlays`` and
    ``dump_crops`` take it as well as a path or bytes, and leave it open; ``native_doc_strikes``
    takes only a Document."""

    __slots__ = ("_doc",)

    def __init__(self, doc):
        self._doc = doc

    @property
    def page_count(self):
        return self._doc.page_count

    def __len__(self):
        return self.page_count

    def __getitem__(self, i):
        if self.is_closed:
            raise ValueError("document closed")
        if isinstance(i, bool) or not isinstance(i, int):
            raise TypeError(f"page numbers are integers, not {type(i).__name__}")
        n = self.page_count
        if not -n <= i < n:
            raise IndexError(f"page {i} not in a document of {n} page{'s' if n != 1 else ''}")
        return Page(self._doc.load_page(i % n), self)

    def __iter__(self):
        for i in range(self.page_count):
            yield self[i]

    def close(self):
        if not self.is_closed:
            self._doc.close()

    @property
    def is_closed(self):
        return bool(self._doc.is_closed)

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()

    def __repr__(self):
        name = self._doc.name
        shown = f" {name!r}" if name else ""
        if self.is_closed:
            return f"<Document{shown}, closed>"
        n = self.page_count
        return f"<Document{shown}, {n} page{'' if n == 1 else 's'}>"
