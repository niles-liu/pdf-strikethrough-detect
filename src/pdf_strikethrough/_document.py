"""Opening a PDF for PDFium and pypdf to read, damaged files included (:func:`open_pdf`).

PDFium rebuilds a file's cross-reference table by scanning the file when its own check of the
table fails as it opens it, but never later; it gives no warnings, cannot open a file whose
trailer is gone, and finds a page by the page tree's /Count entries. pypdf reads the file's
structure. So a file is opened in steps, each of which can give PDFium a copy to read instead:

1. **Opening.** PDFium opens the file's bytes. A file it cannot open whose catalog is a plain
   object (one cut short has lost its trailer) is opened with a trailer naming that catalog
   appended, so PDFium rebuilds the table from what is left. A file pypdf reads as holding no page
   is a document of no page (PDFium opens no such file).
2. **Repair and encryption.** The file is damaged when PDFium rebuilt its table, a trailer was
   appended, or an entry of the table (as pypdf reads it) does not point at its object. PDFium then
   reads it rebuilt (made to, with a startxref that points nowhere, when only an entry showed it)
   and saves what it read, and both libraries read that copy. A file encrypted with an empty user
   password (one locked by an owner password only) is read the same way, through PDFium's copy
   saved without its encryption: pypdf decrypts AES only with a package the install leaves out, and
   an encrypted file's hidden content cannot be cut from it (:mod:`_optional_content`).
3. **The page tree.** pypdf walks the whole tree (:func:`walk`): a cycle, or a node whose /Kids is
   not an array, makes the file unreadable; the pages it holds are read whatever its /Count entries
   say; a kid that is no dictionary reads as a blank page.
4. **The fix copy.** When PDFium would read other pages than the walk found (a /Count that is not
   the pages under its node, a kid that is no page, a kid PDFium reads another way), an incremental
   update corrects the tree for it (:func:`fixed`), and both libraries read that.
"""
from __future__ import annotations

import io
import logging
import os
import re

import pypdfium2 as pdfium
import pypdfium2.raw as raw
from pypdf import PdfReader
from pypdf.generic import ArrayObject, DictionaryObject, IndirectObject, NameObject, NumberObject

from . import _fonts  # noqa: F401  (PDFium's own fonts for a font a PDF does not embed)

# pypdf logs what it finds wrong in a damaged file; with no handler of the application's, Python
# would print each to stderr. The records still reach handlers the application installs.
logging.getLogger("pypdf").addHandler(logging.NullHandler())

MAX_KIDS = 0xFFFFF        # kids the walk reads before it gives up on a tree (a million pages)
MAX_DEPTH = 512           # levels of nodes the walk descends (real trees have a handful)
_HEAD = re.compile(rb"\s*(\d+)\s+(\d+)\s+obj\b")
_CATALOG = re.compile(rb"/Type\s*/Catalog\b")
_BLANK = (NameObject("/Type"), NameObject("/Page"))
_LETTER = ArrayObject([NumberObject(0), NumberObject(0), NumberObject(612), NumberObject(792)])
_TRAILER_KEYS = ("/Info", "/ID", "/Encrypt")        # kept in an incremental update's trailer


class Unreadable(Exception):
    """Neither the file nor a repair of it opens. ``image`` names the image format Pillow reads
    the bytes as, or is None."""

    def __init__(self, message, image=None):
        super().__init__(message)
        self.image = image


class BrokenTree(Exception):
    """The page tree cannot be walked (the message says where)."""


class NeedsPassword(Exception):
    """The file is encrypted with a password that is not empty."""


class Opened:
    """What :func:`open_pdf` read: ``pdf`` the PDFium document of the pages (None for a document
    of no page), ``reader`` pypdf's reader of the same bytes (None when pypdf cannot read them),
    ``data`` those bytes, ``count`` the pages, ``repaired`` whether the file was damaged, ``notes``
    the warnings its page tree gives, ``version`` the header's PDF version ("1.7")."""

    __slots__ = ("pdf", "reader", "data", "count", "repaired", "notes", "version")

    def __init__(self, pdf, reader, data, count, repaired, notes, version):
        self.pdf, self.reader, self.data, self.count = pdf, reader, data, count
        self.repaired, self.notes, self.version = repaired, notes, version


def read_source(source):
    """The bytes of `source` (a path, bytes, or an open binary file) and its path, or None."""
    if isinstance(source, (bytes, bytearray, memoryview)):
        return bytes(source), None
    if hasattr(source, "read"):
        return source.read(), getattr(source, "name", None)
    with open(source, "rb") as f:
        return f.read(), os.fspath(source)


def _image_format(data):
    """The image format Pillow reads `data` as ("PNG"), or None."""
    try:
        from PIL import Image
        with Image.open(io.BytesIO(data)) as im:
            return im.format
    except Exception:       # noqa: BLE001  (anything Pillow cannot read is not an image)
        return None


def _reader(data):
    """pypdf's reader of `data` (decrypted with the empty password when encrypted), or None."""
    try:
        reader = PdfReader(io.BytesIO(data))
        if reader.is_encrypted and not reader.decrypt(""):
            return None
        return reader
    except Exception:       # noqa: BLE001  (pypdf's errors are many; any means "unreadable")
        return None


def _catalog(data):
    """``(number, generation)`` of the last plain object in `data` typed /Catalog, or None."""
    found = None
    for m in _CATALOG.finditer(data):
        heads = list(_HEAD.finditer(data, max(0, m.start() - 4096), m.start()))
        if heads:
            found = int(heads[-1].group(1)), int(heads[-1].group(2))
    return found


def _with_trailer(data, root):
    """`data` with a trailer naming `root` appended, after closing a stream or object the end of
    the file cut, and a startxref that points nowhere, so PDFium rebuilds the table."""
    return data + (b"\nendstream\nendobj\ntrailer\n<< /Root %d %d R /Size %d >>\nstartxref\n0\n"
                   b"%%%%EOF\n" % (root[0], root[1], MAX_KIDS * 16))


def _forced(data):
    """`data` with a startxref that points nowhere appended, so PDFium rebuilds the table."""
    return data + b"\nstartxref\n0\n%%EOF\n"


def _misplaced(reader, data):
    """Whether an entry of the cross-reference table pypdf read does not point at its object's
    ``n g obj``. Offsets count from the file's first byte or from its %PDF header (a file with
    bytes before the header reads either way)."""
    base = data.find(b"%PDF", 0, 1024)
    shifts = (0,) if base <= 0 else (0, base)
    for gen, entries in reader.xref.items():
        for num, off in entries.items():
            for shift in shifts:
                m = _HEAD.match(data, off + shift)
                if m and int(m.group(1)) == num and int(m.group(2)) == gen:
                    break
            else:
                return True
    return False


def _saved(pdf, decrypted=False):
    """PDFium's copy of `pdf` (a full rewrite of what it read), as bytes; without its encryption
    when `decrypted`."""
    buf = io.BytesIO()
    pdf.save(buf, flags=raw.FPDF_REMOVE_SECURITY if decrypted else 0)
    return buf.getvalue()


def _encrypted(pdf):
    """Whether PDFium opened `pdf` through a security handler: it is encrypted, and opened with
    the empty user password."""
    return raw.FPDF_GetSecurityHandlerRevision(pdf.raw) != -1


def _version(data):
    """The PDF version the header gives ("1.7"), or None."""
    m = re.search(rb"%PDF-(\d\.\d)", data[:1024])
    return m.group(1).decode() if m else None


# ------------------------------------------------------------------------------------- the walk

class _Node:
    """A node of the page tree as the walk found it: ``ref`` its reference (None when it is a
    dictionary inside its parent's /Kids), ``obj`` the dictionary, ``kids`` one entry per kid
    (``("page", raw)``, ``("blank", raw)``, ``("odd", raw)`` or ``("node", _Node)``, `raw` the kid
    as /Kids holds it), ``pages`` the pages under it and ``counted`` whether its /Count says so."""

    __slots__ = ("ref", "obj", "kids", "pages", "counted")

    def __init__(self, ref, obj):
        self.ref, self.obj, self.kids, self.pages, self.counted = ref, obj, [], 0, True


class Walk:
    """The page tree as :func:`walk` read it: ``root`` (a :class:`_Node`, or None for a root that
    is itself a page or a document of no page), ``count`` the pages, ``kinds`` each page's kind
    ("page", "blank" or "odd") in order, ``claimed`` the root's /Count (None when it is not a
    number), and ``fix`` whether PDFium needs the fix copy to read these pages."""

    __slots__ = ("root", "count", "kinds", "claimed", "fix")

    def __init__(self, root, count, kinds, claimed, fix):
        self.root, self.count, self.kinds, self.claimed, self.fix = root, count, kinds, claimed, fix


def _is_dict(obj):
    return isinstance(obj, dict)


def _get(d, key):
    """``d[key]`` resolved, or None (pypdf's ``get`` leaves a reference unresolved)."""
    v = d.get(key)
    try:
        return v.get_object() if isinstance(v, IndirectObject) else v
    except Exception:       # noqa: BLE001  (an object pypdf cannot read)
        return None


def _is_node(d):
    """A dictionary typed /Pages, or one with /Kids that is not typed /Page, is a node."""
    typ = _get(d, "/Type")
    return typ == "/Pages" or ("/Kids" in d and typ != "/Page")


def _number(v):
    """`v` as an int when it is an integer, else None."""
    return int(v) if isinstance(v, int) and not isinstance(v, bool) else None


def _kids(node, where):
    kids = _get(node.obj, "/Kids")
    if not isinstance(kids, list):
        raise BrokenTree(f"the /Kids of {where} is not an array")
    return kids


def _where(ref):
    return "a page tree node" if ref is None else f"object {ref.idnum}"


def walk(reader):
    """Walk the page tree of pypdf's `reader` from the catalog's /Pages along each node's /Kids,
    depth first (:class:`Walk`). A kid is a node (:func:`_is_node`; PDFium descends into any
    dictionary with /Kids, MuPDF only into one not typed /Page); a dictionary typed /Page, or not
    typed, without /Kids, is a page; a dictionary of another /Type, or a /Page with /Kids, is a
    page PDFium does not read as one ("odd": the fix copy hands it a page of its own); anything
    else (an object the file does not hold, null, a number) is a blank page. A node met again
    below itself, a node whose /Kids is not an array, a tree listing more than MAX_KIDS kids and
    one more than MAX_DEPTH nodes deep raise BrokenTree. A node met twice elsewhere lists its pages
    twice, as both libraries read them. No catalog /Pages, or an empty root, is a document of no
    page; a root that is itself a page is a document of that one page."""
    try:
        catalog = reader.trailer["/Root"].get_object()
        ref = catalog.raw_get("/Pages") if "/Pages" in catalog else None
    except Exception as e:      # noqa: BLE001  (a trailer or catalog pypdf cannot read)
        raise BrokenTree(f"its catalog cannot be read ({e})") from e
    obj = ref.get_object() if isinstance(ref, IndirectObject) else ref
    if not _is_dict(obj):
        return Walk(None, 0, [], None, False)
    if not _is_node(obj):
        return Walk(None, 1, ["page"], None, False)
    root = _Node(ref if isinstance(ref, IndirectObject) else None, obj)
    kinds, seen, miscounted = [], 0, False
    stack = [(root, iter(_kids(root, _where(root.ref))))]
    path = {root.ref.idnum} if root.ref is not None else set()
    while stack:
        node, it = stack[-1]
        kid = next(it, _END)
        if kid is _END:
            stack.pop()
            if node.ref is not None:
                path.discard(node.ref.idnum)
            node.counted = _number(_get(node.obj, "/Count")) == node.pages
            miscounted = miscounted or not node.counted
            if stack:
                stack[-1][0].pages += node.pages
            continue
        seen += 1
        if seen > MAX_KIDS:
            raise BrokenTree(f"it lists more than {MAX_KIDS} pages")
        try:
            d = kid.get_object() if isinstance(kid, IndirectObject) else kid
        except Exception:       # noqa: BLE001  (an object pypdf cannot read is not a page)
            d = None
        if not _is_dict(d):
            node.kids.append(("blank", kid))
        elif _is_node(d):
            if isinstance(kid, IndirectObject) and kid.idnum in path:
                raise BrokenTree(f"object {kid.idnum} lies below itself")
            if len(stack) >= MAX_DEPTH:
                raise BrokenTree(f"it is more than {MAX_DEPTH} levels deep")
            sub = _Node(kid if isinstance(kid, IndirectObject) else None, d)
            node.kids.append(("node", sub))
            stack.append((sub, iter(_kids(sub, _where(sub.ref)))))
            if sub.ref is not None:
                path.add(sub.ref.idnum)
            continue
        elif _get(d, "/Type") in (None, "/Page") and "/Kids" not in d:
            node.kids.append(("page", kid))
        else:
            node.kids.append(("odd", kid))
        kinds.append(node.kids[-1][0])
        node.pages += 1
    claimed = _number(_get(root.obj, "/Count"))
    fix = miscounted or any(k != "page" for k in kinds)
    return Walk(root, root.pages, kinds, claimed, fix)


_END = object()


def notes(w):
    """The warnings a :class:`Walk` gives: a root /Count above the pages found, then the pages
    read blank (the first ten named)."""
    out = []
    if w.claimed is not None and w.claimed > w.count:
        read = ("no page was read" if w.count == 0 else
                "only that page was read" if w.count == 1 else "only those pages were read")
        out.append(f"the PDF says it has {w.claimed} pages but its page tree holds {w.count}; "
                   f"{read}, so strikes on the missing pages are not reported")
    blank = [i for i, k in enumerate(w.kinds) if k == "blank"]
    if blank:
        shown = ", ".join(str(p) for p in blank[:10]) + (f" (+{len(blank) - 10} more)"
                                                          if len(blank) > 10 else "")
        out.append(f"page {shown} of the PDF's page tree names no object in the file and is read "
                   f"as a blank page" if len(blank) == 1 else
                   f"pages {shown} of the PDF's page tree name no object in the file and are read "
                   f"as blank pages")
    return tuple(out)


# -------------------------------------------------------------------------------- the fix copy

def _serialized(obj):
    buf = io.BytesIO()
    obj.write_to_stream(buf)
    return buf.getvalue()


def fixed(data, reader, w):
    """`data` with an incremental update appended that makes PDFium read the pages of the
    :class:`Walk` `w`: each node whose /Count is not the pages under it, or which holds a kid that
    is no page or an odd one, again with its count and, in its /Kids, a new blank Letter page
    (612 x 792, as MuPDF reads one) for each kid that is no page and a new page for each odd one
    (a copy typed /Page, without /Kids). A node held inside its parent's /Kids becomes an object
    of its own, and a root held inside the catalog makes a new catalog."""
    size = int(reader.trailer.get("/Size", 0))
    for gen in reader.xref.values():
        size = max(size, max(gen, default=0) + 1)
    new, nxt = {}, [size]

    def alloc(body):
        num = nxt[0]
        nxt[0] += 1
        new[num] = body
        return num

    def ref(num):
        return IndirectObject(num, 0, reader)

    def rewrite(node, num):
        """The node's dictionary with corrected /Count and /Kids, or None when it needs none."""
        changed = not node.counted
        kids = ArrayObject()
        for kind, k in node.kids:
            if kind == "node":
                sub_num = k.ref.idnum if k.ref is not None else nxt[0]
                if k.ref is None:
                    nxt[0] += 1
                sub = rewrite(k, sub_num)
                if k.ref is None:
                    body = sub if sub is not None else k.obj
                    new[sub_num] = _serialized(_with_parent(body, num, reader))
                    kids.append(ref(sub_num))
                    changed = True
                else:
                    if sub is not None:
                        new[sub_num] = _serialized(sub)
                    kids.append(k.ref)
            elif kind == "blank":
                page = DictionaryObject(dict([_BLANK, (NameObject("/MediaBox"), _LETTER)]))
                if num is not None:
                    page[NameObject("/Parent")] = ref(num)
                kids.append(ref(alloc(_serialized(page))))
                changed = True
            elif kind == "odd":
                d = k.get_object() if isinstance(k, IndirectObject) else k
                page = DictionaryObject({key: v for key, v in d.items()
                                         if key not in ("/Kids", "/Count", "/Type")})
                page[_BLANK[0]] = _BLANK[1]
                kids.append(ref(alloc(_serialized(page))))
                changed = True
            else:
                kids.append(k)
        if not changed:
            return None
        d = DictionaryObject(dict(node.obj))
        d[NameObject("/Kids")] = kids
        d[NameObject("/Count")] = NumberObject(node.pages)
        return d

    root = w.root
    root_num = root.ref.idnum if root.ref is not None else nxt[0]
    if root.ref is None:
        nxt[0] += 1
    body = rewrite(root, root_num)
    if root.ref is None:
        new[root_num] = _serialized(body if body is not None else root.obj)
        catalog_ref = reader.trailer.raw_get("/Root")
        catalog = DictionaryObject(dict(catalog_ref.get_object()))
        catalog[NameObject("/Pages")] = ref(root_num)
        new[catalog_ref.idnum] = _serialized(catalog)
    elif body is not None:
        new[root_num] = _serialized(body)
    return _append(data, reader, new, nxt[0])


def _with_parent(d, num, reader):
    d = DictionaryObject(dict(d))
    if num is not None:
        d[NameObject("/Parent")] = IndirectObject(num, 0, reader)
    return d


def _append(data, reader, new, size):
    """`data` with the objects `new` ({number: serialized body}) appended as an incremental
    update: a classic xref section and a trailer pointing back at the file's last one."""
    out = bytearray(data if data.endswith(b"\n") else data + b"\n")
    offsets = {}
    for num in sorted(new):
        offsets[num] = len(out)
        out += b"%d 0 obj\n%s\nendobj\n" % (num, new[num])
    xref = len(out)
    out += b"xref\n"
    for num in sorted(new):
        out += b"%d 1\n%010d 00000 n \n" % (num, offsets[num])
    at = data.rfind(b"startxref")
    prev = int(data[at + 9:].split()[0])
    trailer = DictionaryObject({NameObject("/Size"): NumberObject(size),
                                NameObject("/Root"): reader.trailer.raw_get("/Root"),
                                NameObject("/Prev"): NumberObject(prev)})
    for key in _TRAILER_KEYS:
        if key in reader.trailer:
            trailer[NameObject(key)] = reader.trailer.raw_get(key)
    out += b"trailer\n%s\nstartxref\n%d\n%%%%EOF\n" % (_serialized(trailer), xref)
    return bytes(out)


# -------------------------------------------------------------------------------------- opening

def _open(data):
    """PDFium's document of `data`; PdfiumError when it cannot open it."""
    return pdfium.PdfDocument(data)


def _reason(e):
    """PDFium's reason in a PdfiumError's message ("Data format error"), or the message."""
    m = re.search(r"\(PDFium: ([^)]*)\)", str(e))
    return m.group(1).rstrip(".") if m else str(e)


def _needs_password(e):
    return getattr(e, "err_code", None) == raw.FPDF_ERR_PASSWORD


def _from_what_is_left(data, error):
    """PDFium's document of `data`, which it could not open (`error`), with a trailer naming its
    catalog appended; Unreadable when it has no plain catalog or that does not open either."""
    root = _catalog(data)
    if root is not None:
        try:
            return _open(_with_trailer(data, root))
        except pdfium.PdfiumError:
            pass
    raise Unreadable(f"PDFium: {_reason(error)}", _image_format(data)) from error


def _repaired(pdf, data, repaired):
    """``(pdf, data, reader, repaired)`` after the damage check (module docstring, step 2): for a
    damaged or encrypted file, PDFium's saved copy of it as it read it (rebuilt; decrypted), opened
    again by both libraries. `repaired` says the file is already known to be damaged (a trailer
    was appended)."""
    repaired = repaired or not raw.FPDF_DocumentHasValidCrossReferenceTable(pdf.raw)
    reader = None if repaired else _reader(data)
    if reader is not None and _misplaced(reader, data):
        forced = _open(_forced(data))
        pdf.close()
        pdf, repaired = forced, True
    encrypted = _encrypted(pdf)
    if not repaired and not encrypted:
        return pdf, data, reader, False
    data = _saved(pdf, decrypted=encrypted)
    pdf.close()
    return _open(data), data, _reader(data), repaired


def open_pdf(source):
    """Open `source` (a path, bytes, or an open binary file) as the module docstring says, as an
    :class:`Opened`. Raises Unreadable when neither the file nor a repair of it opens,
    NeedsPassword for a file that needs a password, and BrokenTree for a page tree that cannot be
    walked."""
    data, _ = read_source(source)
    try:
        pdf, repaired = _open(data), False
    except pdfium.PdfiumError as e:
        if _needs_password(e):
            raise NeedsPassword(_reason(e)) from None
        reader = _reader(data)
        w = walk(reader) if reader is not None else None
        if w is not None and w.count == 0:              # PDFium opens no document of no page
            return Opened(None, reader, data, 0, False, notes(w), _version(data))
        pdf, repaired = _from_what_is_left(data, e), True
    try:
        pdf, data, reader, repaired = _repaired(pdf, data, repaired)
        w = walk(reader) if reader is not None else None
        if w is not None and w.count == 0:           # PDFium counts what the tree claims
            pdf.close()
            return Opened(None, reader, data, 0, repaired, notes(w), _version(data))
        if w is not None and w.fix:
            data = fixed(data, reader, w)
            pdf.close()
            pdf, reader = _open(data), _reader(data)
        count = len(pdf) if w is None else w.count
        if count != len(pdf):
            raise BrokenTree(f"PDFium reads {len(pdf)} of its {count} pages")
    except BaseException:
        pdf.close()
        raise
    return Opened(pdf, reader, data, count, repaired, () if w is None else notes(w),
                  _version(data))
