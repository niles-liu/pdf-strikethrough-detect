"""Optional content (layers) hidden when a document opens, left out of what PDFium reads.

MuPDF leaves hidden content out of its drawings, paint log and text; PDFium's text page and page
objects keep it, and PDFium's marks name a marked-content section's property list by its entries,
not by which group it is. So pypdf reads the document's structure and :func:`visible_copy`
writes a copy for PDFium to read, and :func:`drop_hidden` takes the hidden objects out of a page
read from that copy.

**What is hidden** follows the PDF specification (ISO 32000-2, 8.11) for the document's default
configuration (``/OCProperties /D``):

- A group (OCG) is OFF when the configuration's /OFF lists it, or its /BaseState is /OFF and its
  /ON does not list it (any other /BaseState is ON). Its /AS entries for the /View event that name
  the /View category then apply each listed group's ``/Usage /View /ViewState``. A group whose
  /Intent (default /View) shares no name with the configuration's /Intent (default /View; /All
  takes every group) is not considered and counts as ON, as does a group the document does not
  list in /OCProperties.
- A membership dictionary (OCMD) is visible by its /VE expression when it has a valid one
  (/And, /Or, /Not over groups and nested expressions), else by /P over its /OCGs: /AnyOn (the
  default) when any is ON, /AllOn when all are, /AnyOff when any is OFF, /AllOff when all are; an
  OCMD naming no group is visible.
- Hidden: content in a ``/OC /name BDC`` section whose property list is a hidden group or OCMD
  (any enclosing such section hides what it holds), an XObject (form or image) whose /OC is
  hidden, and an annotation whose /OC is hidden.

**The copy** is an incremental update of the original (its bytes are kept as they are): each
hidden group and each hidden OCMD that a page's (or a form's, pattern's, Type 3 font's or
appearance's) /Properties names gets the key ``/PdfStrikethroughHidden``; a hidden XObject is
taken out of every /XObject resource that names it (a ``Do`` of a missing XObject draws
nothing); a hidden annotation is taken out of its page's /Annots. PDFium's marks carry the key,
so :func:`drop_hidden` removes each object inside such a section, and a form object inside one
with everything it holds. The state set inside hidden content (color, matrix, font, the text
position after hidden text) still applies after it, as in MuPDF: each PDFium object carries its
own.

Known differences with MuPDF, which does not follow the specification here: it always shows
content under an OCMD with /P /AllOn or with a /VE array (whatever the expression says), always
hides it under /AnyOff, and ignores /Intent (a group listed OFF is hidden whatever its intent).
A /VE that is not a valid expression falls back to /OCGs and /P here (the specification does
not say).
"""
from __future__ import annotations

import ctypes
import io

import pypdfium2.raw as R
from pypdf import PdfReader, PdfWriter
from pypdf.generic import NameObject, NumberObject

MARK = "/PdfStrikethroughHidden"      # the key a hidden group or OCMD gets in the copy
_MARK_KEY = MARK[1:].encode()
_DEPTH = 32                            # deepest /VE expression or resource nesting followed


def _get(d, key, default=None):
    """`d[key]` resolved, or `default`."""
    try:
        v = d.get(key, default)
    except AttributeError:
        return default
    return v.get_object() if hasattr(v, "get_object") else v


def _names(v, default):
    if v is None:
        return {default}
    if isinstance(v, list):
        return {str(x) for x in v}
    return {str(v)}


def _ids(array):
    """The object numbers of an array's references."""
    if not isinstance(array, list):
        return set()
    return {x.idnum for x in array if hasattr(x, "idnum")}


def _id(obj):
    ref = getattr(obj, "indirect_reference", None)
    return None if ref is None else ref.idnum


class _States:
    """The ON/OFF state of each group in the default configuration of `ocp` (/OCProperties)."""

    def __init__(self, ocp):
        d = _get(ocp, "/D") or {}
        groups = _get(ocp, "/OCGs")
        groups = groups if isinstance(groups, list) else []
        on, off = _ids(_get(d, "/ON")), _ids(_get(d, "/OFF"))
        base_off = _get(d, "/BaseState") == "/OFF"
        intents = _names(_get(d, "/Intent"), "/View")
        self.on = {}
        for ref in groups:
            if not hasattr(ref, "idnum"):
                continue
            i = ref.idnum
            self.on[i] = (i in on) if base_off else (i not in off)
        for usage in _get(d, "/AS") or []:
            usage = usage.get_object() if hasattr(usage, "get_object") else usage
            if (_get(usage, "/Event") != "/View"
                    or "/View" not in _names(_get(usage, "/Category"), None)):
                continue
            for ref in _get(usage, "/OCGs") or []:
                i = getattr(ref, "idnum", None)
                if i not in self.on:
                    continue
                view = _get(_get(_get(ref.get_object(), "/Usage"), "/View"), "/ViewState")
                if view in ("/ON", "/OFF"):
                    self.on[i] = view == "/ON"
        if "/All" not in intents:
            for ref in groups:
                i = getattr(ref, "idnum", None)
                if i in self.on and not intents & _names(_get(ref.get_object(), "/Intent"),
                                                         "/View"):
                    self.on[i] = True

    def group(self, ref):
        """Whether the group `ref` (a reference or the group itself) is ON."""
        i = getattr(ref, "idnum", None)
        if i is None:
            i = _id(ref)
        return self.on.get(i, True)

    def visible(self, oc):
        """Whether content whose /OC (or BDC property list) is `oc` is visible."""
        obj = oc.get_object() if hasattr(oc, "get_object") else oc
        if _get(obj, "/Type") != "/OCMD":
            return self.group(oc)
        ve = _get(obj, "/VE")
        if isinstance(ve, list):
            seen = self._expression(ve, 0)
            if seen is not None:
                return seen
        members = _get(obj, "/OCGs")
        if members is None:
            return True
        members = members if isinstance(members, list) else [obj.get("/OCGs")]
        states = [self.group(m) for m in members
                  if m is not None and hasattr(m, "get_object")
                  and isinstance(m.get_object(), dict)]
        if not states:
            return True
        policy = _get(obj, "/P")
        if policy == "/AllOn":
            return all(states)
        if policy == "/AnyOff":
            return not all(states)
        if policy == "/AllOff":
            return not any(states)
        return any(states)

    def _expression(self, ve, depth):
        """A /VE expression's value, or None when it is not a valid one."""
        if depth > _DEPTH or not ve:
            return None
        op = str(ve[0])
        args = []
        for a in ve[1:]:
            item = a.get_object() if hasattr(a, "get_object") else a
            if isinstance(item, list):
                v = self._expression(item, depth + 1)
            elif isinstance(item, dict):
                v = self.group(a)
            else:
                v = None
            if v is None:
                return None
            args.append(v)
        if op == "/Not":
            return not args[0] if len(args) == 1 else None
        if op == "/And" and args:
            return all(args)
        if op == "/Or" and args:
            return any(args)
        return None


class _Marker:
    """Marks the hidden content of one document open in a pypdf writer (see the module
    docstring); ``changed`` says whether it marked anything."""

    def __init__(self, writer, states):
        self.states, self.changed = states, False
        self._seen = set()
        for i, on in states.on.items():
            if not on:
                group = writer.get_object(i)
                if isinstance(group, dict):
                    self._mark(group)
        for page in writer.pages:
            self._resources(_inherited(page, "/Resources"), 0)
            self._annotations(page)

    def _mark(self, d):
        d[NameObject(MARK)] = NumberObject(1)
        self.changed = True

    def _resources(self, res, depth):
        if not isinstance(res, dict) or depth > _DEPTH:
            return
        key = id(res) if _id(res) is None else ("ref", _id(res))
        if key in self._seen:
            return
        self._seen.add(key)
        for prop in (_get(res, "/Properties") or {}).values():
            obj = prop.get_object() if hasattr(prop, "get_object") else prop
            if (isinstance(obj, dict) and _get(obj, "/Type") == "/OCMD" and MARK not in obj
                    and not self.states.visible(prop)):
                self._mark(obj)
        xobjects = _get(res, "/XObject")
        if isinstance(xobjects, dict):
            for name in list(xobjects):
                x = _get(xobjects, name)
                if not isinstance(x, dict):
                    continue
                oc = x.get("/OC")
                if oc is not None and not self.states.visible(oc):
                    del xobjects[name]
                    self.changed = True
                elif _get(x, "/Subtype") == "/Form":
                    self._resources(_get(x, "/Resources"), depth + 1)
        for kind in ("/Pattern", "/Font"):
            for item in (_get(res, kind) or {}).values():
                item = item.get_object() if hasattr(item, "get_object") else item
                self._resources(_get(item, "/Resources"), depth + 1)

    def _annotations(self, page):
        annots = _get(page, "/Annots")
        if not isinstance(annots, list):
            return
        for k in reversed(range(len(annots))):
            annot = annots[k]
            annot = annot.get_object() if hasattr(annot, "get_object") else annot
            if not isinstance(annot, dict):
                continue
            oc = annot.get("/OC")
            if oc is not None and not self.states.visible(oc):
                del annots[k]
                self.changed = True
                continue
            for appearance in (_get(annot, "/AP") or {}).values():
                appearance = (appearance.get_object() if hasattr(appearance, "get_object")
                              else appearance)
                if not isinstance(appearance, dict):
                    continue
                if "/Resources" in appearance or "/BBox" in appearance:     # one stream
                    self._resources(_get(appearance, "/Resources"), 1)
                else:                                                       # by state
                    for state in appearance.values():
                        state = state.get_object() if hasattr(state, "get_object") else state
                        self._resources(_get(state, "/Resources"), 1)


def _inherited(page, key):
    """A page's `key`, from the page tree when the page has none."""
    node, depth = page, 0
    while isinstance(node, dict) and depth <= _DEPTH:
        if key in node:
            return _get(node, key)
        node, depth = _get(node, "/Parent"), depth + 1
    return None


def open_reader(source):
    """A pypdf reader of the PDF `source` (a path or bytes), or None when pypdf cannot read it."""
    try:
        return PdfReader(source if isinstance(source, str) else io.BytesIO(source))
    except Exception:       # noqa: BLE001  (pypdf's errors are many; any means "unreadable")
        return None


def states(reader):
    """The default configuration's group states (with :meth:`_States.visible`) of the document
    pypdf's `reader` reads, or None when it has no optional content (or cannot be read)."""
    try:
        ocp = _get(reader.root_object, "/OCProperties")
        return _States(ocp) if isinstance(ocp, dict) else None
    except Exception:       # noqa: BLE001
        return None


def visible_copy(source):
    """A copy of the PDF `source` (a path, bytes, or a pypdf reader of it) for PDFium to read
    with its hidden optional content marked or taken out (see the module docstring), as bytes;
    None when nothing in it is hidden or pypdf cannot read it."""
    reader = source if isinstance(source, PdfReader) else open_reader(source)
    if reader is None or states(reader) is None:
        return None
    try:
        writer = PdfWriter(reader, incremental=True)
        marker = _Marker(writer, _States(_get(writer.root_object, "/OCProperties")))
        if not marker.changed:
            return None
        out = io.BytesIO()
        writer.write(out)
        return out.getvalue()
    except Exception:       # noqa: BLE001  (an unreadable structure hides nothing)
        return None


def _mark_name(mark):
    size = ctypes.c_ulong()
    if not R.FPDFPageObjMark_GetName(mark, None, 0, size) or size.value < 2:
        return ""
    buf = ctypes.create_string_buffer(size.value)
    R.FPDFPageObjMark_GetName(mark, ctypes.cast(buf, ctypes.POINTER(ctypes.c_ushort)),
                              size.value, size)
    return buf.raw[:size.value].decode("utf-16-le", "replace").rstrip("\0")


def _in_hidden(obj):
    for k in range(R.FPDFPageObj_CountMarks(obj)):
        mark = R.FPDFPageObj_GetMark(obj, k)
        if (R.FPDFPageObjMark_GetParamValueType(mark, _MARK_KEY) != R.FPDF_OBJECT_UNKNOWN
                and _mark_name(mark) == "OC"):
            return True
    return False


def drop_hidden(raw_page):
    """Remove from the PDFium page `raw_page` (read from a :func:`visible_copy`), in memory only,
    every object inside hidden marked content, form objects with all they hold; return how many
    were removed."""
    removed = 0

    def walk(count, get, remove):
        nonlocal removed
        for i in reversed(range(count)):
            obj = get(i)
            if _in_hidden(obj):
                if remove(obj):
                    R.FPDFPageObj_Destroy(obj)
                    removed += 1
            elif R.FPDFPageObj_GetType(obj) == R.FPDF_PAGEOBJ_FORM:
                walk(R.FPDFFormObj_CountObjects(obj),
                     lambda j, form=obj: R.FPDFFormObj_GetObject(form, j),
                     lambda o, form=obj: R.FPDFFormObj_RemoveObject(form, o))

    walk(R.FPDFPage_CountObjects(raw_page), lambda i: R.FPDFPage_GetObject(raw_page, i),
         lambda o: R.FPDFPage_RemoveObject(raw_page, o))
    return removed
