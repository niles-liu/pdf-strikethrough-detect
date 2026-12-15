"""Damaged and malformed PDFs, opened by PDFium and pypdf (``_document.py``): what opens, what is
repaired and how, which pages are read, and the errors and warnings."""
import io
import re

import pytest
from PIL import Image

import pdf_strikethrough as st
from pdf_strikethrough import __main__ as cli
from pdf_strikethrough import _backend, _document


# --------------------------------------------------------------------------------------- builders

CATALOG = "<< /Type /Catalog /Pages 2 0 R >>"


def _pdf(objects, tail=b"", broken=None, xref_stream=False):
    """A PDF of `objects` ({number: body}, 1 the catalog), `tail` written after them with no xref
    entry, and object `broken`'s header misspelt (the xref still points at it). With
    `xref_stream`, the table is a cross-reference stream (PDF 1.5) instead of a classic one."""
    out, offsets = b"%PDF-1.5\n", {}
    for number in sorted(objects):
        offsets[number] = len(out)
        word = "ojb" if number == broken else "obj"
        out += f"{number} 0 {word}\n{objects[number]}\nendobj\n".encode()
    out += tail
    size = max(objects) + 1
    if xref_stream:
        offsets[size] = len(out)
        rows = b"".join(b"\x01" + offsets[n].to_bytes(4, "big") + b"\x00\x00" if n in offsets
                        else b"\x00\x00\x00\x00\x00\xff\xff" for n in range(size + 1))
        out += (f"{size} 0 obj\n<< /Type /XRef /Size {size + 1} /W [1 4 2] /Root 1 0 R "
                f"/Length {len(rows)} >>\nstream\n").encode() + rows + b"\nendstream\nendobj\n"
        return out + f"startxref\n{offsets[size]}\n%%EOF\n".encode()
    xref = len(out)
    out += f"xref\n0 {size}\n0000000000 65535 f \n".encode()
    out += b"".join((f"{offsets[n]:010d} 00000 n \n" if n in offsets else
                     "0000000000 00000 f \n").encode() for n in range(1, size))
    out += f"trailer\n<< /Size {size} /Root 1 0 R >>\n".encode()
    return out + f"startxref\n{xref}\n%%EOF\n".encode()


def _leaf(parent, n=None, extra=""):
    """A page under `parent`; with `n`, it shows "page<n>" from content object 20 + n."""
    shows = f" /Contents {20 + n} 0 R /Resources << /Font << /F1 9 0 R >> >>" if n is not None else ""
    return f"<< /Type /Page /Parent {parent} 0 R /MediaBox [0 0 300 100]{shows}{extra} >>"


def _text_pages(n):
    """The font and the content objects of pages showing "page0" .. "page<n-1>"."""
    objects = {9: "<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>"}
    for i in range(n):
        s = f"BT /F1 12 Tf 20 50 Td (page{i}) Tj ET"
        objects[20 + i] = f"<< /Length {len(s)} >>\nstream\n{s}\nendstream"
    return objects


def _tree(root, **objects):
    """Three text pages under the root /Pages `root` (object 2), plus `objects` ({"n": body})."""
    return _pdf({1: CATALOG, 2: root, 3: _leaf(2, 0), 4: _leaf(2, 1), 5: _leaf(2, 2),
                 **_text_pages(3), **{int(k[1:]): v for k, v in objects.items()}})


def _packed(objects):
    """A PDF of `objects` ({number: body}, 1 the catalog) with every one that is not a stream
    packed in one object stream (PDF 1.5), found through a cross-reference stream."""
    packed = sorted(n for n, body in objects.items() if "stream" not in body)
    head = " ".join(f"{n} {o}" for n, o in zip(packed, _starts(objects[n] for n in packed)))
    data = (head + "\n" + "".join(objects[n] + "\n" for n in packed)).encode()
    stm, xref = max(objects) + 1, max(objects) + 2
    out, offsets = b"%PDF-1.5\n", {}
    for n in sorted(set(objects) - set(packed)):
        offsets[n] = len(out)
        out += f"{n} 0 obj\n{objects[n]}\nendobj\n".encode()
    offsets[stm] = len(out)
    out += (f"{stm} 0 obj\n<< /Type /ObjStm /N {len(packed)} /First {len(head) + 1} "
            f"/Length {len(data)} >>\nstream\n").encode() + data + b"\nendstream\nendobj\n"
    offsets[xref] = len(out)
    rows = b"".join(b"\x01" + offsets[n].to_bytes(4, "big") + b"\x00\x00" if n in offsets
                    else b"\x02" + stm.to_bytes(4, "big") + packed.index(n).to_bytes(2, "big")
                    if n in packed else b"\x00\x00\x00\x00\x00\xff\xff" for n in range(xref + 1))
    out += (f"{xref} 0 obj\n<< /Type /XRef /Size {xref + 1} /W [1 4 2] /Root 1 0 R "
            f"/Length {len(rows)} >>\nstream\n").encode() + rows + b"\nendstream\nendobj\n"
    return out + f"startxref\n{offsets[xref]}\n%%EOF\n".encode()


def _starts(bodies):
    """Where each of `bodies` starts in an object stream that holds them one per line."""
    at = 0
    for body in bodies:
        yield at
        at += len(body) + 1


VALID = _tree("<< /Type /Pages /Kids [3 0 R 4 0 R 5 0 R] /Count 3 >>")
STALE = b"2 0 obj\n<< /Type /Pages /Kids [3 0 R] /Count 1 >>\nendobj\n"
CYCLE = _pdf({1: CATALOG, 2: "<< /Type /Pages /Kids [3 0 R] /Count 1 >>",
              3: "<< /Type /Pages /Kids [2 0 R] /Count 1 /Parent 2 0 R >>"})
NO_KIDS = _pdf({1: CATALOG, 2: "<< /Type /Pages /Count 1 >>"})
# page 0 reads; page 1's branch loops back to the root (and the other way round)
BROKEN_AFTER_FIRST_PAGE = _pdf({1: CATALOG, 2: "<< /Type /Pages /Kids [3 0 R 4 0 R] /Count 2 >>",
                                3: _leaf(2), 4: "<< /Type /Pages /Kids [2 0 R] /Count 1 /Parent 2 0 R >>"})
BROKEN_AT_FIRST_PAGE = _pdf({1: CATALOG, 2: "<< /Type /Pages /Kids [4 0 R 3 0 R] /Count 2 >>",
                             3: _leaf(2), 4: "<< /Type /Pages /Kids [2 0 R] /Count 1 /Parent 2 0 R >>"})
UNWALKABLE = {
    "cycle": CYCLE,
    "no kids": NO_KIDS,
    "broken after the first page": BROKEN_AFTER_FIRST_PAGE,
    "broken at the first page": BROKEN_AT_FIRST_PAGE,
    "/Kids not an array": _pdf({1: CATALOG, 2: "<< /Type /Pages /Kids 3 0 R /Count 1 >>",
                                3: _leaf(2)}),
}


def _png():
    buf = io.BytesIO()
    Image.new("RGB", (40, 20), "white").save(buf, "PNG")
    return buf.getvalue()


def _texts(data):
    """Each page's words, joined, as the package reads them."""
    doc = _backend.open_source(data)
    try:
        return [" ".join(w[4] for w in doc[i].words()) for i in range(doc.page_count)]
    finally:
        doc.close()


def _sizes(data):
    doc = _backend.open_source(data)
    try:
        return [(doc[i].rect.width, doc[i].rect.height) for i in range(doc.page_count)]
    finally:
        doc.close()


REPAIRED = ("the PDF is damaged and was repaired to open it; text or drawings may be missing, so "
            "a page with no strikes found is not proof that it has none")


def test_a_valid_pdf_reads_every_page_with_no_warning(recwarn):
    res = st.detect_pdf(VALID)
    assert res["page_count"] == 3 and res["warnings"] == [] and len(recwarn) == 0
    assert _texts(VALID) == ["page0", "page1", "page2"]


# ----------------------------------------------------------------------------------- R1: opening

@pytest.mark.parametrize("data", [b"", b"not a pdf", b"%PDF-1.7\n", VALID[:5]],
                         ids=["empty", "not a pdf", "a header only", "cut before the catalog"])
def test_a_file_pdfium_cannot_open_is_an_invalid_pdf(data):
    for call in (st.open_pdf, st.detect_pdf, st.strikethroughs_in_pdf):
        with pytest.raises(st.InvalidPdfError, match=r"not a readable PDF: it cannot be opened "
                                                     r"\(PDFium: Data format error\)"):
            call(data)


def test_invalid_pdf_error_is_a_value_error():
    with pytest.raises(st.InvalidPdfError) as raised:
        st.detect_pdf(b"not a pdf")
    assert isinstance(raised.value, ValueError)
    assert not isinstance(raised.value, RuntimeError)
    assert isinstance(raised.value.__cause__, _document.Unreadable)


def test_a_closed_document_is_refused():
    doc = st.open_pdf(VALID)
    doc.close()
    for call in (st.detect_pdf, st.open_pdf, st.strikethroughs_in_pdf):
        with pytest.raises(ValueError, match="document closed"):
            call(doc)


def test_image_bytes_and_paths_point_to_detect_image_file(tmp_path):
    with pytest.raises(st.InvalidPdfError, match=r"not a PDF: it reads as an image \(PNG\); for "
                                                 r"an image use detect_image_file"):
        st.detect_pdf(_png(), on_missing_ocr="skip")
    path = tmp_path / "scan.png"
    path.write_bytes(_png())
    with pytest.raises(st.InvalidPdfError, match="detect_image_file"):
        st.open_pdf(path)
    html = tmp_path / "page.html"
    html.write_bytes(b"<p>hello</p>")
    with pytest.raises(st.InvalidPdfError, match="cannot be opened") as raised:
        st.detect_pdf(html)
    assert "detect_image_file" not in str(raised.value)


def _cut(data, at):
    return data[:data.rindex(b"\nxref\n") + 1 + at]


@pytest.mark.parametrize("data, texts", [
    (_cut(VALID, 0), ["page0", "page1", "page2"]),               # no xref or trailer left
    (_cut(VALID, 40), ["page0", "page1", "page2"]),              # cut inside the xref
    (VALID[:VALID.index(b"21 0 obj")], ["page0", "", ""]),       # page 1's content cut
], ids=["no xref or trailer", "cut inside the xref", "cut inside the content"])
def test_a_file_cut_short_is_read_from_what_is_left(data, texts):
    with pytest.warns(UserWarning, match="damaged and was repaired"):
        res = st.detect_pdf(data)
    assert res["page_count"] == 3 and res["warnings"] == [REPAIRED]
    assert _texts(data) == texts


def test_a_file_cut_short_whose_catalog_is_not_a_plain_object_is_an_invalid_pdf():
    data = VALID.replace(b"/Type /Catalog", b"/Type /Catalogue")
    with pytest.raises(st.InvalidPdfError, match="cannot be opened"):
        st.detect_pdf(_cut(data, 0))


def _encrypted(user):
    pypdf = pytest.importorskip("pypdf")
    w = pypdf.PdfWriter()
    w.add_blank_page(200, 100)
    w.encrypt(user_password=user, owner_password="owner", algorithm="RC4-128")
    buf = io.BytesIO()
    w.write(buf)
    return buf.getvalue()


def test_a_file_that_needs_a_password_is_an_encrypted_pdf_error():
    for call in (st.open_pdf, st.detect_pdf):
        with pytest.raises(st.EncryptedPdfError, match="password-protected"):
            call(_encrypted("user"))
    res = st.detect_pdf(_encrypted(""))                 # an owner password only: it opens
    assert res["page_count"] == 1 and res["warnings"] == []


@pytest.mark.parametrize("data", [*UNWALKABLE.values(), b"not a pdf", _png()],
                         ids=[*UNWALKABLE.keys(), "unopenable", "an image"])
def test_the_file_is_released_while_the_error_is_kept(data, tmp_path):
    path = tmp_path / "bad.pdf"
    path.write_bytes(data)
    with pytest.raises(st.InvalidPdfError) as raised:
        st.detect_pdf(path, on_missing_ocr="skip")
    path.unlink()
    assert raised.value is not None


@pytest.mark.parametrize("data", UNWALKABLE.values(), ids=UNWALKABLE.keys())
def test_the_documents_opened_for_the_call_are_closed_on_the_error(data, monkeypatch):
    opened = []
    real = _document._open
    monkeypatch.setattr(_document, "_open", lambda d: opened.append(real(d)) or opened[-1])
    with pytest.raises(st.InvalidPdfError):
        st.detect_pdf(data)
    assert opened and all(doc.raw is None for doc in opened)


def _callers_own_step():
    order_id = 4711                       # noqa: F841  (what the caller's error report shows)
    raise KeyError("the caller's own error")


@pytest.mark.parametrize("data", [CYCLE, b"not a pdf"], ids=["broken tree", "unopenable"])
def test_an_error_the_caller_is_handling_keeps_its_frames(data):
    try:
        _callers_own_step()
    except KeyError as own:
        with pytest.raises(st.InvalidPdfError):
            st.detect_pdf(data)
        assert own.__traceback__.tb_next.tb_frame.f_locals == {"order_id": 4711}


def test_the_cli_refuses_what_is_not_a_pdf_without_a_traceback(tmp_path, capsys):
    gif = tmp_path / "scan.gif"
    buf = io.BytesIO()
    Image.open(io.BytesIO(_png())).save(buf, "GIF")
    gif.write_bytes(buf.getvalue())
    html = tmp_path / "page.html"
    html.write_bytes(b"<p>keep <s>this</s> text</p>")
    assert cli.main(["detect", str(gif)]) == 1
    err = capsys.readouterr().err
    assert "it reads as an image (GIF); for an image use detect_image_file" in err
    assert cli.main(["detect", str(html)]) == 1
    err = capsys.readouterr().err
    assert "cannot be opened" in err and "Traceback" not in err


# ------------------------------------------------------------------------------------ R2: repair

XREF_GARBAGE = _cut(VALID, 0) + b"xref\n0 26\n" + b"".join(
    b"%010d 00000 n \n" % (7 + 13 * i) for i in range(26)) + VALID[VALID.rindex(b"trailer"):]
STARTXREF_WRONG = re.sub(rb"startxref\n(\d+)", lambda m: b"startxref\n%d" % (int(m[1]) - 25),
                         VALID)


@pytest.mark.parametrize("data", [XREF_GARBAGE, STARTXREF_WRONG],
                         ids=["xref offsets garbage", "startxref wrong"])
def test_a_table_pdfium_rebuilds_is_a_repair(data):
    with pytest.warns(UserWarning) as rec:
        res = st.detect_pdf(data)
    assert res["page_count"] == 3 and res["warnings"] == [REPAIRED] and len(rec) == 1
    assert _texts(data) == ["page0", "page1", "page2"]


@pytest.mark.parametrize("data", [b"HTTP/1.1 200 OK\r\n\r\n" + VALID,
                                  VALID + b"\n<html>trailing</html>\n" * 3],
                         ids=["bytes before the header", "bytes after the end"])
def test_bytes_around_a_valid_file_are_not_damage(data, recwarn):
    res = st.detect_pdf(data)
    assert res["page_count"] == 3 and res["warnings"] == [] and len(recwarn) == 0


# An object whose header is not where the xref says: MuPDF repairs such a file when it reads the
# object, which can change the pages; here it is found on opening, and the file read as PDFium
# reads it rebuilt (the copy of the root after the objects wins, as when MuPDF repairs it)
LATE = {
    "an annotation": (_tree("<< /Type /Pages /Kids [3 0 R 4 0 R 5 0 R] /Count 3 >>",
                            o4=_leaf(2, 1, " /Annots [12 0 R]"),
                            o12="<< /Type /Annot /Subtype /Square /Rect [10 10 50 50] >>")
                      .replace(b"12 0 obj", b"12 0 ojb") + b"", 3),
    "a page's content": (_pdf({1: CATALOG, 2: "<< /Type /Pages /Kids [3 0 R 4 0 R 5 0 R] /Count 3 >>",
                               3: _leaf(2, 0), 4: _leaf(2, 1), 5: _leaf(2, 2), **_text_pages(3)},
                              STALE, broken=21), 1),
    "a page": (_pdf({1: CATALOG, 2: "<< /Kids [3 0 R 4 0 R 5 0 R] /Count 3 >>", 3: _leaf(2, 0),
                     4: _leaf(2, 1), 5: _leaf(2, 2), **_text_pages(3)}, STALE, broken=5), 1),
    "a page, a later root of more pages": (
        _pdf({1: CATALOG, 2: "<< /Type /Pages /Kids [3 0 R 4 0 R 5 0 R] /Count 1 >>",
              3: _leaf(2, 0), 4: _leaf(2, 1), 5: _leaf(2, 2), 6: _leaf(2, 2), **_text_pages(3)},
             b"2 0 obj\n<< /Type /Pages /Kids [3 0 R 4 0 R 6 0 R] /Count 3 >>\nendobj\n",
             broken=5), 3),
    "a page's content, a later root counting past the file": (
        _pdf({1: CATALOG, 2: "<< /Type /Pages /Kids [3 0 R 4 0 R 5 0 R] /Count 3 >>",
              3: _leaf(2, 0), 4: _leaf(2, 1), 5: _leaf(2, 2), **_text_pages(3)},
             b"2 0 obj\n<< /Type /Pages /Kids [3 0 R] /Count 99999999 >>\nendobj\n", broken=20), 1),
}


@pytest.mark.parametrize("data, pages", LATE.values(), ids=LATE.keys())
def test_an_object_not_where_the_xref_says_is_repaired_on_opening(data, pages, tmp_path, capsys):
    done = []
    with pytest.warns(UserWarning, match="damaged and was repaired"):
        res = st.detect_pdf(data, progress=lambda d, t, p: done.append(p))
    assert res["page_count"] == pages and done == list(range(pages))
    assert REPAIRED in res["warnings"]
    st.strikethroughs_in_pdf(data)
    shown = st.render_overlay(data, {"words": []}, pages=list(range(pages)))
    assert [o["page"] for o in shown] == list(range(pages))
    path = tmp_path / "late.pdf"
    path.write_bytes(data)
    assert cli.main(["detect", str(path)]) == 0
    assert "Traceback" not in capsys.readouterr().err


def test_a_misplaced_object_pdfium_does_not_notice_is_still_found():
    data = LATE["a page's content"][0]
    pdfium = pytest.importorskip("pypdfium2")
    raw = pdfium.raw
    doc = pdfium.PdfDocument(data)
    assert raw.FPDF_DocumentHasValidCrossReferenceTable(doc.raw)      # PDFium trusts the table
    doc.close()
    assert _document.open_pdf(data).repaired


def _struck_page0():
    s = "0 0 1 RG 0 7 m 42 7 l S"
    return _pdf({1: CATALOG, 2: "<< /Type /Pages /Kids [3 0 R 4 0 R] /Count 2 >>",
                 3: _leaf(2, 0, " /Annots [12 0 R]"), 4: _leaf(2, 1),
                 12: "<< /Type /Annot /Subtype /StrikeOut /Rect [18 45 60 60] /QuadPoints "
                     "[18 60 60 60 18 45 60 45] /C [1 0 0] /AP << /N 13 0 R >> >>",
                 13: f"<< /Type /XObject /Subtype /Form /BBox [0 0 42 15] /Length {len(s)} >>\n"
                     f"stream\n{s}\nendstream", **_text_pages(2)})


def test_both_libraries_read_the_repaired_copy():
    # the annotation comes from pypdf, the words under it from PDFium: both read the same copy
    good = _struck_page0()
    damaged = re.sub(rb"startxref\n(\d+)", lambda m: b"startxref\n%d" % (int(m[1]) - 25), good)
    assert _document.open_pdf(damaged).repaired
    with pytest.warns(UserWarning, match="damaged"):
        res = st.detect_pdf(damaged, method="annot")
    assert [w["text"] for w in res["words"]] == ["page0"]
    assert ([r["text"] for r in st.strikethroughs_in_pdf(damaged, method="annot")]
            == [r["text"] for r in st.strikethroughs_in_pdf(good, method="annot")] == ["page0"])


# ------------------------------------------------------------------------------ R4: the page tree

@pytest.mark.parametrize("data", UNWALKABLE.values(), ids=UNWALKABLE.keys())
def test_a_page_tree_that_cannot_be_walked_is_an_invalid_pdf(data, tmp_path):
    done = []
    for pages in (None, [0]):                          # the whole tree, whatever is asked for
        with pytest.raises(st.InvalidPdfError, match="its page tree is broken"):
            st.detect_pdf(data, pages=pages, progress=lambda *a: done.append(a))
    assert done == []
    for call in (st.open_pdf, st.strikethroughs_in_pdf, lambda d: st.save_overlays(d, tmp_path),
                 lambda d: st.render_overlay(d, {"words": []}, pages=[0])):
        with pytest.raises(st.InvalidPdfError, match="page tree"):
            call(data)


def test_the_error_says_where_the_tree_breaks():
    with pytest.raises(st.InvalidPdfError, match=r"broken \(object 2 lies below itself\)"):
        st.detect_pdf(CYCLE)
    with pytest.raises(st.InvalidPdfError, match=r"broken \(the /Kids of object 2 is not an "
                                                 r"array\)"):
        st.detect_pdf(NO_KIDS)


def test_cli_reports_a_broken_page_tree_without_a_traceback(tmp_path, capsys):
    path = tmp_path / "cycle.pdf"
    path.write_bytes(CYCLE)
    assert cli.main(["detect", str(path)]) == 1
    assert cli.main(["detect", str(path), "--pages", "0"]) == 1
    err = capsys.readouterr().err
    assert "page tree is broken" in err and "Traceback" not in err


def test_a_tree_listing_more_kids_than_the_walk_reads_is_broken(monkeypatch):
    monkeypatch.setattr(_document, "MAX_KIDS", 2)
    with pytest.raises(st.InvalidPdfError, match="lists more than 2 pages"):
        st.detect_pdf(VALID)


def test_a_tree_deeper_than_the_walk_descends_is_broken():
    # a chain of 600 nodes over one page (the fix copy rewrites a tree level by level; real trees
    # have a handful of levels)
    chain = {2 + i: f"<< /Type /Pages /Kids [{3 + i} 0 R] /Count 2 >>" for i in range(600)}
    data = _pdf({1: CATALOG, **chain, 602: _leaf(601)})
    with pytest.raises(st.InvalidPdfError, match="more than 512 levels deep"):
        st.detect_pdf(data)


def test_a_long_tree_in_an_object_stream_reads_whole(recwarn):
    # 300 pages under three nodes, every dictionary packed in one object stream; the first page
    # shows "page0" and the last "page1"
    leaves = {100 + i: _leaf(10 + i // 100, 0 if i == 0 else 1 if i == 299 else None)
              for i in range(300)}
    nodes = {10 + k: f"<< /Type /Pages /Parent 2 0 R /Count 100 /Kids ["
                     f"{' '.join(f'{100 + 100 * k + i} 0 R' for i in range(100))}] >>"
             for k in range(3)}
    data = _packed({1: CATALOG, 2: "<< /Type /Pages /Kids [10 0 R 11 0 R 12 0 R] /Count 300 >>",
                    **nodes, **leaves, **_text_pages(2)})
    res = st.detect_pdf(data, pages=[0, 299])
    assert res["page_count"] == 300 and res["warnings"] == [] and len(recwarn) == 0
    texts = _texts(data)
    assert texts[0] == "page0" and texts[299] == "page1" and set(texts[1:299]) == {""}


def _claims(count, padding=0):
    """One page under a Pages node claiming `count`, the file padded with null objects."""
    return _pdf({1: CATALOG, 2: f"<< /Type /Pages /Kids [3 0 R] /Count {count} >>", 3: _leaf(2),
                 **{10 + i: "null" for i in range(padding)}})


NESTED = _pdf({1: CATALOG, 2: "<< /Type /Pages /Kids [3 0 R 4 0 R] /Count 4 >>",
               3: "<< /Type /Pages /Kids [5 0 R] /Count 3 /Parent 2 0 R >>", 4: _leaf(2),
               5: _leaf(3)})
INDIRECT_COUNT = _pdf({1: CATALOG, 2: "<< /Type /Pages /Kids [3 0 R 4 0 R] /Count 8 0 R >>",
                       3: _leaf(2), 4: _leaf(2), 8: "5"})


@pytest.mark.parametrize("data, claimed, found", [
    (_claims(3), 3, 1),
    (_claims(9), 9, 1),                   # a /Count past the file's objects: MuPDF refused it
    (_claims(9, padding=9), 9, 1),
    (NESTED, 4, 2),                       # an inner /Count lies too
    (INDIRECT_COUNT, 5, 2),
], ids=["/Count 3", "/Count past the file's objects", "/Count 9 in a larger file", "nested",
        "indirect /Count"])
def test_a_page_tree_holding_fewer_pages_than_it_claims_is_read_with_a_warning(data, claimed,
                                                                                found):
    note = f"the PDF says it has {claimed} pages but its page tree holds {found}"
    with pytest.warns(UserWarning, match=note):
        res = st.detect_pdf(data)
    assert res["page_count"] == found and len(res["page_sources"]) == found
    assert len(res["warnings"]) == 1 and res["warnings"][0].startswith(note)
    with pytest.warns(UserWarning, match=note):
        assert st.strikethroughs_in_pdf(data) == []


def test_the_warning_names_the_pages_read():
    with pytest.warns(UserWarning) as one:
        st.detect_pdf(_claims(3))
    with pytest.warns(UserWarning) as two:
        st.detect_pdf(NESTED)
    assert str(one[0].message) == (
        "the PDF says it has 3 pages but its page tree holds 1; only that page was read, so "
        "strikes on the missing pages are not reported")
    assert str(two[0].message) == (
        "the PDF says it has 4 pages but its page tree holds 2; only those pages were read, so "
        "strikes on the missing pages are not reported")


def test_the_warning_survives_open_pdf_then_detect_pdf(recwarn):
    doc = st.open_pdf(_claims(3))
    assert len(recwarn) == 0
    res = st.detect_pdf(doc)
    assert res["page_count"] == 1 and "holds 1" in res["warnings"][0]
    assert st.detect_pdf(doc, pages=[0])["pages"] == [0]
    with pytest.raises(IndexError):
        st.detect_pdf(doc, pages=[1])


def test_the_cli_reads_the_pages_a_short_page_tree_holds(tmp_path, capsys):
    path = tmp_path / "short.pdf"
    path.write_bytes(_claims(3))
    assert cli.main(["detect", str(path)]) == 0
    assert capsys.readouterr().err.count("holds 1") == 1     # once, as the result's warning line


@pytest.mark.parametrize("root", [
    "<< /Type /Pages /Kids [3 0 R 4 0 R 5 0 R] /Count 2 >>",
    "<< /Type /Pages /Kids [3 0 R 4 0 R 5 0 R] /Count 0 >>",
    "<< /Type /Pages /Kids [3 0 R 4 0 R 5 0 R] >>",
    "<< /Type /Pages /Kids [6 0 R 5 0 R] /Count 2 >>",
], ids=["root /Count 2", "root /Count 0", "no /Count", "inner /Count 1 of 2"])
def test_every_page_the_tree_holds_is_read_whatever_its_counts_say(root, recwarn):
    data = _tree(root, o6="<< /Type /Pages /Parent 2 0 R /Kids [3 0 R 4 0 R] /Count 1 >>")
    res = st.detect_pdf(data)
    assert res["page_count"] == 3 and res["warnings"] == [] and len(recwarn) == 0
    assert _texts(data) == ["page0", "page1", "page2"]


MISSING_KID = {
    "a free object": _pdf({1: CATALOG, 2: "<< /Type /Pages /Kids [3 0 R 7 0 R 4 0 R] /Count 3 >>",
                           3: _leaf(2, 0), 4: _leaf(2, 1), 8: "null", **_text_pages(2)}),
    "past the xref": _pdf({1: CATALOG, 2: "<< /Type /Pages /Kids [3 0 R 40 0 R 4 0 R] /Count 3 >>",
                           3: _leaf(2, 0), 4: _leaf(2, 1), **_text_pages(2)}),
    "null": _pdf({1: CATALOG, 2: "<< /Type /Pages /Kids [3 0 R 7 0 R 4 0 R] /Count 3 >>",
                  3: _leaf(2, 0), 4: _leaf(2, 1), 7: "null", **_text_pages(2)}),
    "a number": _pdf({1: CATALOG, 2: "<< /Type /Pages /Kids [3 0 R 7 0 R 4 0 R] /Count 3 >>",
                      3: _leaf(2, 0), 4: _leaf(2, 1), 7: "5", **_text_pages(2)}),
    "under a low /Count": _pdf({1: CATALOG, 2: "<< /Type /Pages /Kids [3 0 R 40 0 R 4 0 R] "
                                               "/Count 1 /MediaBox [0 0 200 50] >>",
                                3: _leaf(2, 0), 4: _leaf(2, 1), **_text_pages(2)}),
}


@pytest.mark.parametrize("data", MISSING_KID.values(), ids=MISSING_KID.keys())
def test_a_kid_that_is_no_page_reads_as_a_blank_letter_page(data):
    note = "page 1 of the PDF's page tree names no object in the file and is read as a blank page"
    with pytest.warns(UserWarning, match=note):
        res = st.detect_pdf(data)
    assert res["page_count"] == 3 and res["warnings"] == [note]
    assert _texts(data) == ["page0", "", "page1"]
    assert _sizes(data) == [(300, 100), (612, 792), (300, 100)]      # as MuPDF reads it


def test_the_kids_that_name_no_object_are_listed():
    kids = " ".join(["3 0 R", *(f"{40 + i} 0 R" for i in range(12)), "4 0 R"])
    data = _pdf({1: CATALOG, 2: f"<< /Type /Pages /Kids [{kids}] /Count 14 >>", 3: _leaf(2, 0),
                 4: _leaf(2, 1), 60: "null", **_text_pages(2)})
    note = ("pages 1, 2, 3, 4, 5, 6, 7, 8, 9, 10 (+2 more) of the PDF's page tree name no object "
            "in the file and are read as blank pages")
    with pytest.warns(UserWarning, match=re.escape(note)):
        assert st.detect_pdf(data)["warnings"] == [note]


BOX = "/MediaBox [0 0 300 100]"
SHOWS0 = "/Contents 20 0 R /Resources << /Font << /F1 9 0 R >> >>"
ODD = {
    # kid 6 holds page "page0" (object 3) when read as a node; the root's second kid shows "page1"
    "untyped node": ("<< /Parent 2 0 R /Kids [3 0 R] /Count 1 >>", ["page0", "page1"]),
    "node of another /Type": ("<< /Type /Foo /Parent 2 0 R /Kids [3 0 R] /Count 1 >>",
                              ["page0", "page1"]),
    "/Page with /Kids": (f"<< /Type /Page /Parent 2 0 R {BOX} /Kids [3 0 R] /Count 1 >>",
                         ["", "page1"]),
    "page of another /Type": (f"<< /Type /Foo /Parent 2 0 R {BOX} {SHOWS0} >>",
                              ["page0", "page1"]),
    "untyped page": (f"<< /Parent 2 0 R {BOX} {SHOWS0} >>", ["page0", "page1"]),
    "indirect /Kids": ("<< /Type /Pages /Parent 2 0 R /Kids 7 0 R /Count 1 >>", ["page0", "page1"]),
}


@pytest.mark.parametrize("kid, texts", ODD.values(), ids=ODD.keys())
def test_odd_kids_read_as_mupdf_reads_them(kid, texts, recwarn):
    data = _pdf({1: CATALOG, 2: "<< /Type /Pages /Kids [6 0 R 4 0 R] /Count 2 >>", 6: kid,
                 3: _leaf(6, 0), 4: _leaf(2, 1), 7: "[3 0 R]", **_text_pages(2)})
    res = st.detect_pdf(data)
    assert res["page_count"] == 2 and res["warnings"] == [] and len(recwarn) == 0
    assert _texts(data) == texts


def test_the_catalog_as_a_kid_reads_as_a_blank_letter_page(recwarn):
    data = _pdf({1: CATALOG, 2: "<< /Type /Pages /Kids [1 0 R 4 0 R] /Count 2 >>",
                 4: _leaf(2, 1), **_text_pages(2)})
    assert _texts(data) == ["", "page1"] and _sizes(data) == [(612, 792), (300, 100)]
    assert st.detect_pdf(data)["warnings"] == [] and len(recwarn) == 0


@pytest.mark.parametrize("data, texts", [
    (_pdf({1: CATALOG, 2: "<< /Type /Pages /Kids [3 0 R 4 0 R 3 0 R] /Count 3 >>",
           3: _leaf(2, 0), 4: _leaf(2, 1), **_text_pages(2)}), ["page0", "page1", "page0"]),
    (_pdf({1: CATALOG, 2: "<< /Type /Pages /Kids [6 0 R 6 0 R] /Count 2 >>",
           6: "<< /Type /Pages /Parent 2 0 R /Kids [3 0 R] /Count 1 >>", 3: _leaf(6, 0),
           **_text_pages(1)}), ["page0", "page0"]),
    (_pdf({1: CATALOG, 2: f"<< /Type /Pages /Kids [<< /Type /Page /Parent 2 0 R {SHOWS0} {BOX} "
                          f">> 4 0 R] /Count 2 >>", 4: _leaf(2, 1), **_text_pages(2)}),
     ["page0", "page1"]),
    (_pdf({1: CATALOG, 2: f"<< /Type /Page {BOX} {SHOWS0} >>", **_text_pages(1)}), ["page0"]),
    (_pdf({1: CATALOG, 2: "<< /Kids [3 0 R 4 0 R] /Count 2 >>", 3: _leaf(2, 0), 4: _leaf(2, 1),
           **_text_pages(2)}), ["page0", "page1"]),
], ids=["a page listed twice", "a node listed twice", "a page held in /Kids",
        "a root that is a page", "no /Type on the root"])
def test_trees_both_libraries_read_alike_give_no_warning(data, texts, recwarn):
    res = st.detect_pdf(data)
    assert res["page_count"] == len(texts) and res["warnings"] == [] and len(recwarn) == 0
    assert _texts(data) == texts


@pytest.mark.parametrize("data", [
    _pdf({1: CATALOG, 2: "<< /Type /Pages /Kids [] /Count 0 >>"}),
    _pdf({1: "<< /Type /Catalog >>", 3: _leaf(2, 0), **_text_pages(1)}),
], ids=["no kids", "no /Pages"])
def test_a_document_of_no_page_reads_no_page(data, recwarn):
    res = st.detect_pdf(data)
    assert res["page_count"] == 0 and res["words"] == [] and res["warnings"] == []
    assert len(recwarn) == 0


def test_a_tree_claiming_pages_it_does_not_hold_and_holding_none():
    data = _pdf({1: CATALOG, 2: "<< /Type /Pages /Kids [] /Count 3 >>"})
    with pytest.warns(UserWarning, match="holds 0; no page was read"):
        res = st.detect_pdf(data)
    assert res["page_count"] == 0 and res["words"] == []


# ------------------------------------------------------------------------------ R5: the fix copy

def test_a_valid_tree_is_read_as_it_is(monkeypatch):
    kids = " ".join(f"{100 + i} 0 R" for i in range(300))
    nodes = {100 + i: _leaf(2) for i in range(300)}
    data = _pdf({1: CATALOG, 2: f"<< /Type /Pages /Kids [{kids}] /Count 300 >>", **nodes})
    monkeypatch.setattr(_document, "fixed", lambda *a: pytest.fail("a copy of a valid tree"))
    res = st.detect_pdf(data, pages=[0])
    assert res["warnings"] == [] and st.open_pdf(data).page_count == 300


def test_the_fix_copy_keeps_what_pages_inherit():
    # the node with the wrong /Count gives its pages their box, rotation and font
    data = _pdf({1: CATALOG, 2: "<< /Type /Pages /Kids [6 0 R 5 0 R] /Count 3 >>",
                 6: "<< /Type /Pages /Parent 2 0 R /Kids [3 0 R 4 0 R] /Count 1 /MediaBox "
                    "[0 0 400 200] /Rotate 90 /Resources << /Font << /F1 9 0 R >> >> >>",
                 3: "<< /Type /Page /Parent 6 0 R /Contents 20 0 R >>",
                 4: "<< /Type /Page /Parent 6 0 R /Contents 21 0 R >>", 5: _leaf(2, 2),
                 **_text_pages(3)})
    assert _texts(data) == ["page0", "page1", "page2"]
    assert _sizes(data) == [(200, 400), (200, 400), (300, 100)]


def test_the_fix_copy_of_a_file_with_a_cross_reference_stream():
    data = _pdf({1: CATALOG, 2: "<< /Type /Pages /Kids [3 0 R 4 0 R 5 0 R] /Count 2 >>",
                 3: _leaf(2, 0), 4: _leaf(2, 1), 5: _leaf(2, 2), **_text_pages(3)},
                xref_stream=True)
    assert _texts(data) == ["page0", "page1", "page2"]
    assert not _document.open_pdf(data).repaired


@pytest.mark.parametrize("root, kids", [
    # a node held inside its parent's /Kids, with a wrong count
    ("<< /Type /Pages /Kids [<< /Type /Pages /Parent 2 0 R /Kids [3 0 R 4 0 R] /Count 1 >> "
     "5 0 R] /Count 2 >>", ["page0", "page1", "page2"]),
    # a node held inside its parent's /Kids, holding a kid that names no object
    ("<< /Type /Pages /Kids [<< /Type /Pages /Parent 2 0 R /Kids [3 0 R 40 0 R] /Count 2 >> "
     "5 0 R] /Count 3 >>", ["page0", "", "page2"]),
], ids=["wrong count", "a kid that names no object"])
def test_the_fix_copy_of_nodes_held_in_their_parent(root, kids):
    data = _tree(root)
    assert _texts(data) == kids


def test_the_fix_copy_of_a_root_held_in_the_catalog():
    data = _pdf({1: "<< /Type /Catalog /Pages << /Type /Pages /Kids [3 0 R 4 0 R 5 0 R] "
                    "/Count 1 >> >>", 3: _leaf(2, 0), 4: _leaf(2, 1), 5: _leaf(2, 2),
                 **_text_pages(3)})
    assert _texts(data) == ["page0", "page1", "page2"]


def test_the_fix_copy_keeps_the_trailers_document_id():
    data = VALID.replace(b"/Count 3", b"/Count 2").replace(
        b"/Root 1 0 R >>", b"/Root 1 0 R /ID [<00112233> <44556677>] >>")
    opened = _document.open_pdf(data)
    assert opened.data.startswith(data) and len(opened.data) > len(data)     # a copy was made
    assert [bytes(x.original_bytes) for x in opened.reader.trailer["/ID"]] == [
        bytes.fromhex("00112233"), bytes.fromhex("44556677")]


def test_an_overlay_of_a_page_the_document_lacks_is_an_index_error():
    words = [{"page": 4, "final": True, "partial": False, "bbox_frac": (0.1, 0.1, 0.2, 0.2)}]
    with pytest.raises(IndexError):
        st.render_overlay(VALID, result={"words": words})
