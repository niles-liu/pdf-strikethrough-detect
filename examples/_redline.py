"""The examples' sample PDF, written with pypdfium2 and pypdf (which the package installs): one
line of Helvetica, with a vector line through some words and a /StrikeOut annotation over
others."""
import ctypes
import io

import pypdfium2 as pdfium
import pypdfium2.raw as pdfium_c
from pypdf import PdfWriter
from pypdf.generic import (ArrayObject, DictionaryObject, FloatObject, NameObject, NumberObject,
                           TextStringObject)

WIDTH, HEIGHT = 595, 842


def _wide(text):
    """`text` as the UTF-16 string PDFium takes."""
    buf = ctypes.create_string_buffer((text + "\0").encode("utf-16-le"))
    return ctypes.cast(buf, pdfium_c.FPDF_WIDESTRING)


def _word_boxes(page, text):
    """Each word of `text` (split at spaces) as ``(x0, y0, x1, y1)`` in PDF points, read from
    PDFium's text page: from the first letter's left edge to the last one's right edge."""
    textpage = page.get_textpage()
    try:
        assert textpage.get_text_range() == text, "the page holds other text"
        boxes, start = {}, 0
        for word in text.split(" "):
            letters = [textpage.get_charbox(i, loose=True) for i in range(start, start + len(word))]
            boxes[word] = (letters[0][0], min(b[1] for b in letters),
                           letters[-1][2], max(b[3] for b in letters))
            start += len(word) + 1
        return boxes
    finally:
        textpage.close()


def redline_pdf(text, struck=(), color=(0, 0, 0), width=1.0, annotated=(), author=None,
                size=14, at=(72, 120)):
    """A one-page PDF with `text` in Helvetica at `size`, its baseline starting `at` (points from
    the page's top left). A line `width` points thick in `color` (RGB, 0 to 1) runs through each
    word of `struck`, 0.3 em above the baseline, as a redline export draws it; each word of
    `annotated` gets a red /StrikeOut annotation, by `author` when given. Returns its bytes."""
    pdf = pdfium.PdfDocument.new()
    page = pdf.new_page(WIDTH, HEIGHT)
    x, base = at[0], HEIGHT - at[1]

    font = pdfium_c.FPDFText_LoadStandardFont(pdf.raw, b"Helvetica")
    line = pdfium_c.FPDFPageObj_CreateTextObj(pdf.raw, font, size)
    pdfium_c.FPDFText_SetText(line, _wide(text))
    pdfium_c.FPDFPageObj_Transform(line, 1, 0, 0, 1, x, base)
    pdfium_c.FPDFPage_InsertObject(page.raw, line)
    pdfium_c.FPDFPage_GenerateContent(page.raw)
    boxes = _word_boxes(page, text)

    r, g, b = (round(c * 255) for c in color)
    for word in struck:
        x0, _, x1, _ = boxes[word]
        path = pdfium_c.FPDFPageObj_CreateNewPath(x0, base + 0.3 * size)
        pdfium_c.FPDFPath_LineTo(path, x1, base + 0.3 * size)
        pdfium_c.FPDFPageObj_SetStrokeColor(path, r, g, b, 255)
        pdfium_c.FPDFPageObj_SetStrokeWidth(path, width)
        pdfium_c.FPDFPath_SetDrawMode(path, pdfium_c.FPDF_FILLMODE_NONE, True)
        pdfium_c.FPDFPage_InsertObject(page.raw, path)
    pdfium_c.FPDFPage_GenerateContent(page.raw)
    out = io.BytesIO()
    pdf.save(out)
    page.close()
    pdf.close()
    if not annotated:
        return out.getvalue()

    # the annotations through pypdf, which writes each as an object of its own, as the PDF
    # specification asks (a viewer draws its appearance from the quad points and color)
    writer = PdfWriter(clone_from=io.BytesIO(out.getvalue()))
    for word in annotated:
        x0, y0, x1, y1 = boxes[word]
        annot = DictionaryObject({
            NameObject("/Type"): NameObject("/Annot"),
            NameObject("/Subtype"): NameObject("/StrikeOut"),
            NameObject("/Rect"): ArrayObject(FloatObject(v) for v in (x0, y0, x1, y1)),
            NameObject("/QuadPoints"): ArrayObject(FloatObject(v)
                                                   for v in (x0, y1, x1, y1, x0, y0, x1, y0)),
            NameObject("/C"): ArrayObject(FloatObject(v) for v in (1, 0, 0)),
            NameObject("/F"): NumberObject(4)})                  # printed
        if author:
            annot[NameObject("/T")] = TextStringObject(author)
        writer.add_annotation(page_number=0, annotation=annot)
    out = io.BytesIO()
    writer.write(out)
    return out.getvalue()
