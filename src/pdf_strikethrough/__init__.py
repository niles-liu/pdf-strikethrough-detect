"""pdf_strikethrough: detect struck-through (deleted) text in PDFs and scanned document images.

Quick start
-----------
Native / born-digital PDF (strikethroughs are vector drawings, so detection is EXACT, no OCR):

    import pdf_strikethrough as st
    for w in st.strikethroughs_in_pdf("contract.pdf"):
        print(w["page"], repr(w["chars"]), "partial" if w["partial"] else "full")
    print(st.clean_markdown("contract.pdf"))          # surviving text, deletions removed

Any PDF (routes native/scanned per page; scanned needs an OCR backend):

    res = st.detect_pdf("scan.pdf", ocr=st.rapidocr_backend())
    struck = [w for w in res["words"] if w["final"]]

Beyond PDFs: an image file, a Word document, or a pre-fetched cloud-OCR result:

    st.detect_image_file("scan.tiff", ocr=st.rapidocr_backend())   # .png/.jpg/.tiff (multi-page)
    st.strikethroughs_in_docx("contract.docx")                  # w:strike + tracked w:del
    st.detect_pdf("doc.pdf", words_by_page=st.words_from_textract(resp))   # Textract / DocAI

Low-level, on your own image (no PDF):

    lines = st.strike_lines(gray, dpi=200)            # OCR-free stroke geometry
    p = st.score_word(gray, (x0, y0, x1, y1))         # CNN strike probability for a word box
"""
import logging as _logging
import warnings as _warnings

from . import (active, calibration, cnn, detect, docx, lines, markdown, native, ocr, overlay,
               scanned, types)
from .active import dump_crops
from .cnn import (ensure_model, get_model_meta, score_crops, score_word, std_crop, verdict_of,
                  word_crop_px)
from .detect import (EncryptedPdfError, GarbledTextWarning, InvalidPdfError,
                     LimitExceededError, OcrRequiredError, apply_cnn_verdict,
                     classify_page_source, detect_image_file, detect_pdf, detect_scanned_image)
from .docx import strikethroughs_in_docx
from .lines import ink_mask, strike_lines, to_gray_u8
from .markdown import render_text
from .native import (native_annot_strikes, native_doc_strikes, native_flag_strikes,
                     native_markdown, native_page_strikes, page_strikes, strip_struck_markdown)
from .ocr import (Word, rapidocr_backend, tesseract_backend, words_from_azure_di,
                  words_from_docai, words_from_textract)
from .overlay import render_overlay, save_overlays
from .scanned import ScanConfig, analyze_scanned_page
from .types import DetectResult, GarbledWord, PageWords, Passage, StruckWord, Telemetry

# Library logging etiquette: attach a NullHandler so importing the package never emits records on
# its own. Diagnostics (page routing, per-page record counts, OCR/CNN timing) are logged at DEBUG
# under the "pdf_strikethrough" logger, which a caller opts into with
# logging.getLogger("pdf_strikethrough").
# ``warnings`` stays reserved for caller-facing hazards (silent-[] on scans, scanned-fallback, ...).
_logging.getLogger("pdf_strikethrough").addHandler(_logging.NullHandler())

__version__ = "0.14.2"

__all__ = [
    # high-level
    "strikethroughs_in_pdf", "clean_markdown", "provenance_text", "render_text", "detect_pdf",
    "detect_image_file", "detect_scanned_image", "strikethroughs_in_docx",
    "open_pdf", "render_page_gray", "render_overlay", "save_overlays",
    # native
    "native_page_strikes", "native_flag_strikes", "native_annot_strikes", "native_doc_strikes",
    "page_strikes", "native_markdown", "strip_struck_markdown",
    # scanned geometry + classifier
    "strike_lines", "ink_mask", "to_gray_u8", "analyze_scanned_page", "ScanConfig",
    "classify_page_source", "apply_cnn_verdict",
    # errors and warnings
    "OcrRequiredError", "EncryptedPdfError", "InvalidPdfError", "LimitExceededError",
    "GarbledTextWarning",
    # OCR (backends + pre-fetched cloud-result adapters)
    "Word", "rapidocr_backend", "tesseract_backend", "words_from_azure_di",
    "words_from_textract", "words_from_docai",
    # CNN
    "score_word", "score_crops", "std_crop", "word_crop_px", "verdict_of", "get_model_meta",
    "ensure_model",
    # active learning
    "dump_crops",
    # typing
    "StruckWord", "DetectResult", "Passage", "GarbledWord", "PageWords", "Telemetry",
    # submodules
    "active", "calibration", "cnn", "docx", "lines", "native", "ocr", "overlay", "scanned",
    "detect", "markdown", "types",
]


def open_pdf(source):
    """Open `source` (path, bytes, an open binary file, or an already-open fitz document) as a
    fitz document.
    Raises EncryptedPdfError for password-protected PDFs (routes through the same gate as
    ``detect_pdf``; an already-authenticated document passes), and InvalidPdfError for a file that
    is not a readable PDF, whose page tree MuPDF cannot walk, or whose page count changes as MuPDF
    repairs it while loading the pages. Loads every page once to check; to read a few pages of an
    untrusted file, pass it to ``detect_pdf`` with ``pages=``."""
    return detect._open_doc(source)[0].lib


def render_page_gray(page, dpi=lines.RENDER_DPI):
    """Render a fitz page to a grayscale uint8 (H, W) numpy array."""
    return detect._render_gray(page, dpi)


def strikethroughs_in_pdf(source, method="vector") -> "list[StruckWord]":
    """Struck-word records for a born-digital PDF (path/bytes/binary file/fitz doc), all pages, page
    by page and each page top to bottom. Exact, driven by the PDF's own strike drawings. `method`:
    'vector' (stroke geometry, precise partial-char spans; default), 'flag' (MuPDF's strikeout span
    flag), 'annot' (/StrikeOut annotations, with author/date forensics), or 'both' (union of all
    three, maximum recall).

    Scanned PDFs have no vector strikes, so this returns [] for them, and emits a
    ``UserWarning`` naming the scanned pages, because a silent [] on a scan (the package's own
    README opens with one) is the most dangerous confusion it can produce. Route scans through
    ``detect_pdf(..., ocr=...)`` instead."""
    doc = detect._open_doc(source)[0]
    try:
        for note in detect._page_tree_notes(doc):
            _warnings.warn(note, stacklevel=2)
        count = doc.page_count  # a damaged file's page count can change as its pages are read
        sources, kept = detect._classify(doc, range(count), count)
        scanned_pages = [p for p, source in sources.items() if source == "scanned"]
        detect._check_page_count(doc, count)
        if scanned_pages:
            shown = ", ".join(str(p) for p in scanned_pages[:10])
            more = "" if len(scanned_pages) <= 10 else f" (+{len(scanned_pages) - 10} more)"
            _warnings.warn(
                f"strikethroughs_in_pdf found {len(scanned_pages)} scanned page(s) "
                f"[{shown}{more}]: vector detection cannot see strikes on a scan and reports "
                f"nothing for them. Use detect_pdf(source, ocr=rapidocr_backend()) for scanned "
                f"pages.", stacklevel=2)
        return native.native_doc_strikes(doc, method, _kept=kept)
    finally:
        if not hasattr(source, "page_count"):
            doc.close()


def clean_markdown(source) -> str:
    """Markdown for a born-digital PDF with struck (deleted) spans removed: the surviving text.
    Requires the ``[markdown]`` extra (pymupdf4llm); raises ImportError with the pip command
    otherwise. For an extra-free equivalent use ``detect_pdf(source)["clean_text"]``.

    The spans removed are the ones pymupdf4llm marks ``~~``: the characters MuPDF flags as struck
    out, the signal ``method="flag"`` reads, not this package's vector detector. MuPDF can also
    flag the character a strike ends against when no space separates them, so the ``M`` of a
    ``May`` printed straight after a struck ``December`` goes too; the next letter of a partly
    struck word and the punctuation after a struck word can go the same way. PyMuPDF 2.0 (MuPDF
    1.28.5) does this more often than versions below it, also when the line ends within half its
    stroke width of the next character. ``detect_pdf``'s ``clean_text``, with ``method="vector"``
    (the default) or ``"both"``, stops at the struck characters.

    Characters struck with U+0336 overlays have no drawn line for MuPDF to flag, so pymupdf4llm
    leaves them unmarked; this function drops them itself, with their overlays, code blocks
    included. Text the strikeout flag marks is kept where pymupdf4llm sets it as a code block,
    such as a paragraph set entirely in a monospaced font, since it writes no ``~~`` there."""
    doc = detect._open_doc(source)[0]
    try:
        for note in detect._page_tree_notes(doc):
            _warnings.warn(note, stacklevel=2)
        count = doc.page_count  # a damaged file's page count can change as its pages are read
        if count == 0:
            return ""
        try:
            md = native.native_markdown(doc)
        except Exception as e:
            try:
                detect._check_page_count(doc, count)  # pymupdf4llm's error, after a repair
            except detect.InvalidPdfError:
                detect._drop_frames(e, None)
                raise
            raise
        detect._check_page_count(doc, count)
        return native.strip_struck_markdown(md)
    finally:
        if not hasattr(source, "page_count"):
            doc.close()


def provenance_text(result, template="[deleted: {}]") -> str:
    """Audit-preserving text from a ``detect_pdf``/``detect_image_file`` result: struck spans are
    replaced with ``[deleted: …]`` markers instead of removed (contrast ``clean_text``, which drops
    them). For RAG / indexing where a silent deletion is the hazard: the deleted text stays
    visible-as-deleted so a downstream index records that something *was* struck.

    `result` must carry ``markdown`` (i.e. ``include_markdown=True``, the default; ValueError
    otherwise); `template` is a ``str.format`` pattern receiving the struck text."""
    if "markdown" not in result:
        raise ValueError("provenance_text needs a result with 'markdown'; run detection with "
                         "include_markdown=True (the default)")
    return markdown.mark_provenance(result["markdown"], template=template)
