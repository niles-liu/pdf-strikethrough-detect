"""Scanned quick start: no assets to download.

Builds the same redline PDF, rasterizes it to an image-only page (a synthetic "scan" with no text
layer), then runs the geometry -> OCR -> CNN pipeline on it and prints the struck words.

    pip install "pdf-strikethrough-detect[rapidocr]"
    python examples/scanned_quickstart.py

Needs the [rapidocr] extra (a free, pip-only OCR backend). The detection geometry + CNN are
OCR-independent; OCR only supplies the word boxes to attribute strikes to.
"""
import io
import sys

from PIL import Image

import pdf_strikethrough as st
from pdf_strikethrough.scanned import ScanConfig

from native_quickstart import build_redline_pdf


def rasterize_to_scan(pdf_bytes: bytes, dpi: int = 200) -> bytes:
    """Render each page to a grayscale image and write the images as a PDF of their own, with
    NO text layer: what a flatbed scan of a printed redline looks like to the detector."""
    with st.open_pdf(pdf_bytes) as doc:
        images = [Image.fromarray(st.render_page_gray(page, dpi)) for page in doc]
    out = io.BytesIO()
    images[0].save(out, "PDF", resolution=dpi, save_all=True, append_images=images[1:])
    return out.getvalue()


def main() -> int:
    # OCR can read a struck glyph as a non-Latin one ('ł' for a struck 'l'); never let printing it
    # crash on a narrow console encoding (a piped Windows stdout is cp1252).
    sys.stdout.reconfigure(errors="replace")
    try:
        import rapidocr  # noqa: F401 (eager check; the backend imports it lazily otherwise)
    except ImportError:
        print('this example needs the rapidocr extra: '
              'pip install "pdf-strikethrough-detect[rapidocr]"', file=sys.stderr)
        return 1
    from pdf_strikethrough.ocr import rapidocr_backend
    ocr = rapidocr_backend()

    scan = rasterize_to_scan(build_redline_pdf())
    res = st.detect_pdf(scan, ocr=ocr, scan_config=ScanConfig.confidence_free())
    print("page sources:", res["page_sources"])

    struck = [w for w in res["words"] if w["final"]]
    print(f"\n{len(struck)} struck word(s) on the scan:")
    for w in struck:
        print(f"  p{w['page']} {w['chars']!r}  (tier={w['tier']}, score={w.get('score')}, "
              f"cnn_prob={w.get('cnn_prob')})")
    print("\nmarkdown:", res["markdown"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
