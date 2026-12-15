"""Overlay + forensics quick start: no assets to download.

Builds a small redline PDF (a vector strike plus an explicit /StrikeOut annotation with an author),
then (1) prints the evidence each record carries (stroke color/width for the vector strike, and
author/color for the annotation) and (2) writes an overlay image of each struck page with the
detected strikes boxed.

    python examples/overlay_quickstart.py [OUT_DIR]

Only needs the base install (pypdfium2, which writes the sample PDF, and pillow ship with the
package).
"""
import sys

import pdf_strikethrough as st

from _redline import redline_pdf


def build_redline_pdf() -> bytes:
    """One page: a vector strike through 'brown', and an Acrobat-style /StrikeOut annotation
    (author 'J. Reviewer', red) through 'lazy'."""
    return redline_pdf("The quick brown fox jumps over the lazy dog", struck=("brown",),
                       color=(0.8, 0, 0), width=1.2, annotated=("lazy",), author="J. Reviewer")


def main() -> None:
    out_dir = sys.argv[1] if len(sys.argv) > 1 else "."
    pdf = build_redline_pdf()

    print("struck words with evidence (union of vector + annotation):")
    for w in st.strikethroughs_in_pdf(pdf, method="both"):
        bits = []
        if w.get("stroke_color") is not None:
            bits.append(f"stroke={w['stroke_color']} width={w.get('stroke_width')}")
        if w.get("annot_author"):
            bits.append(f"author={w['annot_author']!r} annot_color={w.get('annot_color')}")
        print(f"  p{w['page']} {w['chars']!r:<10} tier={w['tier']:<7} {'  '.join(bits)}")

    written = st.save_overlays(pdf, out_dir, dpi=150)
    print("\noverlay image(s):", written)


if __name__ == "__main__":
    main()
