"""PDFium's own fonts for a font a PDF names but does not embed, on every system.

PDFium draws a font a PDF names without embedding it (Helvetica, Times or Courier of the standard
14, or any other) with a font of the operating system when it finds one: on Windows, Arial for
Helvetica, Times New Roman for Times and Courier New for Courier; other systems find other fonts,
or none. A page's render, and so what the detectors find on it, would then depend on the system it
runs on. Importing this module gives PDFium a list of system fonts that finds none for such a
font, so it draws it with the fonts built into it (Chrom Sans, Serif, Fixed, Symbol and Dingbats),
the same on every system.

The built-in fonts cover Latin text only. A font PDFium looks up for a Chinese, Japanese or Korean
character set is still looked up among the system's fonts, as PDFium does by default, and drawn as
they allow. Text in another script in a font the PDF does not embed, Cyrillic or Greek for example,
can be missing from a render: PDFium asks for such a font with the same character set as for
Latin text, so it cannot be told apart here.

PDFium keeps one such list for the whole process: once the package is imported, other code in the
same process that draws PDFs with pypdfium2 gets the same fonts.
"""
import ctypes

import pypdfium2.raw as R

# the character sets PDFium names for Chinese, Japanese and Korean fonts: Shift JIS, Hangul,
# GB 2312 and Big5
_CJK_CHARSETS = frozenset((128, 129, 134, 136))

_SYSTEM = R.FPDF_GetDefaultSystemFontInfo()        # PDFium's own list of the system's fonts

# Whether the system's list answers the call PDFium is making. It does while PDFium lists the
# system's fonts (it opens a font with a localized name to read its PostScript name), and through a
# lookup for a CJK character set: when the system finds no font for that lookup, PDFium opens one by
# name (GetFont), a font of the system's matching the PDF's name or one with that character set.
_listing = False
_cjk_lookup = False


def _release(_):
    return None


def _enum_fonts(_, mapper):
    global _listing
    if _SYSTEM:
        _listing = True
        try:
            _SYSTEM.contents.EnumFonts(_SYSTEM, mapper)
        finally:
            _listing = False


def _map_font(_, weight, italic, charset, pitch_family, face, exact):
    global _cjk_lookup
    if not _listing:
        _cjk_lookup = charset in _CJK_CHARSETS
    if _SYSTEM and (_listing or _cjk_lookup):
        return _SYSTEM.contents.MapFont(_SYSTEM, weight, italic, charset, pitch_family, face, exact)
    return None


def _get_font(_, face):
    if _SYSTEM and (_listing or _cjk_lookup):
        return _SYSTEM.contents.GetFont(_SYSTEM, face)
    return None


# the rest are asked only of a font the system's list opened, so it answers them
def _get_font_data(_, font, table, buf, size):
    return _SYSTEM.contents.GetFontData(_SYSTEM, font, table, buf, size)


def _get_face_name(_, font, buf, size):
    return _SYSTEM.contents.GetFaceName(_SYSTEM, font, buf, size)


def _get_font_charset(_, font):
    return _SYSTEM.contents.GetFontCharset(_SYSTEM, font)


def _delete_font(_, font):
    _SYSTEM.contents.DeleteFont(_SYSTEM, font)


_FONTS = R.FPDF_SYSFONTINFO()
_FONTS.version = 1
for _field, _answer in (("Release", _release), ("EnumFonts", _enum_fonts), ("MapFont", _map_font),
                        ("GetFont", _get_font), ("GetFontData", _get_font_data),
                        ("GetFaceName", _get_face_name), ("GetFontCharset", _get_font_charset),
                        ("DeleteFont", _delete_font)):
    # the structure keeps each callback alive as long as it lives, and it lives with the module
    setattr(_FONTS, _field, type(getattr(_FONTS, _field))(_answer))
R.FPDF_SetSystemFontInfo(ctypes.byref(_FONTS))
