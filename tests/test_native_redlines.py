"""Native-path redline correctness: character-exact strike spans, page routing on rotated and
partly-imaged scans, and the paint/geometry rules that decide what counts as a strike stroke.
All fixtures are synthesized in-process; the corpus-level effect of these rules (records lost,
gained and corrected on the public benchmark set) is recorded in CHANGELOG.md."""
import io
import math

import numpy as np
import pytest
from PIL import Image
from _pdfgen import ANNOT_NO_VIEW, Doc, Point, Rect, X_TOP, rotation, text_length

import pdf_strikethrough as st
from pdf_strikethrough import _backend, detect, markdown as md, native
from _synth import _reopen, ours

FS = 12


def _redline(deleted, inserted, prefix="ends in ", suffix=" each year."):
    """One line where `deleted` (struck) is printed straight before `inserted` (underlined), with
    no space between them: get_text("words") returns the two as ONE word."""
    doc = Doc()
    page = doc.new_page()
    x, y = 72, 200
    page.insert_text((x, y), prefix, fontsize=FS)
    x += text_length(prefix, fontsize=FS)
    wd = text_length(deleted, fontsize=FS)
    page.insert_text((x, y), deleted, fontsize=FS, color=(1, 0, 0))
    page.draw_line((x, y - 0.3 * FS), (x + wd, y - 0.3 * FS), color=(1, 0, 0), width=0.8)
    x += wd
    wi = text_length(inserted, fontsize=FS)
    page.insert_text((x, y), inserted, fontsize=FS, color=(0, 0, 1))
    page.draw_line((x, y + 1.5), (x + wi, y + 1.5), color=(0, 0, 1), width=0.8)    # underline
    page.insert_text((x + wi, y), suffix, fontsize=FS)
    return doc


def _words(page):
    return {w[4]: Rect(w[:4]) for w in page.get_text("words")}


# ----------------------------------------------------------------------- character-exact spans

@pytest.mark.parametrize("method", ["vector", "both"])
@pytest.mark.parametrize("deleted, inserted", [("December", "May"), ("shall", "may"),
                                               ("Policy", "To"), ("Seller's", "its")])
def test_inserted_text_after_a_deletion_survives(deleted, inserted, method):
    pdf = _redline(deleted, inserted)
    res = st.detect_pdf(ours(pdf), method=method)
    (rec,) = res["words"]
    assert rec["chars"] == deleted and rec["partial"] and rec["char_span"] == (0, len(deleted))
    assert res["clean_text"] == f"ends in {inserted} each year."
    assert res["markdown"] == f"ends in ~~{deleted}~~{inserted} each year."


def test_relettered_label_strikes_the_one_character():
    # '(ed)': 'e' inserted, 'd' struck -- a single struck character inside a word is a deletion
    doc = Doc()
    page = doc.new_page()
    x, y = 72, 200
    for text, struck in (("(e", False), ("d", True), (") Notice", False)):
        w = text_length(text, fontsize=FS)
        page.insert_text((x, y), text, fontsize=FS)
        if struck:
            page.draw_line((x, y - 0.3 * FS), (x + w, y - 0.3 * FS), width=0.8)
        x += w
    res = st.detect_pdf(ours(_reopen(doc)))
    recs = [(r["text"], r["chars"], r["char_span"]) for r in res["words"]]
    assert recs == [("(ed)", "d", (2, 3))]
    assert res["clean_text"] == "(e) Notice"


def test_unstruck_trailing_punctuation_is_kept():
    res = st.detect_pdf(ours(_redline("sale", ".", prefix="the ", suffix=" Next")))
    assert res["words"][0]["chars"] == "sale"
    assert res["clean_text"] == "the . Next"


def _struck_from(text, start, end):
    """`text` on one line with a strike from the end of `text[:start]` to the end of `text[:end]`:
    the struck records as ``(text, chars)``."""
    doc = Doc()
    page = doc.new_page()
    x, y = 72, 200
    page.insert_text((x, y), text, fontsize=FS)
    x0, x1 = (x + text_length(text[:i], fontsize=FS) for i in (start, end))
    page.draw_line((x0, y - 0.3 * FS), (x1, y - 0.3 * FS), width=0.8)
    return [(r["text"], r["chars"]) for r in st.detect_pdf(ours(_reopen(doc)))["words"]]


def test_a_deletion_ending_on_a_glued_capital_strikes_just_that_letter():
    # '~~the T~~the': the deletion runs from the word before through the capital a lowercase
    # letter replaces, with no space between them
    text = "keep the Tthe rest"
    assert _struck_from(text, 5, 10) == [("the", "the"), ("Tthe", "T")]


def test_a_deletion_starting_at_a_glued_comma_strikes_the_comma():
    # 'information~~, and more~~': the stroke enters 'information,' from the right over its comma
    text = "keep information, and more"
    assert _struck_from(text, 16, len(text)) == [("information,", ","), ("and", "and"),
                                                 ("more", "more")]


def test_an_edge_run_is_kept_only_where_the_stroke_stops_at_a_character_boundary():
    # the run 'T' of 'Tthe', entered from the left at a fifth of the word: kept when, over exact
    # boxes, the stroke covers at least 90% of it and at most 10% of the 't' after it; a graze
    # (75% of the 'T', or on into a fifth of the 't'), estimated boxes or no shares (the
    # annotation path's call) stay dropped
    args = ("Tthe", [True, False, False, False], 0.2)
    left = (True, False)

    def span(shares, exact=True):
        return native._struck_span(*args, exact=exact, enters=left, shares=shares)

    assert span([1.0, 0, 0, 0]) == span([0.9, 0.1, 0, 0]) == (0, 1, False)
    assert span([0.75, 0, 0, 0]) is None
    assert span([1.0, 0.2, 0, 0]) is None
    assert span([1.0, 0, 0, 0], exact=False) is None
    assert native._struck_span(*args, exact=True, enters=left) is None
    # a leading combining mark has no width: on its own it is no run
    assert native._struck_span("\u0301lazy", [True] + [False] * 4, 0.02, exact=True,
                               enters=left, shares=[None, 0, 0, 0, 0]) is None
    # entered from the right, the next character is the one before the run; a zero-width
    # character inside the run (a ligature's tail) is skipped
    assert native._struck_span("and,", [False, False, False, True], 0.15, exact=True,
                               enters=(False, True), shares=[0, 0, 0.2, 1.0]) is None
    assert native._struck_span("fixy", [True, True, False, False], 0.2, exact=True,
                               enters=left, shares=[1.0, None, 0, 0]) == (0, 2, False)


@pytest.mark.parametrize("text, font, into", [("keep gone \u0301lazy", "helv+marks", 0.2),
                                              ("keep gone lazy", "helv", 4.0)])
def test_a_stroke_running_on_into_the_next_word_strikes_none_of_it(text, font, into):
    # past a struck word into the next one: 0.2 pt, over a leading combining mark (no width of
    # its own) and under a tenth of the 'l'; or 4 pt, over the 'l' and on into a fifth of the
    # 'a', a stroke end stopping inside a character
    doc = Doc()
    page = doc.new_page()
    page.insert_text((72, 200), text, fontsize=FS, fontname=font)
    w = _words(page)
    g, nxt = w["gone"], w[text.split()[-1]]
    y = (g.y0 + g.y1) / 2
    page.draw_line((g.x0, y), (nxt.x0 + into, y), width=0.8)
    assert [r["text"] for r in st.strikethroughs_in_pdf(ours(_reopen(doc)))] == ["gone"]


def test_overshoot_from_a_struck_neighbor_does_not_strike_a_character():
    doc = Doc()
    page = doc.new_page()
    page.insert_text((72, 200), "keep gone lazy", fontsize=FS)
    w = _words(page)
    g, lz = w["gone"], w["lazy"]
    y = (g.y0 + g.y1) / 2
    page.draw_line((g.x0, y), (lz.x0 + 2.0, y), width=0.8)          # runs on into 'l' of 'lazy'
    recs = st.strikethroughs_in_pdf(ours(_reopen(doc)))
    assert [r["text"] for r in recs] == ["gone"]


@pytest.mark.parametrize("struck_part, chars", [(1.0, "CO2"), (0.5, "C")])
def test_struck_subscript_is_struck_with_its_word(struck_part, chars):
    # the strike stops short of the subscript '2', as redline tools draw it; the '2' joins only a
    # struck neighbor
    doc = Doc()
    page = doc.new_page()
    x, y = 72, 200
    w = text_length("CO", fontsize=FS)
    page.insert_text((x, y), "CO", fontsize=FS)
    page.insert_text((x + w, y + 2), "2", fontsize=7)
    page.draw_line((x + 0.5, y - 4), (x + struck_part * w - 0.5, y - 4), width=0.8)
    (rec,) = st.strikethroughs_in_pdf(ours(_reopen(doc)))
    assert (rec["text"], rec["chars"]) == ("CO2", chars)


def test_short_strike_through_a_lowered_subscript_strikes_it():
    # the 2 of CO2 set 3 pt low, struck on its own by a 3.4 pt line through its middle
    doc = Doc()
    page = doc.new_page()
    x, y = 72, 200
    w = text_length("CO", fontsize=FS)
    page.insert_text((x, y), "CO", fontsize=FS)
    page.insert_text((x + w, y + 3), "2", fontsize=7)
    r = [c for b in page.get_text("rawdict")["blocks"] for ln in b["lines"]
         for s in ln["spans"] for c in s["chars"] if c["c"] == "2"][0]["bbox"]
    page.draw_line((r[0] + 0.2, (r[1] + r[3]) / 2), (r[0] + 3.6, (r[1] + r[3]) / 2), width=0.5)
    (rec,) = st.strikethroughs_in_pdf(ours(_reopen(doc)))
    assert (rec["text"], rec["chars"]) == ("CO2", "2")


def test_rest_of_a_ligature_is_struck_with_its_first_letter():
    # a PDF that maps an 'fi' ligature to the letters 'f' and 'i' extracts as an 'f' box spanning
    # the glyph and a zero-width 'i' at its right edge: a strike stopping short of that edge must
    # take the 'i' with the 'f', not leave 'ile'
    doc = Doc()
    page = doc.new_page()
    page.insert_text((72, 200), "keep the file now", fontsize=FS)
    word = _words(page)["file"]
    f, i = native._PageChars(ours(page)).lookup((*word, "file")).boxes[:2]
    page.draw_line((f[0], (f[1] + f[3]) / 2), (i[2] - 0.6, (f[1] + f[3]) / 2), width=0.6)
    page = _reopen(doc)[0]
    chars = native._PageChars(page)
    real = chars.lookup

    def as_ligature(w):
        found = real(w)
        if w[4] == "file":
            f, i, *rest = found.boxes
            found = found._replace(boxes=[(f[0], f[1], i[2], f[3]), (i[2], i[1], i[2], i[3]),
                                          *rest])
        return found

    chars.lookup = as_ligature
    recs = native.native_page_strikes(ours(page), 0, _chars=chars)
    assert [(r["text"], r["chars"]) for r in recs] == [("file", "fi")]


def test_annot_span_snaps_to_characters():
    doc = _redline("December", "May")
    page = doc[0]
    x = 72 + text_length("ends in ", fontsize=FS)
    wd = text_length("December", fontsize=FS)
    r = _words(page)["DecemberMay"]
    page.add_strikeout_annot(Rect(x, r.y0, x + wd, r.y1))
    (rec,) = st.strikethroughs_in_pdf(ours(_reopen(doc)), method="annot")
    assert rec["chars"] == "December" and rec["partial"]


# ----------------------------------------------------------------------- what counts as a stroke

def _line_with(build):
    doc = Doc()
    page = doc.new_page()
    build(page)
    page.insert_text((72, 200), "alpha bravo charlie", fontsize=FS)
    return _reopen(doc)


def _bravo_mid():
    tmp = Doc()
    page = tmp.new_page()
    page.insert_text((72, 200), "alpha bravo charlie", fontsize=FS)
    r = _words(page)["bravo"]
    return r, (r.y0 + r.y1) / 2


def test_fill_only_shape_edges_are_not_strokes():
    r, y = _bravo_mid()
    # a white polygon whose top edge crosses every word's middle band
    res = st.detect_pdf(ours(_line_with(lambda p: p.draw_polyline(
        [(60, y), (300, y), (320, y + 60), (40, y + 60)], color=None, fill=(1, 1, 1),
        closePath=True))))
    assert res["words"] == [] and res["clean_text"] == "alpha bravo charlie"


def test_thin_fill_only_bar_is_a_strike_in_its_own_color():
    r, y = _bravo_mid()
    # a red bar, sheared so it is drawn as lines, not a rect
    (rec,) = st.strikethroughs_in_pdf(ours(_line_with(lambda p: p.draw_polyline(
        [(r.x0, y - 0.6), (r.x1, y - 0.6), (r.x1 + 0.8, y + 0.6), (r.x0 + 0.8, y + 0.6)],
        color=None, fill=(1, 0, 0), closePath=True))))
    assert rec["text"] == "bravo" and rec["stroke_color"] == (1.0, 0.0, 0.0)


def test_highlighter_wide_line_is_not_a_strike():
    r, y = _bravo_mid()
    doc = _line_with(lambda p: p.draw_line((r.x0, y), (r.x1, y), color=(1, 1, 0), width=12))
    assert st.strikethroughs_in_pdf(ours(doc)) == []


@pytest.mark.parametrize("deg", [0.5, 1.0, 1.5])
def test_slightly_slanted_strike_strikes_every_word(deg):
    doc = Doc()
    page = doc.new_page()
    page.insert_text((72, 200), "the parties agree to pay ninety days after notice", fontsize=FS)
    ws = page.get_text("words")
    x0, x1 = ws[0][0], ws[-1][2]
    yc = (ws[0][1] + ws[0][3]) / 2 + 1
    dy = math.tan(math.radians(deg)) * (x1 - x0)
    page.draw_line((x0, yc - dy / 2), (x1, yc + dy / 2), width=0.8)
    assert len(st.strikethroughs_in_pdf(ours(_reopen(doc)))) == len(ws)


def _leaning(deg, slack=0.0):
    """'bravo' crossed through its middle by a line leaning `deg` degrees, its rise `slack` pt
    short of that angle's."""
    r, y = _bravo_mid()
    rise = math.tan(math.radians(deg)) * (r.x1 - r.x0) - slack
    return _line_with(lambda p: p.draw_line((r.x0, y + rise / 2), (r.x1, y - rise / 2), width=0.8))


@pytest.mark.parametrize("deg", [4, 8, 12])
def test_leaning_strike_strikes_the_word(deg):
    # 12 degrees is the cap: drawn a hair inside it, so rounding in the written PDF can't tip it over
    res = st.detect_pdf(ours(_leaning(deg, slack=0.02)))
    assert [(r["text"], r["chars"]) for r in res["words"]] == [("bravo", "bravo")]
    assert res["clean_text"] == "alpha charlie"


@pytest.mark.parametrize("deg", [13, 15, 25])
def test_line_leaning_past_the_cap_is_not_a_strike(deg):
    assert st.strikethroughs_in_pdf(ours(_leaning(deg))) == []


def _digit_with(draw):
    """'5' (9 pt, 5 pt wide) with a mark `draw(page, x, y)` centred on its middle."""
    doc = Doc()
    page = doc.new_page()
    page.insert_text((72, 200), "item 5 and 7 more", fontsize=9)
    r = _words(page)["5"]
    draw(page, (r.x0 + r.x1) / 2, (r.y0 + r.y1) / 2)
    return _reopen(doc)


def _tick(rise):
    """A 3.2 pt line rising `rise` pt."""
    return lambda p, x, y: p.draw_line((x - 1.6, y + rise / 2), (x + 1.6, y - rise / 2), width=0.6)


def test_short_strike_over_one_digit_is_a_strike():
    res = st.detect_pdf(ours(_digit_with(_tick(0.0))))
    assert [(r["text"], r["chars"]) for r in res["words"]] == [("5", "5")]
    assert res["clean_text"] == "item and 7 more"


def test_short_steep_tick_over_one_digit_is_not_a_strike(monkeypatch):
    # rising 1.45 pt over 3.2 (24 degrees): inside the 1.5 pt allowance for a level line, so only
    # the slope cap keeps the digit live
    assert st.strikethroughs_in_pdf(ours(_digit_with(_tick(1.45)))) == []
    monkeypatch.setattr(native, "MAX_STROKE_SLOPE", math.tan(math.radians(30)))
    assert [r["text"] for r in st.strikethroughs_in_pdf(ours(_digit_with(_tick(1.45))))] == ["5"]


def _curve_tick(p, x, y):
    (ax, ay), (bx, by) = (x - 1.6, y + 0.725), (x + 1.6, y - 0.725)
    sh = p.new_shape()
    sh.draw_bezier((ax, ay), (ax + (bx - ax) / 3, ay + (by - ay) / 3),
                   (ax + (bx - ax) * 2 / 3, ay + (by - ay) * 2 / 3), (bx, by))
    sh.finish(width=0.6)
    sh.commit()


@pytest.mark.parametrize("draw", [
    _curve_tick,
    lambda p, x, y: p.draw_polyline([(x - 1.6, y + 0.725), (x + 1.6, y - 0.725),
                                     (x + 1.6, y - 0.125), (x - 1.6, y + 1.325)],
                                    color=None, fill=(0, 0, 0), closePath=True),
    lambda p, x, y: p.draw_rect((x - 1.6, y - 1.6, x + 1.6, y + 1.6), color=None, fill=(0, 0, 0)),
    lambda p, x, y: p.draw_rect((x - 1.7, y - 1.7, x + 1.7, y + 1.7), color=(0, 0, 0), width=0.4),
], ids=["curve-tick", "filled-tick", "filled-square", "stroked-box"])
def test_short_tick_or_box_of_any_kind_over_one_digit_is_not_a_strike(draw):
    # the cap covers curves too, and a bar under 6 pt wide must be as flat as a short line
    assert st.strikethroughs_in_pdf(ours(_digit_with(draw))) == []


def test_fraction_bar_beside_a_full_size_character_is_not_a_strike():
    # TeX sets '(0, 3/2, 2]' with a small 3 over a small 2 and the comma at full size, and the
    # extractor reads '2,' as one word: the 4.5 pt bar crosses that word's strike band, but it sits
    # above the small 2's own strike band
    doc = Doc()
    page = doc.new_page()
    page.insert_text((72, 200), "over (0, ", fontsize=10)
    x = 72 + text_length("over (0, ", fontsize=10)
    page.insert_text((x + 0.3, 195.8), "3", fontsize=7)
    page.insert_text((x + 0.3, 203.5), "2", fontsize=7)
    page.insert_text((x + 4.8, 200), ", 2] then", fontsize=10)
    page.draw_line((x, 197), (x + 4.5, 197), width=0.4)
    assert "2," in [w[4] for w in page.get_text("words")]
    assert st.strikethroughs_in_pdf(ours(doc)) == []


def test_long_fraction_bar_beside_full_size_characters_is_not_a_strike():
    # '(13/40, 1)': a bar over 6 pt long, past the word's band test, must still run through each
    # small digit's own band to strike it; it runs under the 13 and over the 40
    doc = Doc()
    page = doc.new_page()
    page.insert_text((72, 200), "over (", fontsize=10)
    x = 72 + text_length("over (", fontsize=10)
    w = text_length("13", fontsize=7)
    page.insert_text((x + 0.3, 195.8), "13", fontsize=7)
    page.insert_text((x + 0.3, 203.5), "40", fontsize=7)
    page.insert_text((x + w + 0.6, 200), ", 1) then", fontsize=10)
    page.draw_line((x, 197), (x + w + 0.6, 197), width=0.4)
    assert {"(13", "40,"} <= {w[4] for w in page.get_text("words")}
    assert w + 0.6 >= native.DASH_MAX_SEG
    assert st.strikethroughs_in_pdf(ours(doc)) == []


ROOT = "\N{SQUARE ROOT}"         # set in Symbol, which has it


def _root_of(rest, strike=None, raised=0.0, root_size=FS, bar=None, over_sign=False):
    """'the value of ' + a radical sign + `rest` + ' today', the sign `raised` pt off the line's
    baseline at `root_size`. `strike` = (start, end) draws a strike at 0.3 em from `start` pt
    after the sign's right edge (None: from 1 pt before the sign) to `end` pt past `rest`; `bar`
    draws the radical's bar over `rest` at that height in ems; `over_sign` draws one more strike
    at 0.3 em from 1 pt before the sign to its right edge."""
    doc = Doc()
    page = doc.new_page()
    page.insert_text((72, 200), "the value of ", fontsize=FS)
    x = 72 + text_length("the value of ", fontsize=FS)
    x1 = page.insert_text((x, 200 - raised), ROOT, fontname="symbol", fontsize=root_size).x
    x2 = page.insert_text((x1, 200), rest, fontname="helv+marks", fontsize=FS).x
    page.insert_text((x2, 200), " today", fontsize=FS)
    if strike is not None:
        start, end = strike
        page.draw_line((x - 1 if start is None else x1 + start, 200 - 0.3 * FS),
                       (x2 + end, 200 - 0.3 * FS), color=(1, 0, 0), width=0.6)
    if bar is not None:
        page.draw_line((x1, 200 - bar * FS), (x2, 200 - bar * FS), width=0.5)
    if over_sign:
        page.draw_line((x - 1, 200 - 0.3 * FS), (x1, 200 - 0.3 * FS), color=(1, 0, 0), width=0.6)
    return _reopen(doc)


def _strikes(doc):
    return [(r["text"], r["chars"], r["partial"]) for r in st.strikethroughs_in_pdf(ours(doc))]


def test_radical_bar_over_its_radicand_is_not_a_strike():
    # TeX sets the sign off the radicand's baseline, so the word has no one baseline and its band
    # spans the tall sign; the bar just above the digits' tops is outside their own bands
    for bar in (0.72, 0.8):
        assert _strikes(_root_of("27", raised=3.0, root_size=16, bar=bar)) == []


@pytest.mark.parametrize("raised", [0.0, 6.0])
def test_strike_through_a_radical_and_its_radicand_strikes_both(raised):
    # a sign set high, as TeX hangs it, has its own band above a strike through its middle: it is
    # struck when the stroke crosses it and its radicand is struck
    assert _strikes(_root_of("u", strike=(None, 1.0), raised=raised)) == [
        (ROOT + "u", ROOT + "u", False)]


def test_radical_sign_goes_with_the_radicand_after_a_combining_mark():
    # a zero-width overline after the sign: the radicand is the first character with a width
    over = "\N{COMBINING OVERLINE}"
    assert _strikes(_root_of(over + "2", strike=(None, 1.0), raised=6.0)) == [
        (ROOT + over + "2", ROOT + over + "2", False)]


def test_strike_over_a_raised_radical_sign_alone_joins_its_radicand():
    # one stroke over the sign to its right edge and one through the radicand from there, as a
    # tool striking each run writes them: the first runs under the raised sign's own band and
    # crosses no other character, so it is kept for the sign
    assert _strikes(_root_of("27", strike=(0.0, 1.0), raised=6.0, over_sign=True)) == [
        (ROOT + "27", ROOT + "27", False)]


@pytest.mark.parametrize("rest", ["2 is irrational", " 2 is irrational"])
def test_strike_starting_at_a_radical_sign_strikes_the_words_after_it(rest):
    # Word and Chrome draw a deletion right after a sign as one stroke from the sign's right edge
    assert _strikes(_root_of(rest, strike=(0.0, 0.0))) == [
        (ROOT + "2", "2", True) if rest[0] == "2" else ("2", "2", False),
        ("is", "is", False), ("irrational", "irrational", False)]


@pytest.mark.parametrize("gap", [0.3, 0.8, 1.5])
def test_strike_after_a_radical_sign_leaves_the_sign_live(gap):
    # a strike through the radicand alone does not take the sign the stroke never reaches
    assert _strikes(_root_of("27", strike=(gap, 0.0))) == [(ROOT + "27", "27", True)]


def test_fraction_bar_over_a_hanging_radical_sign_is_not_a_strike():
    # TeX hangs its radical sign from the bar above the radicand, so the sign's origin sits just
    # under a fraction bar over it ('1' over the root of 3): the bar is inside the sign's own band,
    # though not the radicand's. The sign goes with its radicand
    doc = Doc()
    page = doc.new_page()
    page.insert_text((72, 206), "or", fontsize=FS)
    x = 72 + text_length("or ", fontsize=FS)
    page.insert_text((x + 3, 198.5), "1", fontsize=8)
    end = page.insert_text((x, 202), ROOT, fontname="symbol", fontsize=8)
    page.insert_text((end.x + 1.5, 207.5), "3", fontsize=8)
    page.draw_line((x, 200), (x + 12, 200), width=0.44)
    assert ROOT + "3" in [w[4] for w in page.get_text("words")]
    assert st.strikethroughs_in_pdf(ours(doc)) == []


def _legend(opacity=0.8, box=True, line_after=False, highlight=False, marker=False):
    """A plot legend's text over a gridline: the line, then a box filled white at `opacity`, then
    the text; or the line drawn after the text, with a translucent highlight over both. `marker`
    first draws a square both filled and stroked elsewhere on the page."""
    doc = Doc()
    page = doc.new_page()
    y = 200 - 0.3 * FS
    if marker:
        page.draw_rect(Rect(20, 20, 50, 50), color=(0, 0, 0), fill=(0, 0, 1))
    if not line_after:
        page.draw_line((40, y), (400, y), color=(0.69, 0.69, 0.69), width=0.8)
    if box:
        page.draw_rect(Rect(60, 185, 260, 210), color=(0.8, 0.8, 0.8), fill=(1, 1, 1),
                       fill_opacity=opacity)
    page.insert_text((72, 200), "first series, fitted rate", fontsize=FS)
    if line_after:
        page.draw_line((40, y), (400, y), color=(0.69, 0.69, 0.69), width=0.8)
    if highlight:
        page.draw_rect(Rect(60, 185, 260, 210), color=None, fill=(1, 1, 0),
                       fill_opacity=0.6)
    return doc


@pytest.mark.parametrize("opacity", [0.8, 1.0])
def test_gridline_behind_a_legend_box_is_not_a_strike(opacity):
    assert st.strikethroughs_in_pdf(ours(_legend(opacity))) == []


def test_filled_and_stroked_path_before_the_gridline_keeps_the_paint_order():
    # a path both filled and stroked takes two places in the paint log, so one drawn first must
    # not leave the gridline and the legend box unplaced
    doc = _legend(marker=True)
    assert [d["type"] for d in doc[0].get_drawings()] == ["fs", "s", "fs"]
    assert st.strikethroughs_in_pdf(ours(doc)) == []


_FILLS = {
    "box": b"60 630 200 25 re f",
    "frame": b"60 630 200 25 re 63 633 194 19 re f*",
    "frame_nonzero": b"60 630 200 25 re 63 652 m 257 652 l 257 633 l 63 633 l h f",
    "two_bars": b"60 650 200 5 re 60 630 200 5 re f",
}


@pytest.mark.parametrize("fill", list(_FILLS))
def test_fill_after_a_strike_hides_it_only_where_it_paints(fill):
    # a strike, an opaque fill, then the text: a box over the strike hides it, while a fill whose
    # box takes in the strike but whose paint leaves it bare (a frame around a hole, by either
    # fill rule, or two bars in one path) does not
    doc = Doc()
    page = doc.new_page()
    page.insert_text((72, 200), "deleted clause text", fontsize=FS)
    y = b"%.2f" % (page.rect.height - 200 + 0.3 * FS)
    page.raw(b"q 1 0 0 RG 0.8 w 70 " + y + b" m 230 " + y + b" l S Q\nq 0.2 0.4 0.8 rg "
             + _FILLS[fill] + b" Q\n", first=True)
    words = [r["text"] for r in st.strikethroughs_in_pdf(ours(_reopen(doc)))]
    assert words == ([] if fill == "box" else ["deleted", "clause", "text"])


@pytest.mark.parametrize("kw", [{"opacity": 0.3}, {"box": False}, {"line_after": True},
                                {"line_after": True, "highlight": True}])
def test_line_not_behind_the_text_background_still_strikes(kw):
    # a faint box, none, or a line painted after the text (a highlight after both included): the
    # line is not behind the text's background. A line drawn before the text with nothing between
    # them strikes it too, as typesetters draw rules first
    words = [r["text"] for r in st.strikethroughs_in_pdf(ours(_legend(**kw)))]
    assert words == ["first", "series,", "fitted", "rate"]


@pytest.mark.parametrize("behind", [False, True])
def test_paths_with_no_segments_do_not_shift_the_paint_order(behind):
    # four fills of a lone point before the text, as matplotlib writes for a one-point line:
    # they paint nothing, and a reader may list them as drawings or not. A line drawn after the
    # text with a highlight over both still strikes it; a gridline behind a legend box does not
    doc = _legend(line_after=not behind, highlight=not behind)
    doc[0].raw(b"10 10 m h f\n" * 4, first=True)
    words = [r["text"] for r in st.strikethroughs_in_pdf(ours(doc))]
    assert words == ([] if behind else ["first", "series,", "fitted", "rate"])


@pytest.mark.parametrize("method", ["text_trace", "paint_log"])
def test_failed_paint_order_pass_keeps_the_stroke(method, monkeypatch):
    # with the paint order unknown, a gridline behind a legend box is read as any other line
    page = ours(_legend()[0])

    def fail(*args, **kwargs):
        raise RuntimeError("pass failed")

    monkeypatch.setattr(_backend.Page, method, fail)
    words = [r["text"] for r in native.native_page_strikes(page, 0)]
    assert words == ["first", "series,", "fitted", "rate"]


def test_hand_drawn_strike_with_jitter_strikes_the_whole_word():
    # a pen stroke sampled every 1.5 pt, wobbling up to 0.45 pt: some of its pieces lean past the
    # cap, but they chain with the level ones into one run
    doc = Doc()
    page = doc.new_page()
    page.insert_text((72, 200), "the parties shall indemnify", fontsize=12)
    r = _words(page)["indemnify"]
    y = (r.y0 + r.y1) / 2 + 1
    wobble = [0, 0.4, 0.1, -0.35, 0.05, 0.45, -0.1, -0.4, 0.2, 0.0, 0.35, -0.2, 0.25, -0.3, 0.1]
    n = math.ceil((r.x1 - r.x0 + 2) / 1.5) + 1
    page.draw_polyline([(r.x0 - 1 + 1.5 * i, y + wobble[i % len(wobble)]) for i in range(n)],
                       width=0.8, color=(1, 0, 0))
    res = st.detect_pdf(ours(_reopen(doc)))
    assert [(r["text"], r["chars"]) for r in res["words"]] == [("indemnify", "indemnify")]


@pytest.mark.parametrize("deg", [5, 8, 11])
def test_underline_of_slanted_text_is_not_a_strike(deg):
    # text set at a slant has an upright box taller than its line, so a line along its baseline
    # crosses the box's middle band
    doc = Doc()
    page = doc.new_page()
    org = Point(100, 300)
    page.insert_text(org, "Approved for release", fontsize=12, morph=(org, rotation(-deg)))
    length = text_length("Approved for release", fontsize=12)
    a, b, c, d, _e, _f = rotation(-deg)

    def turned(x, y):                       # (x, y) from `org`, turned with the text
        return Point(org.x + x * a + y * c, org.y + x * b + y * d)

    page.draw_line(turned(0, 1.5), turned(length, 1.5), width=0.6, color=(0, 0, 1))
    assert st.strikethroughs_in_pdf(ours(_reopen(doc))) == []


def _hidden_dash_over(text, letter, mark):
    """`text` with an invisible '-' laid 2 pt low over its `letter`, as some redline tools do,
    and a 3.3 pt line across that letter: through its middle (`mark='strike'`) or under it."""
    doc = Doc()
    page = doc.new_page()
    page.insert_text((72, 200), text, fontsize=12)
    chars = page.get_text("rawdict")["blocks"][0]["lines"][0]["spans"][0]["chars"]
    c = Rect(next(ch["bbox"] for ch in chars if ch["c"] == letter))
    page.insert_text((c.x0, 202), "-", fontsize=12.4, render_mode=3)
    y = (c.y0 + c.y1) / 2 if mark == "strike" else 201
    page.draw_line((c.x0, y), (c.x0 + 3.3, y), width=0.6, color=(0, 0, 1))
    assert "-" in [w[4] for w in page.get_text("words")]
    return _reopen(doc)


def test_invisible_text_over_an_inserted_letter_is_not_struck_by_its_underline():
    # the underline of the inserted 't' runs through the lower, invisible '-' box's middle band
    assert st.strikethroughs_in_pdf(ours(_hidden_dash_over("add Ttest now", "t", "underline"))) == []


def test_invisible_text_over_a_struck_letter_is_struck_with_it():
    recs = st.strikethroughs_in_pdf(ours(_hidden_dash_over("and Llight duty", "l", "strike")))
    assert sorted((r["text"], r["chars"]) for r in recs) == [("-", "-"), ("Llight", "l")]


def test_strike_over_an_invisible_only_text_layer_is_kept():
    # an OCR'd scan with its markup flattened to vectors: the text layer is all invisible
    doc = Doc()
    page = doc.new_page()
    page.insert_text((72, 200), "the parties shall indemnify", fontsize=11, render_mode=3)
    r = _words(page)["shall"]
    page.draw_line((r.x0, (r.y0 + r.y1) / 2), (r.x1, (r.y0 + r.y1) / 2), width=0.8)
    assert [(r["text"], r["chars"]) for r in st.strikethroughs_in_pdf(ours(_reopen(doc)))] == [
        ("shall", "shall")]


# ----------------------------------------------------------------------- the strike band

def _marked_line(font, heights, size=FS, base=200, width=0.6):
    """'alpha bravo charlie' in `font`, with a line under or through 'bravo' at each height in
    `heights` (ems of the font size above the baseline; 'x' is the middle of the x-height)."""
    xmid = X_TOP[font] / 2
    doc = Doc()
    page = doc.new_page()
    page.insert_text((72, base), "alpha bravo charlie", fontname=font, fontsize=size)
    r = _words(page)["bravo"]
    for h in heights:
        y = base - size * (xmid if h == "x" else h)
        page.draw_line((r.x0, y), (r.x1, y), width=width)
    return _reopen(doc)


# Courier's word box, and bold Times' and Helvetica's, put the baseline inside the box-share band
@pytest.mark.parametrize("font", ["cour", "cobo", "tiro", "tibo", "helv", "hebo"])
@pytest.mark.parametrize("heights", [[0.0], [0.0, -0.12], [-0.12]],
                         ids=["at-baseline", "double", "under-baseline"])
def test_underline_is_not_a_strike_in_any_font(font, heights):
    assert st.strikethroughs_in_pdf(ours(_marked_line(font, heights))) == []


@pytest.mark.parametrize("font", ["cour", "cobo", "tiro", "tibo", "helv", "hebo"])
@pytest.mark.parametrize("height", ["x", 0.15, 0.40], ids=["mid-x-height", "low", "high"])
def test_strike_through_the_letters_counts_in_any_font(font, height):
    (rec,) = st.strikethroughs_in_pdf(ours(_marked_line(font, [height])))
    assert (rec["text"], rec["chars"], rec["partial"]) == ("bravo", "bravo", False)


def test_overline_above_the_capitals_is_not_a_strike():
    assert st.strikethroughs_in_pdf(ours(_marked_line("cour", [0.9]))) == []


def _superscript_word(strike_y=None, underline=False):
    """'see note' + a raised 7 pt '12' joined to 'note', in Courier: one word, 'note12'."""
    doc = Doc()
    page = doc.new_page()
    x, y = 72, 200
    page.insert_text((x, y), "see note", fontname="cour", fontsize=FS)
    x += text_length("see note", fontname="cour", fontsize=FS)
    page.insert_text((x, y - 4.5), "12", fontname="cour", fontsize=7)
    r = _words(page)["note12"]
    if underline:
        page.draw_line((r.x0, y), (r.x1, y), width=0.6)
    if strike_y is not None:
        page.draw_line((r.x0, y - strike_y), (r.x1, y - strike_y), width=0.6)
    return _reopen(doc)


def test_superscript_does_not_move_the_baseline():
    # an underline at the main baseline under a word ending in a superscript stays live, and a
    # strike through the main letters strikes the superscript with them
    assert st.strikethroughs_in_pdf(ours(_superscript_word(underline=True))) == []
    (rec,) = st.strikethroughs_in_pdf(ours(_superscript_word(strike_y=2.6, underline=True)))
    assert (rec["text"], rec["chars"], rec["partial"]) == ("note12", "note12", False)


def test_strike_band_follows_text_set_upside_down():
    # text upside down in unrotated space (/Rotate 180): its letters run below the baseline there
    def doc_with(dy):
        doc = Doc()
        page = doc.new_page()
        page.insert_text((300, 400), "keep gone here", fontname="cour", fontsize=FS, rotate=180)
        g = _words(page)["gone"]
        page.draw_line((g.x0, 400 + dy), (g.x1, 400 + dy), width=0.6)
        page.set_rotation(180)
        return _reopen(doc)
    assert [r["text"] for r in st.strikethroughs_in_pdf(ours(doc_with(2.6)))] == ["gone"]
    assert st.strikethroughs_in_pdf(ours(doc_with(0.0))) == []


def _content_page(ops):
    """A page whose content stream is `ops` (PDF space, y up: the page's y = 200 is 642; /helv is
    Helvetica)."""
    doc = Doc()
    doc.new_page().raw(ops)
    return doc


def _struck_with_line(doc, target, y):
    page = doc[0]
    r = _words(page)[target]
    page.draw_line((r.x0, y), (r.x1, y), width=0.6)
    return [w["text"] for w in st.strikethroughs_in_pdf(ours(_reopen(doc)))]


# Tz stretches text sideways only: the band is set by the glyphs' height, not the span's size
@pytest.mark.parametrize("tz, height, struck", [(25, 0.36, True), (25, 0.0, False),
                                                (200, 0.30, True), (200, 0.82, False)])
def test_band_follows_the_height_of_stretched_text(tz, height, struck):
    doc = _content_page(f"BT /helv 12 Tf {tz} Tz 72 642 Td (alpha BRAVO charlie) Tj ET")
    assert _struck_with_line(doc, "BRAVO", 200 - 12 * height) == (["BRAVO"] if struck else [])


# mirrored left to right (letters stand above the baseline) and upside down (they hang below it)
@pytest.mark.parametrize("matrix, up", [("-12 0 0 12 400 642", 1), ("12 0 0 -12 72 642", -1)])
@pytest.mark.parametrize("height, struck", [(0.22, True), (0.0, False), (-0.1, False)])
def test_band_follows_mirrored_text(matrix, up, height, struck):
    doc = _content_page(f"BT /helv 1 Tf {matrix} Tm (alpha bravo charlie) Tj ET")
    assert _struck_with_line(doc, "bravo", 200 - up * 12 * height) == (["bravo"] if struck else [])


def test_em_of_a_font_shorter_than_one_em():
    # ZapfDingbats' ascender minus descender is 0.963 em; its word boxes are 1 em tall
    from pdf_strikethrough import native

    def struck_at(h):
        doc = Doc()
        page = doc.new_page()
        page.insert_text((72, 200), "alpha bravo charlie", fontname="zadb", fontsize=FS)
        w = page.get_text("words")[1]
        page.draw_line((w[0], 200 - FS * h), (w[2], 200 - FS * h), width=0.6)
        data = doc.tobytes()
        with _backend.open_source(data) as read:        # the word as detection reads it
            word = read[0].words()[1][4]
        return [r["text"] for r in st.strikethroughs_in_pdf(data)], word
    top = native.STRIKE_BAND_HI_LEVEL
    (inside, word), (above, _w) = struck_at(top - 0.03), struck_at(top + 0.012)
    assert inside == [word] and above == []


def test_combining_mark_does_not_set_the_em():
    # a math font's U+0338 slash, taller than the digits it crosses, is part of the word '66\u0338'
    from pdf_strikethrough.native import _word_baseline

    def char(c, x, size):
        return ({"c": c, "origin": (x, 200.0), "bbox": (x, 200 - size, x + 6, 200 + size / 4)},
                1.0, -0.25)
    base = _word_baseline([char("6", 72, 12), char("6", 78, 12), char("\u0338", 84, 20)],
                          80.0, 1.0, 0.0)
    assert base[1] == 200.0 and base[4] == pytest.approx(12)


def test_word_on_two_baselines_uses_the_box_band():
    # an equation's '=|', denominator and '|=' that the text layer joins into one word, struck
    # line by line: one strike through the main line, one through the denominator
    doc = Doc()
    page = doc.new_page()
    xs = [72]
    for text, y in (("=|", 200), ("14.67", 208), ("|=", 200)):
        xs.append(page.insert_text((xs[-1], y), text, fontsize=FS).x)
    page.draw_line((xs[0], 200 - 3.1), (xs[3], 200 - 3.1), width=0.6)
    page.draw_line((xs[1], 208 - 3.1), (xs[2], 208 - 3.1), width=0.6)
    (rec,) = st.strikethroughs_in_pdf(ours(_reopen(doc)))
    assert (rec["text"], rec["chars"], rec["partial"]) == ("=|14.67|=", "=|14.67|=", False)


def test_untrusted_origins_fall_back_to_the_box_band():
    from pdf_strikethrough.native import _through_text
    word = (0.0, 100.0, 50.0, 112.0, "word")          # a 12 pt box, baseline at its bottom
    low, high = 110.5, 103.0                           # 0.125 and 0.75 em over the baseline
    through = _through_text(word, (25.0, 112.0, 0.0, 1.0, 12.0))
    assert through(0, 50, low) and not through(0, 50, high) and not through(0, 50, 112.0)
    # no origins, a baseline off the box, an em the box does not fit: the box-share band
    for base in (None, (25.0, 130.0, 0.0, 1.0, 12.0), (25.0, 112.0, 0.0, 1.0, 30.0)):
        through = _through_text(word, base)
        assert not through(0, 50, low) and through(0, 50, high)


# ----------------------------------------------------------------------- rotated content

def _landscape_page():
    """pdflscape / ps2pdf auto-rotate: text drawn rotated, turned upright by /Rotate 90. A red
    strike through 'gone' (vertical in text space) and a short tick across 'keep'."""
    doc = Doc()
    page = doc.new_page(width=612, height=792)
    page.insert_text((300, 500), "keep gone here", fontsize=14, rotate=90)
    w = _words(page)
    g = w["gone"]
    x = (g.x0 + g.x1) / 2 + 1
    page.draw_line((x, g.y0), (x, g.y1), color=(1, 0, 0), width=1.2)
    k = w["keep"]
    y = (k.y0 + k.y1) / 2
    page.draw_line((k.x0 - 2, y), (k.x1 + 2, y), color=(0, 0, 1), width=0.8)
    page.set_rotation(90)
    return _reopen(doc)


def test_rotated_content_no_vector_false_positive():
    assert st.strikethroughs_in_pdf(ours(_landscape_page())) == []


# ----------------------------------------------------------------------- annotations

def test_annotation_gray_and_cmyk_colors_report_rgb():
    from pdf_strikethrough.native import _rgb
    assert _rgb((0.2,)) == (0.2, 0.2, 0.2)
    assert _rgb((0, 1, 1, 0)) == (1.0, 0.0, 0.0)
    assert _rgb(None) == (0.0, 0.0, 0.0)


def test_noview_annotation_is_skipped():
    doc = Doc()
    page = doc.new_page()
    page.insert_text((72, 200), "alpha bravo charlie", fontsize=FS)
    a = page.add_strikeout_annot(_words(page)["bravo"])
    a.set_flags(ANNOT_NO_VIEW)
    a.update()
    assert st.strikethroughs_in_pdf(ours(_reopen(doc)), method="annot") == []


# ----------------------------------------------------------------------- page routing

def _png(w, h, value=245):
    buf = io.BytesIO()
    Image.fromarray(np.full((h, w, 3), value, np.uint8)).save(buf, "PNG")
    return buf.getvalue()


@pytest.mark.parametrize("size", [(612, 792), (612, 1008), (792, 1224)])
def test_rotated_full_page_scan_routes_scanned(size):
    doc = Doc()
    page = doc.new_page(width=size[0], height=size[1])
    page.insert_image(page.rect, stream=_png(80, 100), keep_proportion=False)
    page.insert_text((72, 300), "ocr layer words", fontsize=14, render_mode=3)
    page.set_rotation(90)
    page = _reopen(doc)[0]
    assert detect._image_coverage(page) > 0.95
    assert st.classify_page_source(ours(page)) == "scanned"


def test_partial_scan_with_invisible_ocr_layer_routes_scanned():
    doc = Doc()
    page = doc.new_page(width=612, height=792)
    page.insert_image(Rect(40, 40, 572, 520), stream=_png(532, 480, 255))     # ~53%
    page.insert_text((140, 245), "scanned struck words", fontsize=14, render_mode=3)
    assert st.classify_page_source(ours(_reopen(doc)[0])) == "scanned"


def test_page_with_a_logo_and_visible_text_stays_native():
    doc = Doc()
    page = doc.new_page(width=612, height=792)
    page.insert_image(Rect(40, 40, 300, 300), stream=_png(100, 100))
    page.insert_text((72, 400), "visible body text", fontsize=12)
    assert st.classify_page_source(ours(_reopen(doc)[0])) == "native"


# ----------------------------------------------------------------------- markdown assembly

def _item(text, x0, rec=None):
    return (text, (x0, 0.10, x0 + 0.08, 0.12), rec)


def test_passage_stops_where_a_partial_strike_leaves_live_text():
    semi = {"final": True, "partial": True, "char_span": (0, 5), "chars": "semi-"}
    rate = {"final": True, "partial": False, "char_span": (0, 4), "chars": "rate"}
    items = [_item("semi-monthly", 0.10, semi), _item("rate", 0.20, rate)]
    assert [p["text"] for p in md.group_passages(items)] == ["semi-", "rate"]


def test_full_strikes_still_join_into_one_passage():
    full = {"final": True, "partial": False}
    items = [_item("the", 0.10, full), _item("old", 0.20, full), _item("rate", 0.30, full)]
    assert [p["text"] for p in md.group_passages(items)] == ["the old rate"]


def test_word_past_the_page_edge_keeps_its_column():
    left = [(f"l{i}", (0.05, 0.1 + i * 0.03, 0.40, 0.12 + i * 0.03), None) for i in range(6)]
    right = [(f"r{i}", (0.55, 0.1 + i * 0.03, 0.95, 0.12 + i * 0.03), None) for i in range(6)]
    edge = [("W", (0.99, 0.5, 1.02, 0.52), None)]                  # centered past 1.0
    text = md.page_clean_text(left + right + edge)
    assert "W" in text.split()


# ----------------------------------------------------------------------- review follow-ups

def test_compound_fill_path_is_judged_bar_by_bar():
    """One fill-only path holding two thin bars (outlined/Illustrator-style output) strikes the two
    words under them, not the live word between them that the union box would span."""
    doc = Doc()
    page = doc.new_page()
    page.insert_text((72, 200), "alpha bravo charlie", fontsize=FS)
    w = _words(page)
    y = page.rect.height - (w["alpha"].y0 + w["alpha"].y1) / 2            # PDF user space

    def bar(r):                          # five vertices, so a reader keeps line items, not a rect
        return (f"{r.x0:.2f} {y - 0.6:.2f} m {r.x1:.2f} {y - 0.6:.2f} l {r.x1 + 0.3:.2f} {y:.2f} l "
                f"{r.x1:.2f} {y + 0.6:.2f} l {r.x0:.2f} {y + 0.6:.2f} l h ")
    page.raw("q 1 0 0 rg " + bar(w["alpha"]) + bar(w["charlie"]) + "f Q")
    res = st.detect_pdf(ours(_reopen(doc)))
    assert [r["text"] for r in res["words"]] == ["alpha", "charlie"]
    assert res["clean_text"] == "bravo"


def test_proportionate_strike_on_display_text_counts():
    doc = Doc()
    page = doc.new_page()
    page.insert_text((40, 300), "Repealed", fontsize=72)
    r = Rect(page.get_text("words")[0][:4])
    page.draw_line((r.x0, (r.y0 + r.y1) / 2), (r.x1, (r.y0 + r.y1) / 2), width=4.3)
    assert [w["chars"] for w in st.strikethroughs_in_pdf(ours(_reopen(doc)))] == ["Repealed"]


def test_character_index_splits_words_where_pymupdf_does():
    from pdf_strikethrough.native import _WORD_DELIMITERS
    assert {" ", "\u00a0", "\u202e"} <= _WORD_DELIMITERS
    assert not {"\u202f", "\u2009"} & _WORD_DELIMITERS                     # no split there
