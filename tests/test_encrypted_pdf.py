"""A PDF locked by an owner password only (its user password empty) reads as it shows, whatever
its cipher: its hidden layer stays hidden and its strike is found. The files in tests/data were
written by PyMuPDF (an owner password, printing allowed): one page, 'keep struck words' with a
line through 'struck', and a layer that is off holding 'secret layer words' with a line through
'layer'. A file that needs a password to open is refused (test_smoke.py)."""
import pathlib

import pytest

import pdf_strikethrough as st
from pdf_strikethrough import _backend

DATA = pathlib.Path(__file__).parent / "data"


@pytest.mark.parametrize("cipher", ["rc4-128", "aes-128", "aes-256"])
def test_an_owner_locked_pdf_reads_as_it_shows(cipher):
    res = st.detect_pdf(DATA / f"owner-locked-{cipher}.pdf")
    assert [r["text"] for r in res["words"] if r["final"]] == ["struck"]
    assert res["clean_text"] == "keep words"
    assert res["warnings"] == []


@pytest.mark.parametrize("cipher", ["rc4-128", "aes-128", "aes-256"])
def test_an_owner_locked_pdf_is_not_a_repaired_one(cipher):
    with st.open_pdf(DATA / f"owner-locked-{cipher}.pdf") as doc:
        assert len(doc) == 1 and not _backend.doc(doc).is_repaired
        assert [r["text"] for r in st.native_page_strikes(doc[0], 0)] == ["struck"]
