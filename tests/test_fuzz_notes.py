"""Fuzz RegexExtractor.extract and the listing-vs-order checks."""
import time
from datetime import date

import pytest
from hypothesis import given
from hypothesis import strategies as st

from hearing_scheduler.checks import CheckSettings, listing_vs_order
from hearing_scheduler.llm import RegexExtractor
from hearing_scheduler.models import Hearing, NoteExtraction, Petition
from tests._fuzz_util import FUZZ, NOTE_BITS

R = RegexExtractor()

phrases = st.sampled_from(NOTE_BITS + [
    "not before 31.02.2027", "after 0 weeks", "after -3 weeks", "not before 00.00.0000", "not before 29.02.2027",
    "List after ४ weeks", "not before ३१.१२.२०२७", "अगली सुनवाई के लिए सूचीबद्ध करें", "at the request of the petitioner",
    "respondents sought time", "sine die", "on priority", "<script>alert(1)</script>", "'; DROP TABLE flags; --"])
mixed = st.lists(st.one_of(phrases, st.text(max_size=40)), max_size=8).map(" ".join)


@FUZZ
@given(st.one_of(st.none(), st.text(), mixed))
def test_extract_never_raises_and_output_is_sane(note):
    ex = R.extract(note)
    assert isinstance(ex, NoteExtraction)
    assert ex.not_before is None or isinstance(ex.not_before, date)
    assert ex.after_weeks is None or ex.after_weeks >= 0
    if not (note or "").strip():
        assert ex.action == "unknown" and ex.needs_human
    if ex.action == "unknown":
        assert ex.needs_human


@FUZZ
@given(st.integers(1, 31), st.integers(1, 12), st.integers(1, 9999))
def test_not_before_is_valid_date_or_none(dd, mm, yyyy):
    ex = R.extract(f"List not before {dd:02d}.{mm:02d}.{yyyy:04d}.")
    if ex.not_before is not None:
        assert ex.not_before == date(yyyy, mm, dd)


def test_one_megabyte_note_is_fast():
    t = time.time()
    ex = R.extract("Heard at length; parties made submissions. " * 25_000 + "List after 3 weeks.")
    assert time.time() - t < 2 and ex.after_weeks == 3


@FUZZ
@given(st.integers(0, 52), st.dates(date(2000, 1, 1), date(2100, 1, 1)), st.dates(date(2000, 1, 1), date(2100, 1, 1)))
def test_checks_with_reasonable_weeks_never_raise(weeks, last, listed):
    n = "1/MP/2026"
    ex = R.extract(f"List after {weeks} weeks.")
    flags = listing_vs_order([Hearing(hearing_date=listed, petition_number=n)],
                             {n: Petition(petition_number=n, last_hearing=last)}, {n: ex}, date(2027, 1, 4),
                             CheckSettings())
    assert all(f.human_action for f in flags)


# ------------------------------------------------------------------ confirmed bugs
def test_fixed_huge_after_weeks_overflows():
    n = "1/MP/2026"
    ex = R.extract("List after 999999 weeks.")
    listing_vs_order([Hearing(hearing_date=date(2027, 1, 5), petition_number=n)],
                     {n: Petition(petition_number=n, last_hearing=date(2026, 12, 1))}, {n: ex}, date(2027, 1, 4),
                     CheckSettings())


@pytest.mark.parametrize("note", ["List not before 31.02.2027.", "List not before 29.02.2027.", "List not before 12.31.2027."])
def test_fixed_impossible_not_before_is_silent(note):
    ex = R.extract(note)
    assert ex.not_before is None and ex.needs_human


@pytest.mark.parametrize("note", ["List not before 20 January 2027.", "List not before 20.01.27."])
def test_fixed_not_before_in_other_formats_is_silent(note):
    ex = R.extract(note)
    assert ex.not_before == date(2027, 1, 20) or ex.needs_human


def test_fixed_not_disposed_read_as_disposed():
    assert R.extract("The matter is not disposed. List after 2 weeks.").action != "dispose"


def test_fixed_word_numbers_missing():
    ex = R.extract("Adjourned. List after ten weeks.")
    assert ex.after_weeks == 10 or ex.needs_human
