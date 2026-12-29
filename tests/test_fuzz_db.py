"""Fuzz the storage layer (in-memory SQLite)."""
import time
from datetime import date

import pytest
from hypothesis import given
from hypothesis import strategies as st

from hearing_scheduler import db
from hearing_scheduler.models import Flag, Hearing, Petition
from tests._fuzz_util import FUZZ_SMALL


def eng():
    return db.get_engine("sqlite://")


@FUZZ_SMALL
@given(st.text(max_size=2000), st.text(min_size=1, max_size=300))
def test_unicode_and_long_strings_round_trip(detail, num):
    e = eng()
    db.save_flags(e, [Flag(kind="data_quality", found_by="rule", detail=detail, human_action="Check " + detail[:5],
                           petition_number=num)])
    [row] = db.open_flags(e)
    assert row["detail"] == detail and row["petition_number"] == num


def test_very_long_and_rtl_strings():
    e = eng()
    big = "x" * 1_000_000 + "🙂עברית\u202e"
    db.save_flags(e, [Flag(kind="data_quality", found_by="rule", detail=big, human_action="y",
                           petition_number="'; DROP TABLE flags; --")])
    [row] = db.open_flags(e)
    assert row["detail"] == big and row["petition_number"].startswith("';")


def test_fifty_thousand_flags_is_quick():
    e = eng()
    fl = [Flag(kind="heavy_day", found_by="rule", severity="info", hearing_date=date(2027, 1, 1 + i % 28),
               detail=f"d{i}", human_action="a") for i in range(50_000)]
    t = time.time()
    db.save_flags(e, fl)
    rows = db.open_flags(e)
    assert len(rows) == 50_000 and time.time() - t < 10     # measured ~0.7 s


def test_mark_flag_closes_and_rejects_bad_status():
    e = eng()
    db.save_flags(e, [Flag(kind="data_quality", found_by="rule", detail="d", human_action="a")])
    [row] = db.open_flags(e)
    with pytest.raises(ValueError):
        db.mark_flag(e, row["id"], "deleted", "me")
    db.mark_flag(e, row["id"], "done", "Asha")
    assert db.open_flags(e) == []


def test_save_month_unicode():
    e = eng()
    db.save_month(e, [Petition(petition_number="१०१/MP/२०२६", subject="🙂")],
                  [Hearing(hearing_date=date(2027, 1, 4), petition_number="१०१/MP/२०२६")])


# ------------------------------------------------------------------ confirmed bugs
def test_fixed_mark_flag_missing_id_is_silent():
    with pytest.raises(Exception):
        db.mark_flag(eng(), 999_999, "done", "Asha")


def test_fixed_mark_flag_empty_name_accepted():
    e = eng()
    db.save_flags(e, [Flag(kind="data_quality", found_by="rule", detail="d", human_action="a")])
    with pytest.raises(ValueError):
        db.mark_flag(e, db.open_flags(e)[0]["id"], "done", "   ")


def test_fixed_save_month_duplicate_petitions():
    db.save_month(eng(), [Petition(petition_number="1/MP/2026"), Petition(petition_number="1/MP/2026")], [])
