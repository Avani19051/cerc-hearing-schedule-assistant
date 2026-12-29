"""Fuzz parse_hearings / issues_to_flags. Contract: never raise; bad records become ParseIssues."""
from collections import Counter
from datetime import date

import pytest
from hypothesis import given
from hypothesis import strategies as st

from hearing_scheduler.ccmas import issues_to_flags, parse_hearings
from hearing_scheduler.models import ParseIssue
from tests._fuzz_util import FUZZ, TYPES, ccmas_date, dates_2027, junk_dates, pnums

D = "Mon Jan 04 00:00:00 IST 2027"


def day(**kw):
    return {"hearingMonthWiseBeanList": [{"tentativeHearingDate": D, **kw}]}


# ------------------------------------------------------------------ invariants that hold
@pytest.mark.parametrize("payload", [None, {}, [], {"hearingMonthWiseBeanList": None}, {"other": 1}])
def test_empty_payloads_give_one_issue(payload):
    h, issues, rep = parse_hearings(payload)
    assert h == [] and rep == {} and len(issues) == 1


record = st.fixed_dictionaries({}, optional={
    "petitionNumber": st.one_of(pnums, st.just(""), st.just("  "), st.text(max_size=30), st.none()),
    "petitionTypeCode": st.one_of(st.sampled_from(TYPES + ["", "mp", " tp ", "XX", "🙂"]), st.none()),
})
good_day = st.fixed_dictionaries(
    {"tentativeHearingDate": st.one_of(dates_2027.map(ccmas_date), junk_dates)},
    optional={"petitionNumberBeanList": st.one_of(st.none(), st.lists(record, max_size=8)),
              "petitionSubTotal": st.one_of(st.none(), st.integers(-10**12, 10**12)),
              "hearingDateBeanList": st.lists(st.fixed_dictionaries({}, optional={"petitionCount": st.integers(0, 50)}),
                                              max_size=3)})


@FUZZ
@given(st.lists(good_day, max_size=12))
def test_well_typed_payload_never_raises_and_conserves_records(days):
    """With well-typed fields (strings / ints / None), nothing is lost: every record is a Hearing or an issue."""
    h, issues, rep = parse_hearings({"hearingMonthWiseBeanList": days})
    assert all(isinstance(i, ParseIssue) for i in issues)
    placed = Counter(x.hearing_date for x in h)
    for dd in days:
        recs = dd.get("petitionNumberBeanList") or []
        try:
            parts = dd["tentativeHearingDate"].split()
            from datetime import datetime
            d = datetime.strptime(" ".join(parts[:4]) + " " + parts[-1], "%a %b %d %H:%M:%S %Y").date()
        except Exception:
            continue
        assert d.isoformat() in rep
    total_records = sum(len(dd.get("petitionNumberBeanList") or []) for dd in days)
    no_number = sum(1 for i in issues if "no number" in i.problem)
    unplaced = sum(int(i.problem.split("; ")[1].split()[0]) for i in issues if "unreadable date" in i.problem)
    assert len(h) + no_number + unplaced == total_records
    # every hearing date comes from a date string actually in the payload
    in_payload = {dd["tentativeHearingDate"] for dd in days}
    assert all(ccmas_date(x) in in_payload for x in placed)
    flags = issues_to_flags(issues)          # junk dates here have no digits, so this path is safe
    assert all(f.human_action for f in flags)


@FUZZ
@given(st.lists(st.tuples(dates_2027, pnums), max_size=60))
def test_clean_month_round_trips(rows):
    by_day = {}
    for d, n in rows:
        by_day.setdefault(d, []).append({"petitionNumber": n, "petitionTypeCode": n.split("/")[1]})
    payload = {"hearingMonthWiseBeanList": [
        {"tentativeHearingDate": ccmas_date(d), "petitionNumberBeanList": ps, "petitionSubTotal": len(ps)}
        for d, ps in by_day.items()]}
    h, issues, rep = parse_hearings(payload)
    assert sorted((x.hearing_date, x.petition_number) for x in h) == sorted(rows)
    dup = Counter(rows)
    assert all("listed" in i.problem for i in issues) and len(issues) == sum(1 for c in dup.values() if c > 1)


def test_ten_thousand_days_and_unicode_numbers():
    nums = ["१०१/MP/२०२६", "🙂/TP/2026", "‏١٠١/RP/٢٠٢٦‏", "x" * 5000]
    start = date(2000, 1, 1).toordinal()
    days = [{"tentativeHearingDate": ccmas_date(date.fromordinal(start + i)), "petitionSubTotal": 4,
             "petitionNumberBeanList": [{"petitionNumber": n, "petitionTypeCode": "MP"} for n in nums]}
            for i in range(10_000)]
    h, issues, _ = parse_hearings({"hearingMonthWiseBeanList": days})
    assert len(h) == 40_000 and issues == []


def test_feb_29_leap_and_non_leap():
    assert parse_hearings(day(tentativeHearingDate="Tue Feb 29 00:00:00 IST 2028"))[0] == []
    h, issues, _ = parse_hearings(day(tentativeHearingDate="Sat Feb 29 00:00:00 IST 2025",
                                      petitionNumberBeanList=[{"petitionNumber": "1/MP/2026", "petitionTypeCode": "MP"}]))
    assert h == [] and "unreadable date; 1 petition(s)" in issues[0].problem


# ------------------------------------------------------------------ confirmed bugs (crashes)
CRASHES = [
    ("list_payload", [{"x": 1}]),
    ("days_is_dict", {"hearingMonthWiseBeanList": {"a": 1}}),
    ("days_is_str", {"hearingMonthWiseBeanList": "abc"}),
    ("days_is_int", {"hearingMonthWiseBeanList": 5}),
    ("day_is_null", {"hearingMonthWiseBeanList": [None]}),
    ("date_is_number", {"hearingMonthWiseBeanList": [{"tentativeHearingDate": 20270104}]}),
    ("bean_list_is_int", day(petitionNumberBeanList=5)),
    ("bean_list_is_int_bad_date", {"hearingMonthWiseBeanList": [{"tentativeHearingDate": "x",
                                                                 "petitionNumberBeanList": 5}]}),
    ("record_is_string", day(petitionNumberBeanList=["1/MP/2026"])),
    ("petition_number_is_int", day(petitionNumberBeanList=[{"petitionNumber": 101, "petitionTypeCode": "MP"}])),
    ("type_code_is_int", day(petitionNumberBeanList=[{"petitionNumber": "1/MP/2026", "petitionTypeCode": 7}])),
    ("subtotal_is_text", day(petitionSubTotal="abc")),
    ("subtotal_is_inf", day(petitionSubTotal=float("inf"))),
    ("petition_count_null", day(hearingDateBeanList=[{"petitionCount": None}])),
    ("petition_count_str", day(hearingDateBeanList=[{"petitionCount": "2"}])),
]


@pytest.mark.parametrize("name,payload", CRASHES, ids=[c[0] for c in CRASHES])
def test_fixed_parse_hearings_crashes_on_wrong_types(name, payload):
    parse_hearings(payload)


json_values = st.recursive(st.none() | st.booleans() | st.integers() | st.floats() | st.text(max_size=20),
                           lambda c: st.lists(c, max_size=4) | st.dictionaries(st.text(max_size=8), c, max_size=4),
                           max_leaves=20)


@FUZZ
@given(st.dictionaries(st.sampled_from(["tentativeHearingDate", "petitionNumberBeanList", "petitionSubTotal",
                                        "hearingDateBeanList"]), json_values).map(
    lambda d: {"hearingMonthWiseBeanList": [d]}))
def test_fixed_parse_hearings_arbitrary_json(payload):
    parse_hearings(payload)


@pytest.mark.parametrize("raw", ["2027-02-30", "2027-13-01", "2027-00-10"])
def test_fixed_iso_shaped_bad_date_crashes_issues_to_flags(raw):
    _, issues, _ = parse_hearings({"hearingMonthWiseBeanList": [{"tentativeHearingDate": raw}]})
    issues_to_flags(issues)       # also crashes pipeline.run(payload=...) for one bad day


# ------------------------------------------------------------------ confirmed bugs (wrong output)
def test_fixed_same_date_in_two_day_records_false_total_issue():
    rec = lambda n: {"tentativeHearingDate": D, "petitionSubTotal": 1,
                     "petitionNumberBeanList": [{"petitionNumber": n, "petitionTypeCode": "MP"}]}
    _, issues, _ = parse_hearings({"hearingMonthWiseBeanList": [rec("1/MP/2026"), rec("2/MP/2026")]})
    assert not any("total says" in i.problem for i in issues)


def test_fixed_wrong_weekday_accepted():
    _, issues, _ = parse_hearings(day(tentativeHearingDate="Fri Jan 04 00:00:00 IST 2027", petitionSubTotal=0))
    assert issues


def test_fixed_flag_petition_number_from_date_or_dict():
    p = {"hearingMonthWiseBeanList": [
        {"tentativeHearingDate": "04/01/2027", "petitionNumberBeanList": [{"petitionNumber": "1/MP/2026"}]},
        {"tentativeHearingDate": D, "petitionSubTotal": 1,
         "petitionNumberBeanList": [{"petitionNumber": "", "petitionTypeCode": "MP/TP"}]}]}
    nums = [f.petition_number for f in issues_to_flags(parse_hearings(p)[1])]
    assert "04/01/2027" not in nums and not any(n and n.startswith("{") for n in nums)
