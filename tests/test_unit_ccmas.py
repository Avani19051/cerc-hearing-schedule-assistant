"""Unit tests for hearing_scheduler.ccmas: fetch retries, date parsing, payload parsing, issue -> flag."""
from datetime import date
from types import SimpleNamespace as NS

import pytest
import requests
from hypothesis import given, settings, strategies as st

from hearing_scheduler import ccmas
from hearing_scheduler.ccmas import CCMASClient, issues_to_flags, parse_ccmas_date, parse_hearings
from hearing_scheduler.models import ParseIssue

D = "Mon Jan 04 00:00:00 IST 2027"


# ---------------------------------------------------------------- fetch
class FakeSession:
    """Returns / raises the scripted items in order and records every call."""

    def __init__(self, *script):
        self.script, self.calls = list(script), []

    def get(self, url, timeout=None):
        self.calls.append((url, timeout))
        item = self.script.pop(0)
        if isinstance(item, Exception):
            raise item
        return item


def resp(status, body=None):
    def _json():
        if isinstance(body, Exception):
            raise body
        return body
    return NS(status_code=status, json=_json)


@pytest.fixture
def sleeps(monkeypatch):
    rec = []
    monkeypatch.setattr(ccmas.time, "sleep", lambda s: rec.append(s))
    return rec


def test_fetch_success_first_try_builds_url_and_passes_timeout(sleeps):
    s = FakeSession(resp(200, {"ok": 1}))
    c = CCMASClient("http://ccmas.local/api/", timeout=3.5, session=s)
    assert c.fetch("Tentative", 1, 2027) == {"ok": 1}
    assert s.calls == [("http://ccmas.local/api/Tentative/1/2027", 3.5)]   # trailing slash stripped
    assert sleeps == []


def test_fetch_retries_5xx_then_succeeds_with_backoff(sleeps):
    s = FakeSession(resp(503), resp(500), resp(200, {"days": []}))
    c = CCMASClient("http://x", retries=3, backoff=2.0, session=s)
    assert c.fetch("T", 2, 2027) == {"days": []}
    assert len(s.calls) == 3 and sleeps == [2.0, 4.0]


def test_fetch_retries_connection_errors_and_timeouts(sleeps):
    s = FakeSession(requests.ConnectionError("refused"), requests.Timeout("slow"), resp(200, {"a": 1}))
    assert CCMASClient("http://x", retries=3, session=s).fetch("T", 1, 2027) == {"a": 1}
    assert len(sleeps) == 2


def test_fetch_4xx_fails_fast_without_retry(sleeps):
    s = FakeSession(resp(404), resp(200, {}))
    with pytest.raises(RuntimeError, match="404"):
        CCMASClient("http://x", retries=5, session=s).fetch("T", 1, 2027)
    assert len(s.calls) == 1 and sleeps == []


@pytest.mark.parametrize("code", [400, 401, 403, 499])
def test_fetch_every_4xx_is_not_retried(sleeps, code):
    s = FakeSession(resp(code))
    with pytest.raises(RuntimeError, match=str(code)):
        CCMASClient("http://x", session=s).fetch("T", 1, 2027)


def test_fetch_gives_up_after_all_retries_with_last_error(sleeps):
    s = FakeSession(resp(502), requests.Timeout("t"), resp(503))
    with pytest.raises(RuntimeError, match=r"unreachable after 3 tries: CCMAS returned 503"):
        CCMASClient("http://x", retries=3, session=s).fetch("T", 1, 2027)
    assert len(s.calls) == 3


def test_fetch_all_timeouts_reports_timeout(sleeps):
    s = FakeSession(*[requests.Timeout("read timed out")] * 2)
    with pytest.raises(RuntimeError, match="read timed out"):
        CCMASClient("http://x", retries=2, session=s).fetch("T", 1, 2027)


def test_fetch_zero_retries_never_calls(sleeps):
    s = FakeSession()
    with pytest.raises(RuntimeError, match="after 0 tries: None"):
        CCMASClient("http://x", retries=0, session=s).fetch("T", 1, 2027)
    assert s.calls == []


def test_fetch_other_request_errors_propagate(sleeps):
    s = FakeSession(requests.exceptions.InvalidURL("bad"))
    with pytest.raises(requests.exceptions.InvalidURL):
        CCMASClient("http://x", session=s).fetch("T", 1, 2027)


def test_fetch_non_json_200_propagates(sleeps):
    s = FakeSession(resp(200, ValueError("not json")))
    with pytest.raises(ValueError):
        CCMASClient("http://x", session=s).fetch("T", 1, 2027)


def test_client_defaults_create_a_session():
    c = CCMASClient("http://x")
    assert isinstance(c.session, requests.Session) and c.retries == 3 and c.timeout == 10.0


def test_fetch_does_not_sleep_after_final_attempt(sleeps):
    s = FakeSession(resp(500), resp(500), resp(500))
    with pytest.raises(RuntimeError):
        CCMASClient("http://x", retries=3, backoff=1.5, session=s).fetch("T", 1, 2027)
    assert len(sleeps) == 2


# ---------------------------------------------------------------- parse_ccmas_date
@pytest.mark.parametrize("raw,expected", [
    ("Mon Aug 04 00:00:00 IST 2025", date(2025, 8, 4)),
    ("Thu Jan 14 10:30:00 UTC 2027", date(2027, 1, 14)),
    ("Mon Jan 04 00:00:00 2027", date(2027, 1, 4)),          # no timezone word
    ("  Mon   Jan 04 00:00:00 IST 2027  ", date(2027, 1, 4)),  # extra whitespace
])
def test_parse_ccmas_date_ok(raw, expected):
    assert parse_ccmas_date(raw) == expected


@pytest.mark.parametrize("raw", ["", "2027-01-28", "Mon Jan 04", "Mon Foo 04 00:00:00 IST 2027",
                                 "Mon Feb 30 00:00:00 IST 2027", "सोम जन 04 00:00:00 IST 2027"])
def test_parse_ccmas_date_rejects_bad(raw):
    with pytest.raises(ValueError):
        parse_ccmas_date(raw)


@settings(max_examples=60, deadline=None)
@given(st.dates(min_value=date(1990, 1, 1), max_value=date(2099, 12, 31)))
def test_parse_ccmas_date_roundtrip(d):
    assert parse_ccmas_date(d.strftime("%a %b %d 00:00:00 IST %Y")) == d


# ---------------------------------------------------------------- parse_hearings
def day(raw=D, pets=None, sub="auto", beans=None):
    pets = pets if pets is not None else [{"petitionNumber": "1/MP/2027", "petitionTypeCode": "MP"}]
    d = {"tentativeHearingDate": raw, "petitionNumberBeanList": pets}
    if sub == "auto":
        d["petitionSubTotal"] = len(pets)
    elif sub is not None:
        d["petitionSubTotal"] = sub
    if beans is not None:
        d["hearingDateBeanList"] = beans
    return d


@pytest.mark.parametrize("payload", [None, {}, {"other": 1}])
def test_parse_hearings_missing_list(payload):
    h, issues, rep = parse_hearings(payload)
    assert h == [] and rep == {} and issues[0].problem == "no hearingMonthWiseBeanList in response"


def test_parse_hearings_missing_list_raw_is_truncated():
    _, issues, _ = parse_hearings({"x": "y" * 1000})
    assert len(issues[0].raw) == 200


def test_parse_hearings_empty_list():
    assert parse_hearings({"hearingMonthWiseBeanList": []}) == ([], [], {})


def test_parse_hearings_clean_day():
    h, issues, rep = parse_hearings({"hearingMonthWiseBeanList": [day()]})
    assert [(x.hearing_date, x.petition_number, x.petition_type) for x in h] == [(date(2027, 1, 4), "1/MP/2027", "MP")]
    assert issues == [] and rep == {"2027-01-04": 1}


def test_parse_hearings_normalises_whitespace_and_case():
    h, issues, _ = parse_hearings({"hearingMonthWiseBeanList": [
        day(pets=[{"petitionNumber": "  2/tp/2027 ", "petitionTypeCode": " tp "}])]})
    assert h[0].petition_number == "2/tp/2027" and h[0].petition_type == "TP" and issues == []


def test_parse_hearings_unreadable_and_empty_date():
    h, issues, rep = parse_hearings({"hearingMonthWiseBeanList": [
        day(raw="2027-01-28", pets=[{"petitionNumber": "1/MP/2027"}, {"petitionNumber": "2/MP/2027"}]),
        {"petitionNumberBeanList": None}]})
    assert h == [] and rep == {}
    assert issues[0].raw == "2027-01-28" and "2 petition(s) not placed" in issues[0].problem
    assert issues[1].raw == "<empty>" and "0 petition(s)" in issues[1].problem


def test_parse_hearings_petition_without_number_and_unknown_type():
    h, issues, _ = parse_hearings({"hearingMonthWiseBeanList": [day(pets=[
        {"petitionNumber": "", "petitionTypeCode": "MP"},
        {"petitionNumber": None},
        {"petitionNumber": "3/XX/2027", "petitionTypeCode": "XX"},
        {"petitionNumber": "4/MP/2027"},                      # missing type code
    ], sub=2)]})
    probs = [i.problem for i in issues]
    assert sum("petition with no number" in p for p in probs) == 2
    assert "2027-01-04: unknown petition type 'XX'" in probs
    assert "2027-01-04: unknown petition type '-'" in probs
    assert [x.petition_type for x in h] == ["UNKNOWN", "UNKNOWN"]


def test_parse_hearings_subtotal_fallback_from_beans():
    _, issues, rep = parse_hearings({"hearingMonthWiseBeanList": [
        day(sub=None, beans=[{"petitionCount": 1}, {"petitionTypeCode": "TP"}])]})
    assert rep == {"2027-01-04": 1} and issues == []


def test_parse_hearings_subtotal_missing_and_no_beans_is_zero_and_mismatch():
    _, issues, rep = parse_hearings({"hearingMonthWiseBeanList": [day(sub=None)]})
    assert rep == {"2027-01-04": 0}
    assert issues[0].problem == "CCMAS total says 0, parsed 1"


def test_parse_hearings_subtotal_mismatch_and_numeric_string():
    _, issues, rep = parse_hearings({"hearingMonthWiseBeanList": [day(sub="3")]})
    assert rep == {"2027-01-04": 3} and issues[0].problem == "CCMAS total says 3, parsed 1"


def test_parse_hearings_duplicate_on_same_day():
    p = {"petitionNumber": "1/MP/2027", "petitionTypeCode": "MP"}
    h, issues, _ = parse_hearings({"hearingMonthWiseBeanList": [day(pets=[p, dict(p), dict(p)])]})
    assert len(h) == 3
    assert any(i.problem == "2027-01-04: listed 3 times on the same day" for i in issues)


def test_parse_hearings_same_petition_two_days_is_not_duplicate():
    p = [{"petitionNumber": "1/MP/2027", "petitionTypeCode": "MP"}]
    _, issues, _ = parse_hearings({"hearingMonthWiseBeanList": [day(pets=p), day(raw="Tue Jan 05 00:00:00 IST 2027", pets=p)]})
    assert issues == []


def test_parse_hearings_unicode_and_long_numbers_survive():
    long = "9" * 5000 + "/MP/2027"
    h, issues, _ = parse_hearings({"hearingMonthWiseBeanList": [day(pets=[
        {"petitionNumber": "१०१/MP/२०२७", "petitionTypeCode": "MP"}, {"petitionNumber": long, "petitionTypeCode": "MP"}])]})
    assert [x.petition_number for x in h] == ["१०१/MP/२०२७", long] and issues == []


def test_parse_hearings_bad_subtotal_becomes_issue():
    h, issues, _ = parse_hearings({"hearingMonthWiseBeanList": [day(sub="n/a")]})
    assert len(h) == 1 and issues


def test_parse_hearings_numeric_petition_number_does_not_crash():
    h, issues, _ = parse_hearings({"hearingMonthWiseBeanList": [day(pets=[{"petitionNumber": 101,
                                                                           "petitionTypeCode": "MP"}])]})
    assert len(h) + len(issues) >= 1


def test_parse_hearings_same_date_split_over_two_entries():
    a = day(pets=[{"petitionNumber": "1/MP/2027", "petitionTypeCode": "MP"}])
    b = day(pets=[{"petitionNumber": "2/MP/2027", "petitionTypeCode": "MP"}])
    _, issues, rep = parse_hearings({"hearingMonthWiseBeanList": [a, b]})
    assert issues == [] and rep == {"2027-01-04": 2}


# ---------------------------------------------------------------- issues_to_flags
def test_issues_to_flags_empty():
    assert issues_to_flags([]) == []


def test_issues_to_flags_each_kind_gets_its_action():
    flags = issues_to_flags([
        ParseIssue(raw="Bad Date", problem="unreadable date; 1 petition(s) not placed"),
        ParseIssue(raw="3/XX/2027", problem="2027-01-04: unknown petition type 'XX'"),
        ParseIssue(raw="1/MP/2027", problem="2027-01-14: listed 2 times on the same day"),
        ParseIssue(raw="2027-01-07", problem="CCMAS total says 3, parsed 2"),
        ParseIssue(raw="{}", problem="no hearingMonthWiseBeanList in response"),
    ])
    assert [f.kind for f in flags] == ["data_quality"] * 5 and all(f.found_by == "rule" for f in flags)
    assert "'Bad Date'" in flags[0].human_action and flags[0].hearing_date is None and flags[0].petition_number is None
    assert flags[1].human_action == "Set the correct petition type for 3/XX/2027 in CCMAS."
    assert flags[1].hearing_date == date(2027, 1, 4) and flags[1].detail == "Unknown petition type 'XX'"
    assert flags[1].petition_number == "3/XX/2027"
    assert "remove the duplicate" in flags[2].human_action and flags[2].detail == "Listed 2 times on the same day"
    assert flags[3].hearing_date == date(2027, 1, 7) and "cause list" in flags[3].human_action
    assert flags[3].petition_number is None and flags[3].detail == "CCMAS total says 3, parsed 2"
    assert flags[4].human_action == "Check this record in CCMAS."


def test_issues_to_flags_from_wrong_format_date_uses_raw_date():
    f = issues_to_flags([ParseIssue(raw="2027-01-28", problem="unreadable date; 1 petition(s) not placed")])[0]
    assert f.hearing_date == date(2027, 1, 28) and f.detail.startswith("Unreadable date")


def test_issues_to_flags_impossible_iso_date_does_not_crash():
    flags = issues_to_flags([ParseIssue(raw="2027-02-30", problem="unreadable date; 1 petition(s) not placed")])
    assert len(flags) == 1


def test_issues_to_flags_empty_problem_text():
    f = issues_to_flags([ParseIssue(raw="", problem="")])[0]
    assert f.detail == "" and f.human_action == "Check this record in CCMAS."
