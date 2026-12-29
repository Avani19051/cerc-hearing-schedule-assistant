"""Fuzz qa.ground, ScheduleAgent (fake tool-calling client) and OfflineQA."""
import json
from datetime import date

import pytest
from hypothesis import given
from hypothesis import strategies as st

from hearing_scheduler.pipeline import run
from hearing_scheduler.qa import PNUM, Answer, OfflineQA, ScheduleAgent, ground
from tests._fuzz_util import FUZZ, fake_agent_client, final, tool_call

R = run(prefer_llm=False, use_embeddings=False, briefs=False)
DATA = R.qa.data
KNOWN = set(DATA.petitions)
LISTED = {h.hearing_date for h in DATA.hearings}
FAKE_NUM, FAKE_DAY = "888/QQ/2099", date(2099, 9, 9)


def agent(script, **kw):
    return ScheduleAgent(DATA, client=fake_agent_client(script), today=date(2027, 1, 4), **kw)


# ------------------------------------------------------------------ invariants that hold
@FUZZ
@given(st.lists(st.builds(lambda n, t, y: f"{n}/{t}/{y}", st.integers(1, 9999),
                          st.text("ABCDEFGHIJKLMNOPQRSTUVWXYZ", min_size=2, max_size=7), st.integers(1000, 9999)),
                min_size=1, max_size=4), st.text(max_size=80))
def test_ground_catches_unseen_numbers_in_text_and_list(nums, filler):
    seen = {"101/TP/2026"}
    nums = [n for n in nums if n not in seen]
    if not nums:
        return
    a = ground(Answer(answer=f"{filler} {' '.join(nums)}", petition_numbers=nums[:1]), seen, set())
    assert not a.grounded and all(n not in a.petition_numbers for n in nums)


@FUZZ
@given(st.lists(st.dates(), max_size=4))
def test_ground_drops_unseen_listed_dates(ds):
    a = ground(Answer(answer="x", dates=ds), set(), {date(2027, 1, 11)})
    assert a.grounded == all(d == date(2027, 1, 11) for d in ds)
    assert set(a.dates) <= {date(2027, 1, 11)}


tool_names = st.sampled_from(["find_petition", "hearings_on", "count_hearings", "search_subject", "open_flags",
                              "search_orders", "rm_rf", "", "__init__", "tool_map"])
bad_args = st.one_of(st.text(max_size=40), st.sampled_from(["{bad", "null", "[1,2]", "{}", '{"x":1}', '"str"', "1e999",
                                                           '{"day":"2027-02-30"}', '{"day":"31-01-2027"}',
                                                           '{"petition_type": 5}', '{"query": ""}', '{"k": -1}']))


@FUZZ
@given(st.lists(st.lists(st.tuples(tool_names, bad_args), min_size=1, max_size=3), max_size=4))
def test_agent_survives_garbage_tool_calls_and_catches_invented(steps):
    script = [[tool_call(n, a, id=f"c{i}") for i, (n, a) in enumerate(s)] for s in steps]
    script.append(final(f"{FAKE_NUM} is listed on {FAKE_DAY}.", [FAKE_NUM], [FAKE_DAY]))
    a = agent(script).ask("When is it listed?")
    assert isinstance(a, Answer)
    if not any("LLM failed" in t for t in a.tools_used):   # (fallback answers are tested below)
        assert not a.grounded and FAKE_NUM not in a.petition_numbers and FAKE_DAY not in a.dates


def test_agent_infinite_tool_loop_stops():
    a = agent([[tool_call("open_flags", "{}")]] * 100, max_steps=5).ask("q")
    assert not a.grounded and "could not finish" in a.answer


def test_agent_real_lookup_is_grounded():
    a = agent([[tool_call("find_petition", '{"petition_number":"106/TT/2026"}')],
               final("106/TT/2026 is listed on 2027-01-15.", ["106/TT/2026"], [date(2027, 1, 15)])]).ask("q")
    assert a.grounded


offline_q = st.one_of(st.text(alphabet=st.characters(blacklist_categories=("Nd", "Cs")), max_size=60),
                      st.sampled_from(["", "???", "how many XX", "how many TP", "flags?", "106/TT/2026",
                                       "999/MP/2026", "15 jan", "2027-01-15", "what about Khavda"]))


@FUZZ
@given(offline_q)
def test_offline_never_raises_without_digit_dates(q):
    a = OfflineQA(DATA, year=2027).ask(q)
    assert set(a.petition_numbers) <= KNOWN
    assert set(a.dates) <= LISTED | {date(2027, 1, 15)}


# ------------------------------------------------------------------ confirmed bugs
@pytest.mark.parametrize("text", ["101/TP/2026 is listed on 30 Jan 2027.", "101/TP/2026 is listed on 2027-01-30.",
                                  "101/TP/2026 is listed on 30.01.2027."])
def test_fixed_ground_ignores_dates_in_text(text):
    assert not ground(Answer(answer=text, petition_numbers=["101/TP/2026"]), {"101/TP/2026"}, {date(2027, 1, 11)}).grounded


@pytest.mark.parametrize("text", ["999/mp/2026 is disposed.", "Petition No. 999 / MP / 2026 is disposed.",
                                  "Petition 999/MP/26 is disposed."])
def test_fixed_ground_misses_variant_petition_numbers(text):
    assert not ground(Answer(answer=text), {"101/TP/2026"}, set()).grounded


def test_fixed_agent_launders_number_via_find_petition_echo():
    a = agent([[tool_call("find_petition", json.dumps({"petition_number": FAKE_NUM}))],
               final(f"{FAKE_NUM} was disposed.", [FAKE_NUM])]).ask("q")
    assert not a.grounded


def test_fixed_agent_launders_date_via_count_hearings_echo():
    a = agent([[tool_call("count_hearings", json.dumps({"from_day": str(FAKE_DAY)}))],
               final(f"It is listed on {FAKE_DAY}.", [], [FAKE_DAY])]).ask("q")
    assert not a.grounded


def test_fixed_agent_launders_number_via_error_message():
    a = agent([[tool_call("hearings_on", json.dumps({"day": FAKE_NUM}))],
               final(f"{FAKE_NUM} was disposed.", [FAKE_NUM])]).ask("q")
    assert not a.grounded


def test_fixed_agent_one_bad_reply_kills_llm_for_session():
    from types import SimpleNamespace as NS
    msgs = iter([NS(choices=[NS(message=NS())]),
                 NS(choices=[NS(message=NS(content=final("No matters.", []), tool_calls=None))])])
    ag = ScheduleAgent(DATA, client=NS(chat=NS(completions=NS(create=lambda **kw: next(msgs)))), today=date(2027, 1, 4))
    ag.ask("q")
    assert ag.ask("anything listed?").answer == "No matters."


@pytest.mark.parametrize("q", ["What is listed on 29 Feb?", "31 Feb", "2027-13-01", "0 jan", "99 dec"])
def test_fixed_offline_impossible_date_crashes(q):
    OfflineQA(DATA, year=2027).ask(q)


def test_fixed_offline_how_many_on_day_ignores_day():
    a = OfflineQA(DATA, year=2027).ask("How many matters on 12 Jan?")
    assert a.answer.split()[0] == str(DATA.hearings_on("2027-01-12")["count"])      # 1, not the month's 15


@pytest.mark.parametrize("q", ["", "???", "   "])
def test_fixed_offline_empty_question_gets_a_match(q):
    a = OfflineQA(DATA, year=2027).ask(q)
    assert not a.grounded or not a.petition_numbers
