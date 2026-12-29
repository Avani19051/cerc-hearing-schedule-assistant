"""Unit tests for hearing_scheduler.qa: ScheduleData tools, _collect/ground, ScheduleAgent (scripted fake client),
OfflineQA branches, get_qa switching."""
import json
from datetime import date, datetime
from types import SimpleNamespace as NS

import pytest

from hearing_scheduler.models import Flag, Hearing, Petition
from hearing_scheduler.qa import (TOOLS, Answer, OfflineQA, ScheduleAgent, ScheduleData, _collect, get_qa, ground)
from hearing_scheduler.pipeline import run

D5, D6 = date(2027, 1, 5), date(2027, 1, 6)
TODAY = date(2027, 1, 4)


@pytest.fixture(scope="module")
def r():
    return run(prefer_llm=False, use_embeddings=False, briefs=False)


def small():
    hs = [Hearing(hearing_date=D5, petition_number="1/MP/2026", petition_type="MP"),
          Hearing(hearing_date=D5, petition_number="1/MP/2026", petition_type="MP"),
          Hearing(hearing_date=D6, petition_number="2/TP/2026", petition_type="TP"),
          Hearing(hearing_date=D6, petition_number="3/MP/2026", petition_type="MP")]
    ps = {"1/MP/2026": Petition(petition_number="1/MP/2026", petition_type="MP", subject="Solar GST compensation",
                                last_hearing=date(2026, 12, 1), adjournments=2),
          "2/TP/2026": Petition(petition_number="2/TP/2026", petition_type="TP", subject="Hydro tariff")}
    fs = [Flag(kind="unclear_order", found_by="rule", petition_number="1/MP/2026", hearing_date=D5,
               detail="Unclear note", human_action="Read the order sheet please")]
    return ScheduleData(hs, ps, fs)


# ---------------------------------------------------------------- ScheduleData
def test_find_petition_known_unknown_and_listed_only():
    d = small()
    p = d.find_petition("1/MP/2026")
    assert p == {"petition_number": "1/MP/2026", "found": True, "type": "MP", "subject": "Solar GST compensation",
                 "last_hearing": date(2026, 12, 1), "adjournments": 2, "listed_on": [D5]}
    assert d.find_petition("9/MP/2026")["found"] is False and d.find_petition("")["found"] is False
    only = d.find_petition("3/MP/2026")                       # listed but no petition record
    assert only["found"] and only["type"] is None and only["listed_on"] == [D6]


def test_hearings_on():
    d = small()
    out = d.hearings_on("2027-01-06")
    assert out["count"] == 2 and out["matters"][1] == {"petition_number": "3/MP/2026", "subject": None}
    assert d.hearings_on("2027-01-05")["count"] == 1            # duplicate listing counted once
    assert d.hearings_on("2030-01-01") == {"day": date(2030, 1, 1), "count": 0, "matters": []}
    for bad in ["14 Jan", "", "2027-02-30"]:
        with pytest.raises(ValueError):
            d.hearings_on(bad)


def test_count_hearings_filters():
    d = small()
    assert d.count_hearings()["count"] == 3
    assert d.count_hearings("mp")["count"] == 2
    assert d.count_hearings("TP", from_day="2027-01-06")["by_day"] == {"2027-01-06": 1}
    assert d.count_hearings(to_day="2027-01-05") == {"count": 1, "petition_type": None, "from": None,
                                                     "to": "2027-01-05", "by_day": {"2027-01-05": 1}}
    assert d.count_hearings("XX")["count"] == 0
    with pytest.raises(ValueError):
        d.count_hearings(from_day="Jan 5")


def test_search_subject_without_finder():
    d = small()
    res = d.search_subject("hydro")["results"]
    assert [x["petition_number"] for x in res] == ["2/TP/2026"] and res[0]["listed_on"] == [D6]
    assert d.search_subject("")["results"] == []
    assert d.search_subject("zzz")["results"] == []
    assert len(d.search_subject("solar hydro", k=1)["results"]) == 1


def test_search_subject_without_finder_ignores_stop_words(r):
    d = ScheduleData(r.hearings, r.petitions, r.flags)          # no finder
    assert d.search_subject("Is there anything about the moon?")["results"] == []


def test_search_subject_with_finder(r):
    res = r.qa.data.search_subject("GST solar Bhadla phase II", k=2)
    assert res["query"] == "GST solar Bhadla phase II" and res["results"][0]["petition_number"] == "107/MP/2026"
    assert isinstance(res["results"][0]["score"], float)


def test_open_flags_filter():
    d = small()
    assert len(d.open_flags()["flags"]) == 1
    assert d.open_flags("1/MP/2026")["flags"][0]["what_to_do"] == "Read the order sheet please"
    assert d.open_flags("2/TP/2026") == {"flags": []}


def test_search_orders_with_and_without_index(r):
    assert small().search_orders("anything") == {"results": []}
    res = r.qa.data.search_orders("directed", "106/TT/2026")["results"]
    assert res and all(x["source"].startswith("106/TT/2026") for x in res) and "chunk_id" in res[0]


def test_tool_map_matches_tool_schemas():
    names = {t["function"]["name"] for t in TOOLS}
    assert set(small().tool_map()) == names


# ---------------------------------------------------------------- _collect / ground
def test_collect_nested():
    nums, dates = set(), set()
    _collect({"a": [{"n": "See 1/MP/2026 and 22/TP/2027"}, ("2027-01-05", D6)], "b": 5, "c": None,
              "d": "not a date", "e": datetime(2027, 1, 7, 10, 0)}, nums, dates)
    assert nums == {"1/MP/2026", "22/TP/2027"}
    assert {D5, D6} <= dates and len(dates) == 3


def test_ground_clean_answer_untouched():
    a = ground(Answer(answer="1/MP/2026 on 5 Jan", petition_numbers=["1/MP/2026"], dates=[D5]), {"1/MP/2026"}, {D5})
    assert a.grounded and a.answer == "1/MP/2026 on 5 Jan"


def test_ground_drops_unseen_numbers_from_list_and_text():
    a = ground(Answer(answer="Also 9/MP/2026 and 1/MP/2026.", petition_numbers=["1/MP/2026", "8/MP/2026"],
                      dates=[D5, D6]), {"1/MP/2026"}, {D5})
    assert not a.grounded and a.petition_numbers == ["1/MP/2026"] and a.dates == [D5]
    assert "8/MP/2026, 9/MP/2026, 2027-01-06" in a.answer


def test_ground_catches_date_only_in_text():
    a = ground(Answer(answer="It is listed on 2027-01-30.", dates=[]), set(), set())
    assert not a.grounded


# ---------------------------------------------------------------- ScheduleAgent
def call(name, args, i="c1", raw=None):
    return NS(id=i, function=NS(name=name, arguments=raw if raw is not None else json.dumps(args)))


def msg(content="", calls=None):
    return NS(choices=[NS(message=NS(content=content, tool_calls=calls))])


def scripted(*steps, seen=None):
    steps = list(steps)

    def create(**kw):
        if seen is not None:
            seen.append(json.loads(json.dumps(kw["messages"], default=str)))
        s = steps.pop(0)
        if isinstance(s, Exception):
            raise s
        return s
    return NS(chat=NS(completions=NS(create=create)))


def final(answer, nums=(), dates=()):
    return msg(json.dumps({"answer": answer, "petition_numbers": list(nums), "dates": list(dates)}))


def test_agent_unknown_tool_and_bad_args_go_back_to_model():
    seen = []
    client = scripted(msg(calls=[call("delete_everything", {}, "a"), call("hearings_on", {"day": "14 Jan"}, "b"),
                                 call("find_petition", None, "c", raw="")]),
                      final("No idea."), seen=seen)
    ag = ScheduleAgent(small(), client=client, today=TODAY)
    a = ag.ask("q")
    tool_msgs = [m for m in seen[1] if m["role"] == "tool"]
    assert json.loads(tool_msgs[0]["content"]) == {"error": "unknown tool"}
    assert json.loads(tool_msgs[1]["content"])["error"].startswith("ValueError")
    assert json.loads(tool_msgs[2]["content"])["error"].startswith("TypeError")      # missing petition_number
    assert a.tools_used == ["delete_everything", "hearings_on", "find_petition"] and a.grounded
    assert ag.trace[0] == "delete_everything({})"
    assert "Today is 2027-01-04" in seen[0][0]["content"]


def test_agent_gives_up_after_max_steps():
    loop = [msg(calls=[call("open_flags", {})]) for _ in range(2)]
    a = ScheduleAgent(small(), client=scripted(*loop), max_steps=2, today=TODAY).ask("q")
    assert not a.grounded and "could not finish" in a.answer and a.tools_used == ["open_flags", "open_flags"]


def test_agent_zero_steps():
    a = ScheduleAgent(small(), client=scripted(), max_steps=0, today=TODAY).ask("q")
    assert not a.grounded and a.tools_used == []


@pytest.mark.parametrize("text,answer,grounded", [
    ("Sure! {\"answer\": \"ok\", \"petition_numbers\": [], \"dates\": []} hope that helps", "ok", True),
    ("plain words, no json", "plain words, no json", False),
    ("", "No answer.", False),
    ("{\"answer\": 5}", "{\"answer\": 5}", False),
])
def test_agent_parses_or_degrades_final_text(text, answer, grounded):
    a = ScheduleAgent(small(), client=scripted(msg(text)), today=TODAY).ask("q")
    assert a.answer == answer and a.grounded is grounded


def test_agent_none_content():
    a = ScheduleAgent(small(), client=scripted(NS(choices=[NS(message=NS(content=None, tool_calls=None))])),
                      today=TODAY).ask("q")
    assert a.answer == "No answer." and not a.grounded


def test_agent_failure_falls_back_offline_and_stays_dead():
    seen = []
    class RateLimitError(Exception):              # same name as the OpenAI SDK's 429 error
        pass
    ag = ScheduleAgent(small(), client=scripted(RateLimitError("429"), seen=seen), today=TODAY)
    a = ag.ask("When is 1/MP/2026 listed?")
    assert "05 Jan" in a.answer and a.tools_used[-1] == "(LLM failed: RateLimitError; offline answer)"
    b = ag.ask("When is 2/TP/2026 listed?")
    assert "06 Jan" in b.answer and len(seen) == 1


def test_agent_default_client_and_today(monkeypatch):
    import hearing_scheduler.llm as llm
    fake = scripted()
    monkeypatch.setattr(llm, "make_client", lambda: fake)
    ag = ScheduleAgent(small())
    assert ag.client is fake and ag.model == llm.DEFAULT_MODEL and ag.today == date.today()


# ---------------------------------------------------------------- OfflineQA
@pytest.fixture
def off():
    return OfflineQA(small(), year=2027)


def test_offline_petition_question(off):
    a = off.ask("when is 1/mp/2026 listed?")
    assert "1/MP/2026 (MP: Solar GST compensation) is listed on Tue 05 Jan." in a.answer
    assert "1 open flag(s): Unclear note" in a.answer and a.dates == [D5]
    b = off.ask("And 2/TP/2026?")
    assert "flag" not in b.answer and b.petition_numbers == ["2/TP/2026"]
    assert off.ask("9/MP/2026?").answer == "9/MP/2026 is not in this month's schedule."


def test_offline_petition_with_record_but_not_listed():
    d = small()
    d.petitions["5/RP/2026"] = Petition(petition_number="5/RP/2026", petition_type="RP", subject="Review")
    assert "not listed this month" in OfflineQA(d).ask("5/RP/2026").answer


@pytest.mark.parametrize("q", ["What is on 2027-01-06?", "listed on 6 Jan", "What's on 6 january?", "6jan"])
def test_offline_day_questions(off, q):
    a = off.ask(q)
    assert a.answer == "2 matter(s) on Wed 06 Jan: 2/TP/2026, 3/MP/2026." and a.dates == [D6]


def test_offline_empty_day(off):
    assert off.ask("What is on 20 Feb?").answer == "0 matter(s) on Sat 20 Feb: nothing."


def test_offline_year_setting():
    assert OfflineQA(small(), year=2030).ask("on 6 Jan").dates == [date(2030, 1, 6)]


@pytest.mark.parametrize("q,count", [("How many matters?", "3 matter(s)"), ("count of MP petitions", "2 MP matter(s)"),
                                     ("number of TP", "1 TP matter(s)")])
def test_offline_counts(off, q, count):
    a = off.ask(q)
    assert a.answer == f"{count} are listed this month." and a.tools_used == ["count_hearings"]


def test_offline_count_on_a_day(off):
    assert off.ask("How many matters are listed on 6 Jan?").answer.startswith("2 ")


def test_offline_flags(off):
    a = off.ask("Any problems?")
    assert a.answer == "1 open flag(s). First: Unclear note" and a.tools_used == ["open_flags"]
    empty = OfflineQA(ScheduleData([], {}, []))
    assert empty.ask("any flags").answer == "0 open flag(s). First: none"


def test_offline_subject_search_and_no_match(off):
    a = off.ask("hydro")
    assert a.answer == "Closest match: 2/TP/2026 (Hydro tariff), listed on 06 Jan." and a.grounded
    n = off.ask("zzz")
    assert n.answer == "I couldn't match that to the schedule." and not n.grounded
    empty = OfflineQA(ScheduleData([], {}, [])).ask("")
    assert empty.answer.startswith("Please type a question") and not empty.grounded


def test_offline_subject_match_not_listed():
    d = small()
    d.petitions["5/RP/2026"] = Petition(petition_number="5/RP/2026", petition_type="RP", subject="Wind review")
    assert OfflineQA(d).ask("wind").answer.endswith("listed on not listed this month.")


@pytest.mark.parametrize("q", ["What is listed on 31 Feb?", "What is on 2027-13-01?", "on 45 jan"])
def test_offline_impossible_date_does_not_crash(off, q):
    assert isinstance(off.ask(q), Answer)


def test_offline_unrelated_question_with_finder(r):
    a = r.qa.ask("What is the weather today?")
    assert not a.answer.startswith("Closest match")


def test_offline_unicode_and_long_question(off):
    assert isinstance(off.ask("सुनवाई कब है? ☀️"), Answer)
    assert isinstance(off.ask("hydro " * 10000), Answer)


# ---------------------------------------------------------------- get_qa
def test_get_qa_switching(monkeypatch, capsys):
    import hearing_scheduler.llm as llm
    d = small()
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    q = get_qa(d, today=date(2031, 5, 1))
    assert isinstance(q, OfflineQA) and q.year == 2031
    assert get_qa(d).year == date.today().year
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test")
    ag = get_qa(d, today=TODAY)
    assert isinstance(ag, ScheduleAgent) and ag.today == TODAY
    assert isinstance(get_qa(d, prefer_llm=False), OfflineQA)
    monkeypatch.setattr(llm, "make_client", lambda: (_ for _ in ()).throw(RuntimeError("down")))
    assert isinstance(get_qa(d), OfflineQA)
    assert "using offline Q&A" in capsys.readouterr().out
