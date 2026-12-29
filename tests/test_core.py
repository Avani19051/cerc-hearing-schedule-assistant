"""Run with: pytest -q tests"""
import json
from datetime import date
from types import SimpleNamespace as NS

from hearing_scheduler import db
from hearing_scheduler.ccmas import parse_hearings
from hearing_scheduler.evals import eval_cross_check, eval_note_reading, eval_qa
from hearing_scheduler.llm import OpenAIExtractor, RegexExtractor
from hearing_scheduler.models import NoteExtraction
from hearing_scheduler.pipeline import run
from hearing_scheduler.qa import ScheduleAgent, ScheduleData
from hearing_scheduler.sample_data import make_ccmas_payload


def offline():
    return run(prefer_llm=False, use_embeddings=False)


def test_messy_records_become_flags_not_silence():
    hearings, issues, _ = parse_hearings(make_ccmas_payload())
    problems = " | ".join(i.problem for i in issues)
    assert "unreadable date" in problems
    assert "unknown petition type" in problems
    assert "listed 2 times" in problems
    assert hearings, "good records must still come through"


def test_dates_are_read_only():
    """The tool must never change a hearing date: output dates == CCMAS dates."""
    parsed, _, _ = parse_hearings(make_ccmas_payload())
    r = offline()
    assert sorted((h.petition_number, h.hearing_date) for h in r.hearings) == \
           sorted((h.petition_number, h.hearing_date) for h in parsed)


def test_cross_check_catches_every_planted_conflict():
    rep = eval_cross_check(offline())
    assert rep["recall"] == 1.0, rep
    assert rep["false_alarms"] == [], rep


def test_every_flag_says_what_a_person_should_do():
    for f in offline().flags:
        assert f.human_action and len(f.human_action) > 15, f


def test_regex_baseline_basics():
    ex = RegexExtractor().extract("Adjourned. List not before 20.01.2027.")
    assert ex.action == "adjourn" and ex.not_before == date(2027, 1, 20)
    assert RegexExtractor().extract("Adjourned sine die.").needs_human
    assert RegexExtractor().extract("").action == "unknown"


def test_llm_extractor_uses_structured_output():
    expected = NoteExtraction(action="adjourn", after_weeks=4, requested_by="respondent", evidence="by a month")
    seen = {}

    def parse(**kw):
        seen.update(kw)
        return NS(choices=[NS(message=NS(parsed=expected))])

    client = NS(chat=NS(completions=NS(parse=parse)))
    got = OpenAIExtractor(client=client).extract("deferred by a month")
    assert got == expected
    assert seen["response_format"] is NoteExtraction and seen["temperature"] == 0


def _call(name, args, i="c1"):
    return NS(id=i, function=NS(name=name, arguments=json.dumps(args)))


def test_agent_answers_through_tools_and_is_grounded():
    r = offline()
    data = ScheduleData(r.hearings, r.petitions, r.flags)
    script = [
        NS(choices=[NS(message=NS(content="", tool_calls=[_call("find_petition", {"petition_number": "106/TT/2026"})]))]),
        NS(choices=[NS(message=NS(content=json.dumps({"answer": "106/TT/2026 is listed on 15 Jan.",
                                                       "petition_numbers": ["106/TT/2026"], "dates": ["2027-01-15"]}),
                                  tool_calls=None))]),
    ]
    client = NS(chat=NS(completions=NS(create=lambda **kw: script.pop(0))))
    a = ScheduleAgent(data, client=client, today=date(2027, 1, 4)).ask("When is 106/TT/2026?")
    assert a.grounded and a.tools_used == ["find_petition"] and a.dates == [date(2027, 1, 15)]


def test_agent_invented_date_is_caught():
    r = offline()
    data = ScheduleData(r.hearings, r.petitions, r.flags)
    script = [
        NS(choices=[NS(message=NS(content="", tool_calls=[_call("find_petition", {"petition_number": "106/TT/2026"})]))]),
        NS(choices=[NS(message=NS(content=json.dumps({"answer": "It will probably move to 30 Jan.",
                                                       "petition_numbers": ["106/TT/2026"], "dates": ["2027-01-30"]}),
                                  tool_calls=None))]),
    ]
    client = NS(chat=NS(completions=NS(create=lambda **kw: script.pop(0))))
    a = ScheduleAgent(data, client=client, today=date(2027, 1, 4)).ask("When is 106/TT/2026?")
    assert not a.grounded and a.dates == [] and "Check needed" in a.answer


def test_offline_qa_passes_its_eval():
    rep = eval_qa(offline().qa)
    assert rep["passed"] == f"{len(rep['rows'])}/{len(rep['rows'])}", rep["rows"]


def test_baseline_note_reading_floor():
    rep = eval_note_reading(RegexExtractor())
    assert rep["field_accuracy"] >= 0.7, rep


def test_db_records_what_a_person_checked():
    eng = db.get_engine("sqlite://")
    r = offline()
    db.save_month(eng, r.petitions.values(), r.hearings)
    db.save_flags(eng, r.flags)
    open_ = db.open_flags(eng)
    assert len(open_) == len(r.flags)
    db.mark_flag(eng, open_[0]["id"], "done", checked_by="registry officer", comment="re-listed by registry")
    assert len(db.open_flags(eng)) == len(r.flags) - 1
