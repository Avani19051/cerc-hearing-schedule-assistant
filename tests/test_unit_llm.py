"""Unit tests for hearing_scheduler.llm: regex baseline, OpenAI extractor/brief writer (fake clients),
env-based engine switching, extract_all fallback, day facts and template briefs."""
from datetime import date
from types import SimpleNamespace as NS

import pytest
from hypothesis import given, settings, strategies as st

from hearing_scheduler import llm
from hearing_scheduler.llm import (OpenAIBriefWriter, OpenAIExtractor, RegexExtractor, TemplateBriefWriter,
                                   _day_facts, _parse_client, extract_all, get_brief_writer, get_extractor,
                                   make_client)
from hearing_scheduler.models import DayBrief, Flag, Hearing, NoteExtraction, Petition

D1, D2 = date(2027, 1, 7), date(2027, 1, 8)


def parse_client(parsed, seen=None, beta=False):
    def parse(**kw):
        if seen is not None:
            seen.update(kw)
        if isinstance(parsed, Exception):
            raise parsed
        return NS(choices=[NS(message=NS(parsed=parsed))])
    if beta:
        return NS(chat=NS(completions=NS()), beta=NS(chat=NS(completions=NS(parse=parse))))
    return NS(chat=NS(completions=NS(parse=parse)))


# ---------------------------------------------------------------- client helpers
def test_make_client_builds_openai_with_fast_fail(monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test")
    c = make_client()
    assert c.max_retries == 0 and c.timeout == 20          # no minute-long SDK waits on a 429


def test_make_client_without_key_raises(monkeypatch):
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    with pytest.raises(Exception):
        make_client()


def test_parse_client_prefers_stable_then_beta():
    for beta in (False, True):                     # wrapped in the busy-retry, but calls the right endpoint
        seen = {}
        out = _parse_client(parse_client("P", seen, beta=beta))(model="m")
        assert out.choices[0].message.parsed == "P" and seen == {"model": "m"}


# ---------------------------------------------------------------- RegexExtractor
X = RegexExtractor()


@pytest.mark.parametrize("note", [None, "", "   \n\t "])
def test_regex_empty_note(note):
    ex = X.extract(note)
    assert ex.action == "unknown" and ex.needs_human and ex.evidence == ""


@pytest.mark.parametrize("note,action", [
    ("Matter disposed of.", "dispose"),
    ("Order is reserved.", "reserve_order"),
    ("Orders are reserved.", "reserve_order"),
    ("Reserved for orders.", "reserve_order"),
    ("Adjourned.", "adjourn"),
    ("Respondent seeks time.", "adjourn"),
    ("Counsel sought time.", "adjourn"),
    ("List for final hearing.", "list_for_hearing"),
    ("Heard the parties.", "unknown"),
    ("DISPOSED", "dispose"),
])
def test_regex_actions(note, action):
    ex = X.extract(note)
    assert ex.action == action
    assert ex.needs_human == (action == "unknown")


@pytest.mark.parametrize("note,weeks", [("List after 4 weeks.", 4), ("list after one week", 1),
                                         ("List after eight weeks", 8), ("List after 12 weeks", 12),
                                         ("List after some weeks", None)])
def test_regex_after_weeks(note, weeks):
    ex = X.extract(note)
    assert ex.after_weeks == weeks
    if weeks:
        assert ex.evidence.lower().startswith("after")


def test_regex_after_seven_weeks():
    assert X.extract("List after seven weeks.").after_weeks == 7


@pytest.mark.parametrize("note,nb", [("List not before 20.01.2027", date(2027, 1, 20)),
                                     ("not before 5/2/2027", date(2027, 2, 5)),
                                     ("not before 05-02-2027", date(2027, 2, 5)),
                                     ("not before 31.02.2027", None),           # impossible date is dropped
                                     ("not before 2027-01-20", None)])
def test_regex_not_before(note, nb):
    ex = X.extract(note)
    assert ex.not_before == nb


def test_regex_evidence_falls_back_to_first_60_chars():
    note = "Heard the parties at length " * 10
    assert X.extract(note).evidence == note.strip()[:60]


@pytest.mark.parametrize("note,by", [
    ("Adjourned at the request of the petitioner.", "petitioner"),
    ("Counsel for the petitioner sought time.", "petitioner"),
    ("On behalf of the petitioner, time sought.", "petitioner"),
    ("Petitioner seeks adjournment.", "petitioner"),
    ("Respondent sought time.", "respondent"),
    ("Respondents seek time.", "respondent"),
    ("At the request of the respondent, adjourned.", "respondent"),
    ("The Commission directed listing.", "commission"),
    ("Adjourned.", "unknown"),
])
def test_regex_requested_by(note, by):
    assert X.extract(note).requested_by == by


def test_regex_on_behalf_of_respondent():
    assert X.extract("Adjourned on behalf of the respondent.").requested_by == "respondent"


@pytest.mark.parametrize("note", ["Adjourned sine die.", "Parties exploring settlement. List.",
                                  "List at the convenience of the Commission.", "Tag with 12/MP/2026.",
                                  "List with connected matters."])
def test_regex_vague_notes_need_a_person(note):
    assert X.extract(note).needs_human


@pytest.mark.parametrize("note,urgent", [("Urgent listing.", True), ("List on priority.", True), ("List.", False)])
def test_regex_urgent(note, urgent):
    assert X.extract(note).urgent is urgent


def test_regex_unicode_and_very_long_note():
    ex = X.extract("सुनवाई स्थगित। " * 2000 + " List after 2 weeks.")
    assert ex.after_weeks == 2 and ex.action == "list_for_hearing"


@settings(max_examples=150, deadline=None)
@given(st.text(max_size=300))
def test_regex_never_crashes_and_returns_valid_model(note):
    ex = X.extract(note)
    assert isinstance(ex, NoteExtraction)
    NoteExtraction.model_validate(ex.model_dump())


# ---------------------------------------------------------------- OpenAIExtractor
def test_openai_extractor_none_reply_needs_human():
    ex = OpenAIExtractor(client=parse_client(None)).extract("anything")
    assert ex.action == "unknown" and ex.needs_human and ex.evidence == "model gave no answer"


def test_openai_extractor_prompt_includes_date_and_note():
    seen = {}
    OpenAIExtractor(client=parse_client(NoteExtraction(action="adjourn"), seen), model="m1").extract(
        "List 'now'", as_of=date(2027, 1, 4))
    assert seen["model"] == "m1" and "04 Jan 2027" in seen["messages"][1]["content"]
    assert "\"List 'now'\"" in seen["messages"][1]["content"] or "'List \\'now\\''" in seen["messages"][1]["content"]
    assert seen["messages"][0]["content"] == llm.NOTE_PROMPT


def test_openai_extractor_default_client_uses_make_client(monkeypatch):
    fake = parse_client(NoteExtraction(action="dispose"))
    monkeypatch.setattr(llm, "make_client", lambda: fake)
    e = OpenAIExtractor()
    assert e.client is fake and e.model == llm.DEFAULT_MODEL and e.extract("x").action == "dispose"


def test_openai_extractor_errors_propagate():
    with pytest.raises(RuntimeError):
        OpenAIExtractor(client=parse_client(RuntimeError("429"))).extract("x")


# ---------------------------------------------------------------- engine switching
def test_get_extractor_no_key_is_regex(monkeypatch):
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    assert isinstance(get_extractor(), RegexExtractor)


def test_get_extractor_prefer_llm_false_ignores_key(monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test")
    assert isinstance(get_extractor(prefer_llm=False), RegexExtractor)


def test_get_extractor_with_key_is_openai(monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test")
    assert isinstance(get_extractor(), OpenAIExtractor)


def test_get_extractor_client_failure_falls_back(monkeypatch, capsys):
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test")
    monkeypatch.setattr(llm, "make_client", lambda: (_ for _ in ()).throw(RuntimeError("no openai")))
    assert isinstance(get_extractor(), RegexExtractor)
    assert "LLM unavailable (no openai)" in capsys.readouterr().out


def test_get_brief_writer_switching(monkeypatch, capsys):
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    assert isinstance(get_brief_writer(), TemplateBriefWriter)
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test")
    assert isinstance(get_brief_writer(), OpenAIBriefWriter)
    assert isinstance(get_brief_writer(prefer_llm=False), TemplateBriefWriter)
    monkeypatch.setattr(llm, "make_client", lambda: (_ for _ in ()).throw(RuntimeError("down")))
    assert isinstance(get_brief_writer(), TemplateBriefWriter)
    assert "using the template brief" in capsys.readouterr().out


# ---------------------------------------------------------------- extract_all
def pets(*notes):
    return [Petition(petition_number=f"{i}/MP/2026", notes=n) for i, n in enumerate(notes, 1)]


def test_extract_all_empty():
    assert extract_all(RegexExtractor(), []) == {}


def test_extract_all_uses_extractor_for_every_petition():
    out = extract_all(RegexExtractor(), pets("Disposed.", "List after 2 weeks."))
    assert out["1/MP/2026"].action == "dispose" and out["2/MP/2026"].after_weeks == 2


class Flaky:
    """Succeeds on the first call, then fails on every call."""
    def __init__(self):
        self.calls = 0

    def extract(self, note, as_of=None):
        self.calls += 1
        if self.calls > 1:
            raise TimeoutError("api down")
        return NoteExtraction(action="adjourn", evidence="llm")


def test_extract_all_falls_back_and_stops_calling_after_first_failure():
    e = Flaky()
    out = extract_all(e, pets("x", "Disposed.", "Adjourned sine die."))
    assert e.calls == 2                              # third note did not call the dead LLM
    assert out["1/MP/2026"].evidence == "llm"
    assert out["2/MP/2026"].action == "dispose"
    assert out["2/MP/2026"].evidence.startswith("LLM failed (TimeoutError); baseline used:")
    assert out["3/MP/2026"].needs_human and out["3/MP/2026"].evidence.startswith("LLM failed (TimeoutError)")


def test_extract_all_custom_fallback():
    class Fb:
        def extract(self, note, as_of=None):
            return NoteExtraction(action="unknown", needs_human=True, evidence="fb")
    out = extract_all(OpenAIExtractor(client=parse_client(RuntimeError("x"))), pets("a"), fallback=Fb())
    assert out["1/MP/2026"].evidence == "LLM failed (RuntimeError); baseline used: fb"


def test_extract_all_duplicate_petition_numbers_last_wins():
    ps = [Petition(petition_number="1/MP/2026", notes="Disposed."), Petition(petition_number="1/MP/2026", notes="")]
    assert extract_all(RegexExtractor(), ps)["1/MP/2026"].action == "unknown"


# ---------------------------------------------------------------- day facts & briefs
HS = [Hearing(hearing_date=D1, petition_number="2/TP/2026", petition_type="TP"),
      Hearing(hearing_date=D1, petition_number="1/MP/2026", petition_type="MP"),
      Hearing(hearing_date=D1, petition_number="1/MP/2026", petition_type="MP"),
      Hearing(hearing_date=D1, petition_number="9/MP/2026", petition_type="MP"),
      Hearing(hearing_date=D2, petition_number="3/RP/2026", petition_type="RP")]
PS = {"1/MP/2026": Petition(petition_number="1/MP/2026", petition_type="MP", subject="Solar GST"),
      "2/TP/2026": Petition(petition_number="2/TP/2026", petition_type="TP", subject="Tariff ☀️")}
FS = [Flag(kind="heavy_day", found_by="rule", severity="info", hearing_date=D1, detail="busy", human_action="h" * 20),
      Flag(kind="unclear_order", found_by="ai", petition_number="1/MP/2026", detail="unclear", human_action="h" * 20),
      Flag(kind="listing_vs_order", found_by="rule", hearing_date=D2, petition_number="3/RP/2026", detail="other day",
           human_action="h" * 20),
      Flag(kind="unclear_order", found_by="ai", petition_number="3/RP/2026", detail="not today", human_action="h" * 20)]


def test_day_facts():
    todays, nums, by_type, items, day_flags = _day_facts(D1, HS, PS, FS)
    assert len(todays) == 4 and nums == ["1/MP/2026", "2/TP/2026", "9/MP/2026"]
    assert by_type == {"TP": 1, "MP": 3}          # counts raw rows, duplicates included
    assert items[2] == "9/MP/2026 [?] (no record)" and items[1] == "2/TP/2026 [TP] Tariff ☀️"
    assert [f.detail for f in day_flags] == ["busy", "unclear"]


def test_day_facts_empty_day():
    assert _day_facts(date(2030, 1, 1), HS, PS, FS) == ([], [], {}, [], [])


def test_template_brief():
    b = TemplateBriefWriter().write(D1, HS, PS, FS)
    assert isinstance(b, DayBrief) and b.total == 3
    assert b.summary.startswith("3 matter(s) listed on Thu 07 Jan 2027 (3 MP, 1 TP).")
    assert "2 item(s) need a person's check" in b.summary
    assert b.watch_items == ["1/MP/2026 unclear"]       # info-severity flags are not watch items


def test_template_brief_empty_day():
    b = TemplateBriefWriter().write(date(2030, 1, 1), [], {}, [])
    assert b.total == 0 and b.by_type == {} and "(none)" in b.summary and b.watch_items == []


def test_openai_brief_overrides_numbers_from_data():
    lie = DayBrief(hearing_date=date(1999, 1, 1), total=99, by_type={"XX": 9}, summary="Model text.", watch_items=["a"])
    seen = {}
    b = OpenAIBriefWriter(client=parse_client(lie, seen), model="m2").write(D1, HS, PS, FS)
    assert b.hearing_date == D1 and b.total == 3 and b.by_type == {"TP": 1, "MP": 3}
    assert b.summary == "Model text."
    user = seen["messages"][1]["content"]
    assert "Thursday 07 January 2027" in user and "1/MP/2026: unclear" in user and seen["model"] == "m2"
    assert seen["response_format"] is DayBrief and seen["temperature"] == 0


def test_openai_brief_no_flags_says_none():
    seen = {}
    lie = DayBrief(hearing_date=D2, total=0, by_type={}, summary="s")
    OpenAIBriefWriter(client=parse_client(lie, seen)).write(D2, HS, PS, [])
    assert seen["messages"][1]["content"].endswith("Flags:\n- none")


def test_openai_brief_none_reply_uses_template():
    b = OpenAIBriefWriter(client=parse_client(None)).write(D1, HS, PS, FS)
    assert b == TemplateBriefWriter().write(D1, HS, PS, FS)


def test_openai_brief_default_client(monkeypatch):
    fake = parse_client(None)
    monkeypatch.setattr(llm, "make_client", lambda: fake)
    assert OpenAIBriefWriter().client is fake


def test_openai_brief_errors_propagate():
    with pytest.raises(RuntimeError):
        OpenAIBriefWriter(client=parse_client(RuntimeError("x"))).write(D1, HS, PS, FS)


def test_error_reason_shows_provider_message_and_hides_keys():
    from hearing_scheduler.llm import error_reason

    class NotFoundError(Exception):
        body = {"error": {"message": "model gemini-x not found; key AQ.Ab8RN6abcdefghijkl and sk-abcdefghijkl"}}

    r = error_reason(NotFoundError("raw"))
    assert r.startswith("NotFoundError: model gemini-x not found")
    assert "AQ.Ab8" not in r and "sk-abc" not in r and r.count("[key hidden]") == 2
    assert error_reason(RuntimeError("AIzaSyD0123456789abcdef leaked")) == "RuntimeError: [key hidden] leaked"


def test_with_retry_retries_busy_errors_once_but_not_quota():
    from hearing_scheduler.llm import _with_retry
    calls = []

    class InternalServerError(Exception):
        pass

    class RateLimitError(Exception):
        pass

    def busy_then_ok():
        calls.append(1)
        if len(calls) == 1:
            raise InternalServerError("503")
        return "ok"

    assert _with_retry(busy_then_ok, wait=0)() == "ok" and len(calls) == 2
    calls.clear()

    def quota():
        calls.append(1)
        raise RateLimitError("quota")

    with pytest.raises(RateLimitError):
        _with_retry(quota, wait=0)()
    assert len(calls) == 1


def test_local_model_gets_long_timeout_and_no_think(monkeypatch):
    from hearing_scheduler.llm import is_local_model, llm_timeout, no_think
    monkeypatch.setenv("OPENAI_BASE_URL", "http://localhost:11434/v1")
    monkeypatch.delenv("LLM_TIMEOUT", raising=False)
    assert is_local_model() and llm_timeout() == 180
    monkeypatch.setenv("OPENAI_BASE_URL", "https://generativelanguage.googleapis.com/v1beta/openai/")
    assert not is_local_model() and llm_timeout() == 20
    monkeypatch.setenv("LLM_TIMEOUT", "45")
    assert llm_timeout() == 45
    assert no_think("P", "qwen3:4b").endswith("/no_think") and no_think("P", "gemini-flash-latest") == "P"
