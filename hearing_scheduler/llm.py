"""LLM parts that read and explain. None of them touches a hearing date.

1. Order-note reading: free text -> NoteExtraction (structured output, checked by pydantic).
2. Day brief: one day's list -> plain-words summary for staff and the bench.

Without an OPENAI_API_KEY, rule-based fallbacks run instead, so the notebook always works.
The evals compare the two, so you can show the LLM is worth it.
"""
from __future__ import annotations

import os
import re
from collections import Counter
from datetime import date
from typing import Dict, List, Optional, Sequence

from .models import DayBrief, Flag, Hearing, NoteExtraction, Petition

WORD_NUM = {"one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6, "eight": 8}
DEFAULT_MODEL = os.environ.get("OPENAI_MODEL", "gpt-4o-mini")

NOTE_PROMPT = """You read order notes from hearings at India's Central Electricity Regulatory Commission.
Return what the note says should happen next, as JSON matching the schema.
Rules:
- Use only what the note says. Never invent a date.
- "List after N weeks" or "deferred by a month" -> after_weeks (a month = 4).
- "Not before DD.MM.YYYY" or "first week of <month> <year>" -> not_before (first day of that period).
- "Order reserved" -> reserve_order. "Disposed" -> dispose. A note that asks for the matter to come up again -> list_for_hearing, unless it is an adjournment.
- needs_human = true if the note is ambiguous, contradictory, sine die, about settlement, about tagging matters,
  left to the Commission's convenience, conditional on something not yet done, splits the matter, or is empty.
- evidence = the shortest exact phrase from the note that supports your reading."""

BRIEF_PROMPT = """Write a short brief of one day's hearing list for CERC registry staff and the bench.
Use only the data given. Do not suggest, change or comment on any date. 3-5 plain sentences:
what is listed (by type and theme), and what needs attention (use the flags given).
watch_items: one short line per flag that needs a person, starting with the petition number."""


def make_client():
    """One retry and a 20 s timeout: if the API is down or out of credits, fail fast and fall back."""
    from openai import OpenAI
    return OpenAI(max_retries=1, timeout=20)


def _parse_client(client):
    completions = client.chat.completions
    return getattr(completions, "parse", None) or client.beta.chat.completions.parse


# ---------------------------------------------------------------- note reading
class RegexExtractor:
    """Rule-based baseline. Needs no API key; also the yardstick the LLM must beat in evals."""
    name = "regex-baseline"
    kind = "rule"

    def extract(self, note: str, as_of: Optional[date] = None) -> NoteExtraction:
        t = (note or "").strip()
        low = t.lower()
        if not t:
            return NoteExtraction(action="unknown", needs_human=True, evidence="")

        if re.search(r"\bdisposed\b", low):
            action = "dispose"
        elif re.search(r"orders? (is |are )?reserved|reserved for orders?", low):
            action = "reserve_order"
        elif re.search(r"adjourn|seeks? time|sought time", low):
            action = "adjourn"
        elif re.search(r"\blist\b", low):
            action = "list_for_hearing"
        else:
            action = "unknown"

        after = None
        m = re.search(r"after (\d+|" + "|".join(WORD_NUM) + r") weeks?", low)
        if m:
            after = int(m.group(1)) if m.group(1).isdigit() else WORD_NUM[m.group(1)]

        not_before = None
        m2 = re.search(r"not before (\d{1,2})[./-](\d{1,2})[./-](\d{4})", low)
        if m2:
            try:
                not_before = date(int(m2.group(3)), int(m2.group(2)), int(m2.group(1)))
            except ValueError:
                pass

        if re.search(r"(request of|counsel for|on behalf of) the petitioner|petitioner (seeks|sought)", low):
            by = "petitioner"
        elif re.search(r"respondents? (seeks?|sought)|(request of|counsel for) the respondent", low):
            by = "respondent"
        elif "commission" in low:
            by = "commission"
        else:
            by = "unknown"

        vague = bool(re.search(r"sine die|settlement|convenience|tag with|connected matters", low))
        ev = m.group(0) if m else (m2.group(0) if m2 else t[:60])
        return NoteExtraction(action=action, not_before=not_before, after_weeks=after, requested_by=by,
                              urgent=bool(re.search(r"urgent|priority", low)),
                              needs_human=vague or action == "unknown", evidence=ev)


class OpenAIExtractor:
    """LLM with structured outputs: the reply must parse as NoteExtraction or it is rejected."""
    name = "openai-structured"
    kind = "ai"

    def __init__(self, model: str = DEFAULT_MODEL, client=None):
        if client is None:
            client = make_client()
        self.client, self.model = client, model

    def extract(self, note: str, as_of: Optional[date] = None) -> NoteExtraction:
        msgs = [{"role": "system", "content": NOTE_PROMPT},
                {"role": "user", "content": f"Today is {as_of or date.today():%d %b %Y}.\nNote: {note!r}"}]
        res = _parse_client(self.client)(model=self.model, messages=msgs, response_format=NoteExtraction,
                                         temperature=0)
        out = res.choices[0].message.parsed
        if out is None:  # refusal or empty
            return NoteExtraction(action="unknown", needs_human=True, evidence="model gave no answer")
        return out


def get_extractor(prefer_llm: bool = True):
    """LLM if a key is configured, otherwise the rule-based baseline."""
    if prefer_llm and os.environ.get("OPENAI_API_KEY"):
        try:
            return OpenAIExtractor()
        except Exception as e:
            print(f"LLM unavailable ({e}); using the rule-based baseline")
    return RegexExtractor()


def extract_all(extractor, petitions: Sequence[Petition], as_of: Optional[date] = None,
                fallback=None) -> Dict[str, NoteExtraction]:
    """Read every note. If the LLM fails on one note, that note uses the baseline and is marked
    for a person to read, so a failure never turns into a silent wrong answer."""
    fallback = fallback or RegexExtractor()
    out, dead = {}, None
    for p in petitions:
        try:
            if dead:                     # the LLM already failed once this run: don't keep paying the wait
                raise dead
            out[p.petition_number] = extractor.extract(p.notes, as_of)
        except Exception as e:
            dead = dead or e
            ex = fallback.extract(p.notes, as_of)   # the baseline's own "needs a person" judgement stands
            ex.evidence = f"LLM failed ({type(e).__name__}); baseline used: {ex.evidence}"
            out[p.petition_number] = ex
    return out


# ---------------------------------------------------------------- day brief
def _day_facts(d: date, hearings: Sequence[Hearing], petitions: Dict[str, Petition], flags: Sequence[Flag]):
    todays = [h for h in hearings if h.hearing_date == d]
    nums = sorted({h.petition_number for h in todays})
    by_type = dict(Counter(h.petition_type for h in todays))
    items = [f"{n} [{petitions[n].petition_type if n in petitions else '?'}] "
             f"{petitions[n].subject if n in petitions else '(no record)'}" for n in nums]
    day_flags = [f for f in flags if f.hearing_date == d or (f.petition_number in nums and f.hearing_date is None)]
    return todays, nums, by_type, items, day_flags


class TemplateBriefWriter:
    """No-LLM brief: counts and flags, no prose understanding."""
    name = "template"

    def write(self, d, hearings, petitions, flags) -> DayBrief:
        todays, nums, by_type, items, day_flags = _day_facts(d, hearings, petitions, flags)
        types = ", ".join(f"{v} {k}" for k, v in sorted(by_type.items()))
        summary = f"{len(nums)} matter(s) listed on {d:%a %d %b %Y} ({types or 'none'})."
        if day_flags:
            summary += f" {len(day_flags)} item(s) need a person's check before the hearing."
        return DayBrief(hearing_date=d, total=len(nums), by_type=by_type, summary=summary,
                        watch_items=[f"{f.petition_number or ''} {f.detail}".strip() for f in day_flags
                                     if f.severity == "check"])


class OpenAIBriefWriter:
    name = "openai-brief"

    def __init__(self, model: str = DEFAULT_MODEL, client=None):
        if client is None:
            client = make_client()
        self.client, self.model = client, model

    def write(self, d, hearings, petitions, flags) -> DayBrief:
        todays, nums, by_type, items, day_flags = _day_facts(d, hearings, petitions, flags)
        data = (f"Date: {d:%A %d %B %Y}\nCounts by type: {by_type}\nListed matters:\n- " + "\n- ".join(items)
                + "\nFlags:\n- " + ("\n- ".join(f"{f.petition_number}: {f.detail}" for f in day_flags) or "none"))
        res = _parse_client(self.client)(
            model=self.model, temperature=0, response_format=DayBrief,
            messages=[{"role": "system", "content": BRIEF_PROMPT}, {"role": "user", "content": data}])
        out = res.choices[0].message.parsed
        if out is None:
            return TemplateBriefWriter().write(d, hearings, petitions, flags)
        # the numbers come from the data, not the model
        out.hearing_date, out.total, out.by_type = d, len(nums), by_type
        return out


def get_brief_writer(prefer_llm: bool = True):
    if prefer_llm and os.environ.get("OPENAI_API_KEY"):
        try:
            return OpenAIBriefWriter()
        except Exception as e:
            print(f"LLM unavailable ({e}); using the template brief")
    return TemplateBriefWriter()
