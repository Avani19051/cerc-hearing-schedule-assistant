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

WORD_NUM = {"one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6, "seven": 7, "eight": 8, "nine": 9,
            "ten": 10, "eleven": 11, "twelve": 12, "fifteen": 15, "twenty": 20}
MAX_WEEKS = 104          # longer than two years is almost certainly a typo: a person should read it
MONTHS = {m: i for i, m in enumerate(["january", "february", "march", "april", "may", "june", "july", "august",
                                      "september", "october", "november", "december"], 1)}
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


def is_api_error(e: Exception) -> bool:
    """True for failures of the API itself (no credits, bad key, network, server down).
    A single malformed reply is not one of these: the next question can still use the LLM."""
    if isinstance(e, (ConnectionError, TimeoutError)):
        return True
    names = {c.__name__ for c in type(e).__mro__}     # works whichever OpenAI-compatible SDK version is installed
    return bool(names & {"APIError", "APIConnectionError", "APITimeoutError", "RateLimitError",
                         "AuthenticationError", "PermissionDeniedError", "NotFoundError", "InternalServerError",
                         "APIStatusError"})


_SECRET = re.compile(r"(sk-[A-Za-z0-9_-]{6,}|AIza[0-9A-Za-z_-]{10,}|AQ\.[0-9A-Za-z_.-]{10,}|Bearer\s+\S+)")
LAST_LLM_ERROR: dict = {}


def error_reason(e: Exception) -> str:
    """Short, safe description of an API failure for the screen: type + the provider's own message,
    with anything that looks like a key removed."""
    msg = getattr(e, "message", None) or str(e)
    body = getattr(e, "body", None)
    if isinstance(body, dict):
        inner = body.get("error", body)
        if isinstance(inner, dict) and inner.get("message"):
            msg = inner["message"]
    elif isinstance(body, list) and body and isinstance(body[0], dict):
        inner = body[0].get("error", body[0])
        if isinstance(inner, dict) and inner.get("message"):
            msg = inner["message"]
    msg = _SECRET.sub("[key hidden]", " ".join(str(msg).split()))
    return f"{type(e).__name__}: {msg[:220]}" if msg else type(e).__name__


def note_llm_error(e: Exception) -> None:
    LAST_LLM_ERROR.setdefault("reason", error_reason(e))


def make_client():
    """No SDK retries and a 20 s timeout. The SDK would retry a 429 'quota exceeded' and wait up to a
    minute each time, which made the app look frozen. Busy-server errors get one quick retry instead
    (see _with_retry); everything else falls back to the rule version at once."""
    from openai import OpenAI
    return OpenAI(max_retries=0, timeout=llm_timeout())


def is_local_model() -> bool:
    """Ollama / LM Studio etc. on this machine: slower per call, no quota."""
    base = os.environ.get("OPENAI_BASE_URL", "")
    return any(h in base for h in ("localhost", "127.0.0.1", "0.0.0.0", "host.docker.internal"))


def llm_timeout() -> float:
    """20 s for cloud APIs; 180 s for a local model, whose first call also loads it into memory."""
    return float(os.environ.get("LLM_TIMEOUT", 180 if is_local_model() else 20))


def no_think(prompt: str, model: str = "") -> str:
    """Qwen3-style models think at length before answering; the /no_think switch turns that off,
    which makes a local model several times faster on these short extraction tasks."""
    return prompt + "\n/no_think" if "qwen3" in (model or "").lower() else prompt


RETRY_ONCE = {"InternalServerError", "APITimeoutError", "ServiceUnavailableError"}   # 500/503/timeout: busy


def _with_retry(fn, wait: float = 2.0):
    def call(*args, **kwargs):
        try:
            return fn(*args, **kwargs)
        except Exception as e:
            if type(e).__name__ not in RETRY_ONCE:     # quota, bad key, bad model: retrying can't help
                raise
            import time
            time.sleep(wait)
            return fn(*args, **kwargs)
    return call


def _parse_client(client):
    completions = client.chat.completions
    return _with_retry(getattr(completions, "parse", None) or client.beta.chat.completions.parse)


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

        if re.search(r"(?<!not )(?<!un)\bdisposed\b", low):
            action = "dispose"
        elif re.search(r"orders? (is |are )?reserved|reserved for orders?", low):
            action = "reserve_order"
        elif re.search(r"adjourn|seeks? time|sought time", low):
            action = "adjourn"
        elif re.search(r"\blist\b", low):
            action = "list_for_hearing"
        else:
            action = "unknown"

        unsure = False                      # something the note says that we could not read safely
        after = None
        m = re.search(r"after (\d+|" + "|".join(WORD_NUM) + r") weeks?", low)
        if m:
            after = int(m.group(1)) if m.group(1).isdigit() else WORD_NUM[m.group(1)]
            if after > MAX_WEEKS:
                after, unsure = None, True
        elif re.search(r"after \w+ weeks?", low):
            unsure = True                   # "after ninety weeks": a gap we can't read

        not_before = None
        m2 = re.search(r"not before (\d{1,2})[./-](\d{1,2})[./-](\d{4}|\d{2})\b", low)
        m3 = re.search(r"not before (\d{1,2})(?:st|nd|rd|th)? (" + "|".join(MONTHS) + r"),? (\d{4})", low)
        try:
            if m2:
                y = int(m2.group(3)) + (2000 if len(m2.group(3)) == 2 else 0)
                not_before = date(y, int(m2.group(2)), int(m2.group(1)))
            elif m3:
                not_before = date(int(m3.group(3)), MONTHS[m3.group(2)], int(m3.group(1)))
        except ValueError:
            not_before = None               # e.g. 31.02.2027: impossible, so a person must read the order
        if "not before" in low and not_before is None:
            unsure = True

        if re.search(r"(request of|counsel for|on behalf of) the petitioner|petitioner (seeks|sought)", low):
            by = "petitioner"
        elif re.search(r"respondents? (seeks?|sought)|(request of|counsel for|on behalf of) the respondent", low):
            by = "respondent"
        elif "commission" in low:
            by = "commission"
        else:
            by = "unknown"

        vague = bool(re.search(r"sine die|settlement|convenience|tag with|connected matters", low))
        ev = m.group(0) if m else (m2.group(0) if m2 else (m3.group(0) if m3 else t[:60]))
        return NoteExtraction(action=action, not_before=not_before, after_weeks=after, requested_by=by,
                              urgent=bool(re.search(r"(?<!not )\b(urgent|priority)", low)),
                              needs_human=vague or unsure or action == "unknown", evidence=ev)


class OpenAIExtractor:
    """LLM with structured outputs: the reply must parse as NoteExtraction or it is rejected."""
    name = "openai-structured"
    kind = "ai"

    def __init__(self, model: str = DEFAULT_MODEL, client=None):
        if client is None:
            client = make_client()
        self.client, self.model = client, model

    def extract(self, note: str, as_of: Optional[date] = None) -> NoteExtraction:
        msgs = [{"role": "system", "content": no_think(NOTE_PROMPT, self.model)},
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


class BudgetSpent(Exception):
    """The run used its allowance of AI calls; the rest go to the rule baseline (no waiting, no quota)."""


def extract_all(extractor, petitions: Sequence[Petition], as_of: Optional[date] = None,
                fallback=None, budget: Optional[int] = None) -> Dict[str, NoteExtraction]:
    """Read every note. If the LLM fails on one note, that note uses the baseline and is marked
    for a person to read, so a failure never turns into a silent wrong answer.
    `budget` caps the AI calls in one run, so a long date range can't time out or burn the quota."""
    fallback = fallback or RegexExtractor()
    out, dead = {}, None
    used = 0
    for p in petitions:
        try:
            if dead:                     # the LLM already failed once this run: don't keep paying the wait
                raise dead
            if getattr(extractor, "kind", "rule") == "ai" and budget is not None:
                if used >= budget:
                    ex = fallback.extract(p.notes, as_of)
                    ex.evidence = f"AI budget for this run used; baseline used: {ex.evidence}"
                    out[p.petition_number] = ex
                    continue
                used += 1
            out[p.petition_number] = extractor.extract(p.notes, as_of)
        except Exception as e:
            if dead is None:
                note_llm_error(e)
            dead = dead or e
            ex = fallback.extract(p.notes, as_of)   # the baseline's own "needs a person" judgement stands
            ex.evidence = f"LLM failed ({type(e).__name__}); baseline used: {ex.evidence}"
            out[p.petition_number] = ex
    return out


# ---------------------------------------------------------------- day brief
_DAY_INDEX: dict = {}


def _day_index(hearings: Sequence[Hearing], flags: Sequence[Flag]):
    """Group hearings and flags once per month instead of scanning everything for every day
    (the load test showed 18.7 s for briefs at 50,000 petitions with the old per-day scan)."""
    c = _DAY_INDEX.get("last")
    if not (c and c[0] is hearings and c[1] is flags and c[2] == (len(hearings), len(flags))):
        by_day, flags_by_day, undated = {}, {}, {}
        for h in hearings:
            by_day.setdefault(h.hearing_date, []).append(h)
        for f in flags:
            if f.hearing_date is not None:
                flags_by_day.setdefault(f.hearing_date, []).append(f)
            elif f.petition_number:
                undated.setdefault(f.petition_number, []).append(f)
        # holding the lists themselves (not just their ids) means a new list can never be mistaken for this one
        _DAY_INDEX["last"] = (hearings, flags, (len(hearings), len(flags)), (by_day, flags_by_day, undated))
    return _DAY_INDEX["last"][3]


def _day_facts(d: date, hearings: Sequence[Hearing], petitions: Dict[str, Petition], flags: Sequence[Flag]):
    by_day, flags_by_day, undated = _day_index(hearings, flags)
    todays = by_day.get(d, [])
    nums = sorted({h.petition_number for h in todays})
    by_type = dict(Counter(h.petition_type for h in todays))
    items = [f"{n} [{petitions[n].petition_type if n in petitions else '?'}] "
             f"{petitions[n].subject if n in petitions else '(no record)'}" for n in nums]
    day_flags = list(flags_by_day.get(d, [])) + [f for n in nums for f in undated.get(n, [])]
    order = {id(f): i for i, f in enumerate(flags)}           # same order as before
    day_flags.sort(key=lambda f: order[id(f)])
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
            messages=[{"role": "system", "content": no_think(BRIEF_PROMPT, self.model)}, {"role": "user", "content": data}])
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
