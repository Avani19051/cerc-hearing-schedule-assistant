"""One call that runs the whole read -> check -> explain workflow.

Step                          Who
1 fetch + validate CCMAS      rule
2 read last order notes       AI (LLM) or rule baseline
3 listing vs order check      rule
4 connected matters           AI (embeddings) or TF-IDF
5 day briefs                  AI (LLM) or template
6 ask the schedule            AI agent with fixed tools, or offline patterns
7 RAG: ask the order sheets   AI (retrieval + LLM with checked quotes), or extractive
8 every flag -> a person      person (each order flag carries its order paragraph)
"""
from __future__ import annotations

from dataclasses import dataclass, field
from datetime import date
from typing import Dict, List, Optional

from .ccmas import CCMASClient, issues_to_flags, parse_hearings
from .checks import CheckSettings, run_all
from .llm import TemplateBriefWriter, extract_all, get_brief_writer, get_extractor
from .models import DayBrief, Flag, Hearing, NoteExtraction, Petition
from .orders import make_order_sheets
from .qa import ScheduleData, get_qa
from .rag import OrderIndex, attach_evidence, build_chunks, get_rag
from .sample_data import AS_OF, sample_month, sample_range
from .search import RelatedFinder


@dataclass
class Result:
    hearings: List[Hearing]
    petitions: Dict[str, Petition]
    notes: Dict[str, NoteExtraction]
    flags: List[Flag]
    groups: list
    briefs: Dict[date, DayBrief] = field(default_factory=dict)
    qa: object = None
    rag: object = None
    index: object = None
    used: Dict[str, str] = field(default_factory=dict)   # which engine ran each AI step


def run(payload: Optional[dict] = None, petitions: Optional[List[Petition]] = None,
        holidays=None, as_of: Optional[date] = None, prefer_llm: bool = True, use_embeddings: bool = True,
        ccmas_url: Optional[str] = None, hearing_type: str = "Tentative", month: int = 1, year: int = 2027,
        briefs: bool = True, order_sheets=None, months: int = 1, ai_budget: Optional[int] = 40) -> Result:
    """months: how many consecutive months to load, starting at month/year.
    ai_budget: most AI calls (note reading + day briefs) one run may make; the rest use the rule
    versions, so a long range never times out or eats the API quota. None = no cap."""
    # Sample data only when nothing real was given at all. Never mix real CCMAS data with
    # made-up petitions, holidays, dates or order sheets.
    use_samples = payload is None and petitions is None and not ccmas_url
    if payload is None and ccmas_url:
        days, y, m = [], year, month
        for _ in range(max(1, months)):                       # one CCMAS call per month, merged
            days += CCMASClient(ccmas_url).fetch(hearing_type, m, y).get("hearingMonthWiseBeanList") or []
            y, m = (y + 1, 1) if m == 12 else (y, m + 1)
        payload = {"hearingMonthWiseBeanList": days}
    if use_samples:
        if (year, month, months) == (2027, 1, 1):
            payload, petitions, s_holidays = sample_month()
            s_sheets, s_as_of = None, AS_OF
        else:
            payload, petitions, s_holidays, s_sheets, s_as_of = sample_range(year, month, months)
        holidays = holidays if holidays is not None else s_holidays
        as_of = as_of or s_as_of
        if order_sheets is None:
            order_sheets = s_sheets if s_sheets is not None else make_order_sheets()
    petitions = list(petitions or [])
    order_sheets = list(order_sheets or [])
    as_of = as_of or date.today()

    hearings, issues, _ = parse_hearings(payload)                          # 1 rule
    by_num = {p.petition_number: p for p in petitions}

    from . import llm as _llm
    _llm.LAST_LLM_ERROR.clear()
    extractor = get_extractor(prefer_llm)                                   # 2 AI
    notes = extract_all(extractor, petitions, as_of, budget=ai_budget)
    ai_calls = sum(1 for n in notes.values() if not n.evidence.startswith(("LLM failed", "AI budget"))) \
        if extractor.kind == "ai" else 0
    over_budget = sum(1 for n in notes.values() if n.evidence.startswith("AI budget"))
    llm_failed = any(n.evidence.startswith("LLM failed") for n in notes.values())

    finder = RelatedFinder(petitions, use_embeddings=use_embeddings)        # 4 AI
    groups = finder.groups()

    flags = run_all(hearings, by_num, notes, groups, issues_to_flags(issues), as_of,
                    CheckSettings(holidays=set(holidays or [])),
                    notes_by=extractor.kind, search_by="ai" if finder.backend != "tfidf" else "rule")  # 3 rule

    index = OrderIndex(build_chunks(order_sheets), use_embeddings=use_embeddings)   # 7 RAG index
    attach_evidence(flags, index)

    res = Result(hearings=hearings, petitions=by_num, notes=notes, flags=flags, groups=groups,
                 used={"notes": extractor.name + (" (LLM failed; baseline used)" if llm_failed else "")
                       + (f" (AI on {ai_calls}, rule baseline on {over_budget}: AI budget)" if over_budget else ""), "connected_matters": finder.backend, "order_index": index.backend},
                 index=index)
    if briefs:                                                               # 5 AI
        writer, fallback = get_brief_writer(prefer_llm), TemplateBriefWriter()
        res.used["briefs"] = writer.name
        if llm_failed and writer.name != fallback.name:   # the AI already failed this run: don't wait on it again
            writer = fallback
            res.used["briefs"] = "template (LLM failed earlier this run)"
        left = None if ai_budget is None else max(0, ai_budget - ai_calls)
        for d in sorted({h.hearing_date for h in hearings}):
            if writer is not fallback and left is not None:
                if left <= 0:                    # budget spent: template briefs for the remaining days
                    writer = fallback
                    res.used["briefs"] = res.used["briefs"] + " (then template: AI budget)"
                else:
                    left -= 1
            try:
                res.briefs[d] = writer.write(d, hearings, by_num, flags)
            except Exception as e:          # API down, no credits, bad key: never take the app down
                _llm.note_llm_error(e)
                res.briefs[d] = fallback.write(d, hearings, by_num, flags)
                res.used["briefs"] = f"template (LLM failed: {type(e).__name__})"
                writer = fallback               # stop calling the LLM for the remaining days
    if _llm.LAST_LLM_ERROR.get("reason"):
        res.used["ai_error"] = _llm.LAST_LLM_ERROR["reason"]
    res.rag = get_rag(index, prefer_llm)
    res.used["rag"] = res.rag.name
    res.qa = get_qa(ScheduleData(hearings, by_num, flags, finder, index), prefer_llm, today=as_of)   # 6 AI
    res.used["qa"] = res.qa.name
    return res
