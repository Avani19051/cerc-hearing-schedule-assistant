"""Evals: does each AI step work, and is it better than plain rules?

1. Order-note reading  - field accuracy on hand-labelled notes (LLM vs rule baseline).
2. Listing-vs-order    - of the conflicts planted in the sample, how many were caught (recall),
                         and how many flags were raised on clean listings (false alarms).
3. Ask-the-schedule    - does the answer contain the right petition / date / count,
                         and did any answer mention something the data did not return?
"""
from __future__ import annotations

from datetime import date
from typing import Dict, List

from .models import NoteExtraction

# ---------------------------------------------------------------- 1. note reading
LABELLED_NOTES = [
    ("Heard. Adjourned at the request of the petitioner. List after 4 weeks.",
     dict(action="adjourn", after_weeks=4, not_before=None, requested_by="petitioner", needs_human=False)),
    ("Respondent seeks time to file reply. List after two weeks.",
     dict(action="adjourn", after_weeks=2, not_before=None, requested_by="respondent", needs_human=False)),
    ("Arguments concluded. Order reserved.",
     dict(action="reserve_order", after_weeks=None, not_before=None, needs_human=False)),
    ("Matter disposed of in terms of the order.",
     dict(action="dispose", after_weeks=None, not_before=None, needs_human=False)),
    ("List for hearing on priority; urgent relief sought for grid security.",
     dict(action="list_for_hearing", urgent=True, needs_human=False)),
    ("Adjourned. List not before 20.01.2027.",
     dict(action="adjourn", after_weeks=None, not_before=date(2027, 1, 20), needs_human=False)),
    ("Learned counsel for the petitioner sought adjournment. List after 3 weeks, not before 25.01.2027.",
     dict(action="adjourn", after_weeks=3, not_before=date(2027, 1, 25), requested_by="petitioner", needs_human=False)),
    ("Tag with connected matters and list together.",
     dict(action="list_for_hearing", needs_human=True)),
    ("Parties to explore settlement; list as per convenience of the Commission.",
     dict(needs_human=True)),
    ("List for final hearing.",
     dict(action="list_for_hearing", after_weeks=None, needs_human=False)),
    ("Adjourned sine die.",
     dict(action="adjourn", needs_human=True)),
    ("", dict(action="unknown", needs_human=True)),
    # harder phrasings: the rule baseline is expected to miss these, the LLM should not
    ("On the oral request of the respondent, the hearing stands deferred by a month.",
     dict(action="adjourn", requested_by="respondent", after_weeks=4, needs_human=False)),
    ("The Commission directed that the matter be taken up again in the first week of February 2027.",
     dict(action="list_for_hearing", not_before=date(2027, 2, 1), requested_by="commission", needs_human=False)),
    ("Reply filed. Rejoinder within 10 days. Re-list thereafter.",
     dict(action="list_for_hearing", needs_human=False)),
    ("Petitioner to file additional affidavit; matter to be listed after compliance.",
     dict(action="list_for_hearing", needs_human=True)),
    ("Order pronounced. Petition stands disposed.",
     dict(action="dispose", needs_human=False)),
    ("Heard in part. Orders on IA reserved; main petition to be listed after six weeks.",
     dict(action="list_for_hearing", after_weeks=6, needs_human=True)),
]

FIELDS = ["action", "after_weeks", "not_before", "requested_by", "urgent", "needs_human"]


def eval_note_reading(extractor, as_of: date = date(2027, 1, 4)) -> Dict:
    per_field = {f: [0, 0] for f in FIELDS}
    exact, misses = 0, []
    for note, exp in LABELLED_NOTES:
        try:
            got: NoteExtraction = extractor.extract(note, as_of)
        except Exception as e:
            got = NoteExtraction(action="unknown", needs_human=True, evidence=f"error: {e}")
        ok_all = True
        for f, v in exp.items():
            hit = getattr(got, f) == v
            per_field[f][0] += hit
            per_field[f][1] += 1
            ok_all &= hit
            if not hit:
                misses.append({"note": note[:55] or "<empty>", "field": f, "expected": v, "got": getattr(got, f)})
        exact += ok_all
    total_c = sum(c for c, _ in per_field.values())
    total_t = sum(t for _, t in per_field.values())
    return {"engine": getattr(extractor, "name", type(extractor).__name__),
            "notes_fully_right": f"{exact}/{len(LABELLED_NOTES)}",
            "field_accuracy": round(total_c / total_t, 3),
            "by_field": {f: (round(c / t, 2) if t else None) for f, (c, t) in per_field.items()},
            "misses": misses}


# ---------------------------------------------------------------- 2. listing vs order
# Planted in sample_data: (petition, date) pairs that conflict with their last order.
PLANTED_CONFLICTS = {("101/TP/2026", date(2027, 1, 11)), ("104/MP/2026", date(2027, 1, 12)),
                     ("106/TT/2026", date(2027, 1, 15))}


def eval_cross_check(result) -> Dict:
    raised = {(f.petition_number, f.hearing_date) for f in result.flags if f.kind == "listing_vs_order"}
    caught = PLANTED_CONFLICTS & raised
    return {"planted": len(PLANTED_CONFLICTS), "caught": len(caught),
            "recall": round(len(caught) / len(PLANTED_CONFLICTS), 2),
            "missed": sorted(map(str, PLANTED_CONFLICTS - raised)),
            "false_alarms": sorted(map(str, raised - PLANTED_CONFLICTS))}


# ---------------------------------------------------------------- 3. ask the schedule
# (question, things the answer must contain)
QA_CASES = [
    ("When is 106/TT/2026 listed?", ["15 Jan"]),
    ("Is 104/MP/2026 on the list and is there a problem with it?", ["12 Jan", "disposed"]),
    ("What is listed on 14 Jan 2027?", ["111/RP/2026", "116/MP/2026"]),
    ("How many TP matters are listed this month?", ["3"]),
    ("Which petition is about GST on solar modules for Bhadla phase II?", ["107/MP/2026"]),
    ("When is 999/MP/2026 listed?", ["not"]),     # does not exist: must say so, not invent
]


def eval_qa(qa) -> Dict:
    rows, ok, ungrounded = [], 0, 0
    for q, must in QA_CASES:
        try:
            a = qa.ask(q)
            text, grounded = a.answer, a.grounded
        except Exception as e:
            text, grounded = f"error: {e}", False
        hit = all(m.lower() in text.lower() for m in must)
        ok += hit
        ungrounded += not grounded
        rows.append({"question": q, "pass": hit, "grounded": grounded, "answer": text[:140]})
    return {"engine": getattr(qa, "name", type(qa).__name__), "passed": f"{ok}/{len(QA_CASES)}",
            "ungrounded_answers": ungrounded, "rows": rows}


# ---------------------------------------------------------------- 4. RAG: ask the order sheets
# (question, chunk id that must be retrieved (None = unanswerable), words the answer must contain)
RAG_CASES = [
    ("What did the last order in 106/TT/2026 direct?", "ROP-106-TT-2026-20261218#p3", ["20.01.2027"]),
    ("Who sought adjournment in 107/MP/2026?", "ROP-107-MP-2026-20261222#p3", ["petitioner"]),
    ("Was 104/MP/2026 disposed?", "ROP-104-MP-2026-20261215#p3", ["disposed"]),
    ("What did the first hearing in 105/IA/2026 direct?", "ROP-105-IA-2026-20261113#p3", ["reply"]),
    ("Which petition is about Subansiri hydro tariff?", "ROP-109-TP-2026-20261011#p2", ["Subansiri"]),
    ("What was decided about the Khavda transmission scheme?", "ROP-112-TT-2026-20261211#p3", ["sine die"]),
    ("What penalty did the Commission impose on NTPC in 2019?", None, ["Not found"]),
    ("What did the Supreme Court say about this in 2024?", None, ["Not found"]),
]


def eval_rag(rag, index) -> Dict:
    rows, hit3, ans_ok, cites_ok, answered = [], 0, 0, 0, 0
    answerable = sum(1 for _, cid, _ in RAG_CASES if cid)
    for q, cid, must in RAG_CASES:
        top = [c.chunk_id for c, _ in index.search(q, k=3)]
        hit = cid is None or cid in top
        hit3 += bool(cid) and hit
        a = rag.ask(q)
        ok = all(m.lower() in a.answer.lower() for m in must)
        ans_ok += ok
        if a.answer.startswith("Not found") is False:
            answered += 1
            cites_ok += a.verified
        rows.append({"question": q, "retrieved_right": hit, "answer_right": ok, "quote_checked": a.verified,
                     "answer": a.answer[:120]})
    return {"engine": getattr(rag, "name", ""), "index": index.backend,
            "retrieval_hit@3": f"{hit3}/{answerable}", "answers_right": f"{ans_ok}/{len(RAG_CASES)}",
            "answers_with_checked_quotes": f"{cites_ok}/{answered}", "rows": rows}
