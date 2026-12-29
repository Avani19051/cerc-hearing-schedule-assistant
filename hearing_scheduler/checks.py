"""Deterministic checks on the schedule. They never change a date: they raise flags,
and every flag says what a person should do.

What the tool decides on its own: only which flags to raise, by fixed rules below.
What a person decides: everything about the hearing itself.
"""
from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import dataclass, field
from datetime import date, timedelta
from typing import Dict, List, Sequence, Set

from .models import Flag, Hearing, NoteExtraction, Petition


@dataclass
class CheckSettings:
    holidays: Set[date] = field(default_factory=set)
    heavy_day: int = 8                 # info flag when a day has more matters than this
    repeated_adjournments: int = 3     # info flag at or above this count
    urgent_within_days: int = 7        # an urgent order not listed within this window gets a flag


def listing_vs_order(hearings: Sequence[Hearing], petitions: Dict[str, Petition],
                     notes: Dict[str, NoteExtraction], as_of: date,
                     s: CheckSettings) -> List[Flag]:
    """Does the date CCMAS shows agree with what the last order said?"""
    flags: List[Flag] = []
    listed: Dict[str, List[date]] = defaultdict(list)
    for h in hearings:
        listed[h.petition_number].append(h.hearing_date)

    for num, dates in listed.items():
        p, ex = petitions.get(num), notes.get(num)
        if p is None or ex is None:
            continue
        last = p.last_hearing
        for d in sorted(set(dates)):
            order = f"order of {last:%d %b %Y}" if last else "last order"
            if ex.action == "dispose":
                flags.append(Flag(kind="listing_vs_order", found_by="rule", hearing_date=d, petition_number=num,
                                  detail=f"Listed on {d:%d %b}, but the {order} says the matter was disposed.",
                                  human_action=f"Check the {order}. If the matter is disposed, remove the "
                                               f"{d:%d %b} listing in CCMAS; if not, correct the order record."))
            if ex.action == "reserve_order":
                flags.append(Flag(kind="listing_vs_order", found_by="rule", hearing_date=d, petition_number=num,
                                  detail=f"Listed on {d:%d %b}, but the {order} reserved orders.",
                                  human_action="Confirm with the bench whether a further hearing was directed; "
                                               "otherwise remove the listing."))
            if ex.not_before and d < ex.not_before:
                flags.append(Flag(kind="listing_vs_order", found_by="rule", hearing_date=d, petition_number=num,
                                  detail=f"Listed on {d:%d %b}, but the {order} says not before {ex.not_before:%d %b}.",
                                  human_action=f"Re-read the {order}. If the date in it is right, the listing needs "
                                               f"to be moved by the registry; if the order allows it, mark this checked."))
            try:
                due = last + timedelta(weeks=ex.after_weeks) if ex.after_weeks and last else None
            except OverflowError:           # absurd gap from a misread note: the unclear-order flag covers it
                due = None
            if due and d < due:
                flags.append(Flag(kind="listing_vs_order", found_by="rule", hearing_date=d, petition_number=num,
                                  detail=f"Listed on {d:%d %b}, but the {order} says after {ex.after_weeks} weeks "
                                         f"(on or after {due:%d %b}).",
                                  human_action=f"Re-read the {order}. If it says {ex.after_weeks} weeks, ask the "
                                               f"registry to re-list; if a later order changed it, update the order record."))
            if d in s.holidays:
                flags.append(Flag(kind="listing_vs_order", found_by="rule", hearing_date=d, petition_number=num,
                                  detail=f"Listed on {d:%d %b}, which is a notified holiday.",
                                  human_action="Confirm whether the Commission is sitting that day; if not, the registry re-lists."))

    # urgent orders that are not listed soon
    for num, ex in notes.items():
        if ex.urgent and num in petitions:
            first = min(listed.get(num, []), default=None)
            if first is None or first > as_of + timedelta(days=s.urgent_within_days):
                where = f"first listed {first:%d %b}" if first else "not listed this month"
                flags.append(Flag(kind="listing_vs_order", found_by="rule", petition_number=num, hearing_date=first,
                                  detail=f"The last order asks for urgent listing, but the matter is {where}.",
                                  human_action="Bring it to the registrar's notice for an early listing decision."))
    return flags


def unclear_orders(petitions: Dict[str, Petition], notes: Dict[str, NoteExtraction],
                   found_by: str = "ai") -> List[Flag]:
    out = []
    for num, ex in notes.items():
        if ex.needs_human or ex.action == "unknown":
            p = petitions.get(num)
            note = (p.notes if p else "") or "no note on file"
            out.append(Flag(kind="unclear_order", found_by=found_by, petition_number=num,
                            detail=f"The last order note needs a person to read it: \"{note[:90]}\"",
                            human_action="Read the full order sheet and record what it directs (next date rule, "
                                         "tagging, or no listing)."))
    return out


def day_load_and_history(hearings: Sequence[Hearing], petitions: Dict[str, Petition],
                         s: CheckSettings) -> List[Flag]:
    out = []
    per_day = Counter(h.hearing_date for h in hearings)
    for d, n in sorted(per_day.items()):
        if n > s.heavy_day:
            out.append(Flag(kind="heavy_day", found_by="rule", severity="info", hearing_date=d,
                            detail=f"{n} matters listed on {d:%d %b} (above {s.heavy_day}).",
                            human_action="Confirm the bench can take this many, or plan for part-heard matters."))
    for num in {h.petition_number for h in hearings}:
        p = petitions.get(num)
        if p and p.adjournments >= s.repeated_adjournments:
            out.append(Flag(kind="repeated_adjournment", found_by="rule", severity="info", petition_number=num,
                            detail=f"Adjourned {p.adjournments} times already.",
                            human_action="Note it in the bench brief; the bench may decide on further adjournments."))
    return out


def connected_matters(hearings: Sequence[Hearing], groups: Sequence[Set[str]],
                      petitions: Dict[str, Petition], found_by: str = "ai") -> List[Flag]:
    """Semantic search found these subjects to be about the same thing. Are they listed together?"""
    when: Dict[str, Set[date]] = defaultdict(set)
    for h in hearings:
        when[h.petition_number].add(h.hearing_date)
    out = []
    for g in groups:
        listed = {n: sorted(when[n]) for n in g if when.get(n)}
        days = {d for ds in listed.values() for d in ds}
        if len(listed) > 1 and len(days) > 1:
            desc = "; ".join(f"{n} on {', '.join(f'{d:%d %b}' for d in ds)}" for n, ds in sorted(listed.items()))
            out.append(Flag(kind="connected_matters", found_by=found_by, severity="check",
                            petition_number=sorted(listed)[0],
                            detail=f"Possibly connected matters listed on different days: {desc}.",
                            human_action="Check whether these should be tagged and heard together; if yes, ask the "
                                         "registry to list them on one day."))
    return out


def run_all(hearings, petitions: Dict[str, Petition], notes: Dict[str, NoteExtraction], groups,
            parse_flags: List[Flag], as_of: date, s: CheckSettings,
            notes_by: str = "ai", search_by: str = "ai") -> List[Flag]:
    flags = (list(parse_flags)
             + listing_vs_order(hearings, petitions, notes, as_of, s)
             + unclear_orders(petitions, notes, notes_by)
             + connected_matters(hearings, groups, petitions, search_by)
             + day_load_and_history(hearings, petitions, s))
    order = {"check": 0, "info": 1}
    return sorted(flags, key=lambda f: (order[f.severity], f.hearing_date or date.max, f.kind))
