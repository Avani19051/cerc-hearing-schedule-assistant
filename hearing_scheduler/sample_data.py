"""Synthetic, CCMAS-shaped sample data so the notebook runs outside CERC's network.

Nothing here is real CERC data. Petition numbers, subjects and notes are made up,
but the JSON has the same shape as the tentativeHearingSearch response v1 read.
It deliberately contains the problems the tool should catch:
- messy records: a broken date, a missing petition type, a missing subtotal, a duplicate
- listings that conflict with the last order (listed too early, listed though disposed)
- connected matters (same subject) listed on different days
"""
from __future__ import annotations

import re
from collections import defaultdict
from datetime import date, timedelta
from typing import Dict, List, Tuple

from .models import Petition

AS_OF = date(2027, 1, 4)
HOLIDAYS_2027 = [date(2027, 1, 26), date(2027, 3, 22), date(2027, 8, 15), date(2027, 10, 2), date(2027, 12, 25)]

# (type, subject, note, adjournments, listed_on, last_hearing)
# listed_on is what CCMAS shows. Rows marked CONFLICT break their own last order on purpose.
ROWS = [
    ("TP", "Determination of transmission tariff for 2024-29 for 765 kV Agra-Gwalior line",
     "Heard. Adjourned at the request of the petitioner. List after 4 weeks.", 1,
     date(2027, 1, 11), date(2026, 12, 21)),                                   # CONFLICT: 4 weeks -> 18 Jan
    ("MP", "Recovery of late payment surcharge from Haryana discom",
     "Respondent seeks time to file reply. List after two weeks.", 0,
     date(2027, 1, 7), date(2026, 12, 21)),
    ("RP", "Review of order dated 12.08.2026 on change in law compensation for wind project",
     "Arguments concluded. Order reserved.", 2,
     None, date(2026, 12, 14)),
    ("MP", "Approval of deviation settlement charges for Talcher generating station",
     "Matter disposed of in terms of the order.", 0,
     date(2027, 1, 12), date(2026, 12, 15)),                                   # CONFLICT: disposed but listed
    ("IA", "Interim relief against disconnection of solar park connectivity",
     "List for hearing on priority; urgent relief sought for grid security.", 0,
     date(2027, 1, 6), date(2026, 12, 30)),
    ("TT", "Truing up of transmission tariff for 2019-24 for Rajasthan substation assets",
     "Adjourned. List not before 20.01.2027.", 1,
     date(2027, 1, 15), date(2026, 12, 18)),                                   # CONFLICT: before 20 Jan
    ("MP", "Compensation for change in law due to GST on solar modules - Bhadla phase II",
     "Learned counsel for the petitioner sought adjournment. List after 3 weeks, not before 25.01.2027.", 3,
     date(2027, 1, 27), date(2026, 12, 22)),
    ("MP", "Compensation for change in law due to GST on solar modules - Bhadla phase III",
     "List for final hearing.", 0,
     date(2027, 1, 13), date(2026, 12, 16)),                                   # connected with row 6, other day
    ("TP", "Approval of tariff for Subansiri hydro generating station for 2024-29",
     "Tag with connected matters and list together.", 0,
     date(2027, 1, 19), date(2026, 12, 9)),
    ("MP", "Dispute over scheduling and despatch of solar power by state load despatch centre",
     "Parties to explore settlement; list as per convenience of the Commission.", 1,
     date(2027, 1, 21), date(2026, 12, 10)),
    ("RP", "Review of order on relaxation of norms for Dadri thermal station",
     "List for final hearing.", 4,
     date(2027, 1, 14), date(2026, 12, 17)),
    ("TT", "Adoption of tariff discovered through competitive bidding for Khavda transmission scheme",
     "Adjourned sine die.", 0,
     date(2027, 1, 20), date(2026, 12, 11)),
    ("MP", "Implementation of ancillary services and reserve shutdown compensation for Sipat",
     "Heard. List after 2 weeks.", 0,
     date(2027, 1, 7), date(2026, 12, 23)),
    ("", "Grant of general network access to Rewa ultra mega solar park",
     "List after 3 weeks.", 0,
     date(2027, 1, 18), date(2026, 12, 24)),                                   # missing type in CCMAS
    ("TP", "Determination of transmission tariff for 2024-29 for 765 kV Agra-Gwalior line second circuit",
     "List for final hearing.", 0,
     date(2027, 1, 22), date(2026, 12, 21)),                                   # connected with row 0, other day
    ("MP", "Recovery of transmission charges from Punjab state utility",
     "Heard. Adjourned. List after 3 weeks.", 2,
     date(2027, 1, 14), date(2026, 12, 21)),
]


def _pnum(i: int, t: str, base: int = 101, year: int = 2026) -> str:
    return f"{base + i}/{t or 'MP'}/{year}"


def make_petitions(rows=None, base: int = 101, shift: timedelta = timedelta(0)) -> List[Petition]:
    out = []
    for i, (t, subj, note, adj, _listed, last) in enumerate(rows or ROWS):
        filed = date(2026, 3, 1) + timedelta(days=11 * i) + shift
        out.append(Petition(
            petition_number=_pnum(i, t, base, (date(2026, 3, 1) + shift).year),
            petition_type=t if t else "UNKNOWN",
            subject=subj, filed_on=filed,
            last_hearing=last, adjournments=adj, notes=note))
    return out


def _ccmas_date(d: date) -> str:
    return d.strftime("%a %b %d 00:00:00 IST %Y")


def make_ccmas_payload(rows=None, base: int = 101, shift: timedelta = timedelta(0)) -> dict:
    """tentativeHearingSearch-shaped payload for January 2027 (or a shifted copy), including messy records."""
    pyear = (date(2026, 3, 1) + shift).year
    by_day: Dict[date, list] = defaultdict(list)
    for i, (t, _s, _n, _a, listed, _l) in enumerate(rows or ROWS):
        if listed:
            by_day[listed].append({"petitionTypeCode": t, "petitionNumber": _pnum(i, t, base, pyear)})
    days = []
    for d in sorted(by_day):
        ps = by_day[d]
        counts: Dict[str, int] = {}
        for p in ps:
            counts[p["petitionTypeCode"] or "UNKNOWN"] = counts.get(p["petitionTypeCode"] or "UNKNOWN", 0) + 1
        days.append({"tentativeHearingDate": _ccmas_date(d),
                     "hearingDateBeanList": [{"petitionTypeCode": k, "petitionCount": v} for k, v in counts.items()],
                     "petitionNumberBeanList": ps, "petitionSubTotal": len(ps)})
    # extra messy records seen in real exports
    days.append({"tentativeHearingDate": f"{date(2027, 1, 28) + shift:%Y-%m-%d}",   # wrong date format
                 "hearingDateBeanList": [{"petitionTypeCode": "MP", "petitionCount": 1}],
                 "petitionNumberBeanList": [{"petitionTypeCode": "MP", "petitionNumber": f"{base + 89}/MP/{pyear}"}],
                 "petitionSubTotal": 1})
    days[1].pop("petitionSubTotal")                                  # missing subtotal (v1 fallback case)
    dup_day = _ccmas_date(date(2027, 1, 14) + shift)[:10]
    dup = next(x for x in days if x["tentativeHearingDate"].startswith(dup_day))
    dup["petitionNumberBeanList"].append(dict(dup["petitionNumberBeanList"][0]))   # duplicate listing
    dup["petitionSubTotal"] = len(dup["petitionNumberBeanList"])
    return {"hearingMonthWiseBeanList": days}


def sample_month() -> Tuple[dict, List[Petition], List[date]]:
    return make_ccmas_payload(), make_petitions(), HOLIDAYS_2027


# ---------------------------------------------------------------- any month, any range
TEMPLATE_MONTH = date(2027, 1, 1)
_DMY = re.compile(r"\b(\d{2})\.(\d{2})\.(\d{4})\b")


def national_holidays(years) -> List[date]:
    """Fixed national holidays (Republic Day, Independence Day, Gandhi Jayanti, Christmas) for each year."""
    out = []
    for y in years:
        out += [date(y, 1, 26), date(y, 8, 15), date(y, 10, 2), date(y, 12, 25)]
    return out


def _shift_text(text: str, shift: timedelta) -> str:
    def f(m):
        try:
            return f"{date(int(m[3]), int(m[2]), int(m[1])) + shift:%d.%m.%Y}"
        except ValueError:
            return m[0]
    return _DMY.sub(f, text or "")


def month_shift(year: int, month: int) -> timedelta:
    """Whole weeks from January 2027 to the target month, so weekdays stay weekdays."""
    days = (date(year, month, 1) - TEMPLATE_MONTH).days
    return timedelta(weeks=round(days / 7))


def month_base(year: int, month: int) -> int:
    """Petition serial base for a month: different months get different petition numbers."""
    return 101 + 20 * ((year * 12 + month - 1) % 48)


def shifted_rows(year: int, month: int):
    sh = month_shift(year, month)
    return [(t, _shift_text(s, sh), _shift_text(n, sh), a, (l + sh) if l else l, (h + sh) if h else h)
            for (t, s, n, a, l, h) in ROWS], sh


def sample_range(year: int, month: int, months: int = 1):
    """Synthetic data for `months` consecutive months starting at year/month.
    Returns (payload, petitions, holidays, order_sheets, as_of). Nothing here is real CERC data."""
    from .orders import make_order_sheets
    days, petitions, sheets, years = [], [], [], set()
    y, m = year, month
    as_of = None
    for _ in range(max(1, months)):
        rows, sh = shifted_rows(y, m)
        base = month_base(y, m)
        days += make_ccmas_payload(rows, base, sh)["hearingMonthWiseBeanList"]
        petitions += make_petitions(rows, base, sh)
        sheets += make_order_sheets(rows, base, sh)
        as_of = as_of or (AS_OF + sh)
        years |= {y, (date(y, m, 1) + timedelta(days=40)).year}
        y, m = (y + 1, 1) if m == 12 else (y, m + 1)
    return {"hearingMonthWiseBeanList": days}, petitions, national_holidays(sorted(years)), sheets, as_of
