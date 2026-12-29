"""Synthetic, CCMAS-shaped sample data so the notebook runs outside CERC's network.

Nothing here is real CERC data. Petition numbers, subjects and notes are made up,
but the JSON has the same shape as the tentativeHearingSearch response v1 read.
It deliberately contains the problems the tool should catch:
- messy records: a broken date, a missing petition type, a missing subtotal, a duplicate
- listings that conflict with the last order (listed too early, listed though disposed)
- connected matters (same subject) listed on different days
"""
from __future__ import annotations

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


def make_petitions() -> List[Petition]:
    out = []
    for i, (t, subj, note, adj, _listed, last) in enumerate(ROWS):
        out.append(Petition(
            petition_number=f"{101 + i}/{t or 'MP'}/2026",
            petition_type=t if t else "UNKNOWN",
            subject=subj, filed_on=date(2026, 3, 1) + timedelta(days=11 * i),
            last_hearing=last, adjournments=adj, notes=note))
    return out


def _ccmas_date(d: date) -> str:
    return d.strftime("%a %b %d 00:00:00 IST %Y")


def make_ccmas_payload() -> dict:
    """tentativeHearingSearch-shaped payload for January 2027, including messy records."""
    by_day: Dict[date, list] = defaultdict(list)
    for i, (t, _s, _n, _a, listed, _l) in enumerate(ROWS):
        if listed:
            by_day[listed].append({"petitionTypeCode": t, "petitionNumber": f"{101 + i}/{t or 'MP'}/2026"})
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
    days.append({"tentativeHearingDate": "2027-01-28",            # wrong date format
                 "hearingDateBeanList": [{"petitionTypeCode": "MP", "petitionCount": 1}],
                 "petitionNumberBeanList": [{"petitionTypeCode": "MP", "petitionNumber": "190/MP/2026"}],
                 "petitionSubTotal": 1})
    days[1].pop("petitionSubTotal")                                  # missing subtotal (v1 fallback case)
    dup = next(x for x in days if x["tentativeHearingDate"].startswith("Thu Jan 14"))
    dup["petitionNumberBeanList"].append(dict(dup["petitionNumberBeanList"][0]))   # duplicate listing
    dup["petitionSubTotal"] = len(dup["petitionNumberBeanList"])
    return {"hearingMonthWiseBeanList": days}


def sample_month() -> Tuple[dict, List[Petition], List[date]]:
    return make_ccmas_payload(), make_petitions(), HOLIDAYS_2027
