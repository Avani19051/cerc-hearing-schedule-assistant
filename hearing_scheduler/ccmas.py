"""Read hearing lists from CERC's case system (CCMAS).

v1 called the API once, with no timeout, and quietly skipped any day whose
date it could not read. v2 retries with a timeout, validates every record,
and returns the records it could not use as ParseIssues so a person sees them.
"""
from __future__ import annotations

import re
import time
from collections import Counter
from datetime import datetime
from typing import Dict, List, Optional, Tuple

import requests

from .models import Hearing, ParseIssue

KNOWN_TYPES = {"MP", "TP", "RP", "IA", "TT"}


class CCMASClient:
    def __init__(self, base_url: str, timeout: float = 10.0, retries: int = 3, backoff: float = 1.5,
                 session: Optional[requests.Session] = None):
        self.base_url = base_url.rstrip("/")
        self.timeout = timeout
        self.retries = retries
        self.backoff = backoff
        self.session = session or requests.Session()

    def fetch(self, hearing_type: str, month: int, year: int) -> dict:
        url = f"{self.base_url}/{hearing_type}/{month}/{year}"
        last_err: Optional[Exception] = None
        for attempt in range(1, self.retries + 1):
            try:
                res = self.session.get(url, timeout=self.timeout)
                if res.status_code == 200:
                    return res.json()
                if 400 <= res.status_code < 500:          # our request is wrong: retrying will not help
                    raise RuntimeError(f"CCMAS returned {res.status_code} for {url}")
                last_err = RuntimeError(f"CCMAS returned {res.status_code}")
            except (requests.ConnectionError, requests.Timeout) as e:
                last_err = e
            time.sleep(self.backoff ** attempt)
        raise RuntimeError(f"CCMAS unreachable after {self.retries} tries: {last_err}")


def parse_ccmas_date(raw: str):
    """'Mon Aug 04 00:00:00 IST 2025' -> date. Drops the timezone word, like v1."""
    parts = raw.split()
    if len(parts) < 5:
        raise ValueError("too few parts")
    return datetime.strptime(" ".join(parts[:4]) + " " + parts[-1], "%a %b %d %H:%M:%S %Y").date()


def parse_hearings(payload: dict) -> Tuple[List[Hearing], List[ParseIssue], Dict[str, int]]:
    """Turn a CCMAS month payload into Hearing rows.

    Returns (hearings, issues, reported_totals) where reported_totals maps
    ISO date -> the subtotal CCMAS claimed, so we can check it against what we parsed.
    """
    hearings: List[Hearing] = []
    issues: List[ParseIssue] = []
    reported: Dict[str, int] = {}

    days = (payload or {}).get("hearingMonthWiseBeanList")
    if days is None:
        return [], [ParseIssue(raw=str(payload)[:200], problem="no hearingMonthWiseBeanList in response")], {}

    for day in days:
        raw_date = day.get("tentativeHearingDate", "")
        try:
            d = parse_ccmas_date(raw_date)
        except Exception:
            n = len(day.get("petitionNumberBeanList") or [])
            issues.append(ParseIssue(raw=raw_date or "<empty>", problem=f"unreadable date; {n} petition(s) not placed"))
            continue

        for p in day.get("petitionNumberBeanList") or []:
            num = (p.get("petitionNumber") or "").strip()
            code = (p.get("petitionTypeCode") or "").strip().upper()
            if not num:
                issues.append(ParseIssue(raw=str(p), problem=f"{d}: petition with no number"))
                continue
            if code not in KNOWN_TYPES:
                issues.append(ParseIssue(raw=num, problem=f"{d}: unknown petition type '{code or '-'}'"))
                code = "UNKNOWN"
            hearings.append(Hearing(hearing_date=d, petition_number=num, petition_type=code))

        sub = day.get("petitionSubTotal")
        if sub is None:  # same fallback as v1, but recorded
            sub = sum(h.get("petitionCount", 0) for h in day.get("hearingDateBeanList") or [])
        reported[d.isoformat()] = int(sub)

    # cross-check: does what we parsed match what CCMAS says it sent?
    parsed_per_day = Counter(h.hearing_date.isoformat() for h in hearings)
    for iso, claimed in reported.items():
        if parsed_per_day.get(iso, 0) != claimed:
            issues.append(ParseIssue(raw=iso, problem=f"CCMAS total says {claimed}, parsed {parsed_per_day.get(iso, 0)}"))

    # duplicates: same petition listed twice on one day
    dup = Counter((h.hearing_date, h.petition_number) for h in hearings)
    for (d, num), c in dup.items():
        if c > 1:
            issues.append(ParseIssue(raw=num, problem=f"{d}: listed {c} times on the same day"))

    return hearings, issues, reported


def issues_to_flags(issues: List[ParseIssue]):
    """Every unusable record becomes a flag with a clear next step for staff."""
    from .models import Flag
    flags = []
    for i in issues:
        p = i.problem
        if "unreadable date" in p:
            act = f"Open CCMAS, find the day stored as '{i.raw}' and correct its date so these petitions appear on the calendar."
        elif "unknown petition type" in p:
            act = f"Set the correct petition type for {i.raw} in CCMAS."
        elif "listed" in p and "times" in p:
            act = f"Check whether {i.raw} is really listed twice that day; remove the duplicate entry in CCMAS."
        elif "total says" in p:
            act = "Compare the day's cause list in CCMAS with the petitions shown here; one side is missing an entry."
        else:
            act = "Check this record in CCMAS."
        d = None
        m = re.match(r"(\d{4}-\d{2}-\d{2})", p) or re.match(r"(\d{4}-\d{2}-\d{2})$", i.raw)
        if m:
            d = datetime.strptime(m.group(1), "%Y-%m-%d").date()
            p = p[len(m.group(1)) + 2:] if p.startswith(m.group(1)) else p
        flags.append(Flag(kind="data_quality", found_by="rule", detail=p[:1].upper() + p[1:], human_action=act,
                          hearing_date=d, petition_number=i.raw if "/" in i.raw else None))
    return flags
