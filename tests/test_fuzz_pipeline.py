"""Fuzz pipeline.run end to end. Invariant: dates are read-only, every flag has a human action."""
from datetime import date

import pytest
from hypothesis import given
from hypothesis import strategies as st

from hearing_scheduler.ccmas import parse_hearings
from hearing_scheduler.models import Petition
from hearing_scheduler.orders import OrderSheet
from hearing_scheduler.pipeline import run
from tests._fuzz_util import FUZZ_SMALL, ccmas_date, dates_2027, notes, pnums, subjects

K = dict(prefer_llm=False, use_embeddings=False)


def P(n, **kw):
    return Petition(petition_number=n, petition_type=n.split("/")[1], **kw)


def payload_for(listings):
    by_day = {}
    for d, n in listings:
        by_day.setdefault(d, []).append({"petitionNumber": n, "petitionTypeCode": n.split("/")[1]})
    return {"hearingMonthWiseBeanList": [{"tentativeHearingDate": ccmas_date(d), "petitionNumberBeanList": ps,
                                          "petitionSubTotal": len(ps)} for d, ps in by_day.items()]}


petition = st.builds(P, pnums, subject=subjects, notes=notes,
                     last_hearing=st.one_of(st.none(), st.dates(date(2026, 1, 1), date(2027, 6, 30))),
                     adjournments=st.integers(0, 10))


@FUZZ_SMALL
@given(st.lists(petition, min_size=1, max_size=12),                      # duplicates possible
       st.lists(st.tuples(dates_2027, pnums), max_size=10),                # numbers not in petitions
       st.data())
def test_pipeline_dates_read_only_and_flags_actionable(pets, extra, data):
    mine = data.draw(st.lists(st.tuples(dates_2027, st.sampled_from([p.petition_number for p in pets])), max_size=15))
    payload = payload_for(mine + extra)
    r = run(payload=payload, petitions=pets, holidays=[date(2027, 1, 26)], as_of=date(2027, 1, 4), **K)
    parsed, _, _ = parse_hearings(payload)
    assert [(h.hearing_date, h.petition_number) for h in r.hearings] == [(h.hearing_date, h.petition_number)
                                                                         for h in parsed]
    assert sorted((h.hearing_date, h.petition_number) for h in r.hearings) == sorted(mine + extra)
    assert all(f.human_action.strip() and f.detail.strip() for f in r.flags)
    listed = {h.hearing_date for h in r.hearings}
    assert set(r.briefs) == listed
    for f in r.flags:
        if f.kind in ("listing_vs_order", "heavy_day") and f.hearing_date:
            assert f.hearing_date in listed      # flags only point at dates CCMAS gave
    for b in r.briefs.values():
        assert b.total == len({h.petition_number for h in r.hearings if h.hearing_date == b.hearing_date})


def test_pipeline_sample_still_fine():
    r = run(**K)
    assert r.flags and all(f.human_action for f in r.flags)


# ------------------------------------------------------------------ confirmed bugs
def test_fixed_pipeline_crashes_on_huge_weeks():
    run(payload=payload_for([(date(2027, 1, 5), "1/MP/2026")]),
        petitions=[P("1/MP/2026", subject="tariff", last_hearing=date(2026, 12, 1), notes="List after 999999 weeks"),
                   P("2/MP/2026", subject="solar")], **K)


def test_fixed_pipeline_crashes_on_bad_iso_day():
    pl = payload_for([(date(2027, 1, 5), "1/MP/2026")])
    pl["hearingMonthWiseBeanList"].append({"tentativeHearingDate": "2027-02-30", "petitionNumberBeanList": []})
    run(payload=pl, petitions=[P("1/MP/2026", subject="tariff"), P("2/MP/2026", subject="solar")], **K)


@pytest.mark.parametrize("pets", [[], [P("1/MP/2026")], [P("1/MP/2026", subject="the of and")]],
                         ids=["no_petitions", "empty_subject", "stopword_subject"])
def test_fixed_pipeline_crashes_on_empty_subjects(pets):
    run(payload=payload_for([(date(2027, 1, 5), "1/MP/2026")]), petitions=pets, **K)


def test_fixed_pipeline_crashes_with_no_order_sheets():
    run(payload=payload_for([(date(2027, 1, 5), "1/MP/2026")]),
        petitions=[P("1/MP/2026", subject="tariff"), P("2/MP/2026", subject="solar")], order_sheets=[], **K)


def test_fixed_real_petitions_get_synthetic_evidence():
    r = run(payload=payload_for([(date(2027, 1, 5), "106/TT/2026")]),
            petitions=[P("106/TT/2026", subject="coal supply dispute", last_hearing=date(2026, 12, 1),
                         notes="Order reserved."), P("2/MP/2026", subject="solar")], **K)
    assert not any(f.evidence for f in r.flags)
    assert "20.01.2027" not in r.rag.ask("What did the last order in 106/TT/2026 direct?").answer


def test_fixed_empty_payload_replaced_by_sample():
    r = run(payload={}, **K)
    assert r.hearings == []


def test_fixed_real_payload_mixed_with_sample_petitions():
    r = run(payload=payload_for([(date(2027, 3, 3), "1/MP/2026")]), **K)
    assert "101/TP/2026" not in r.petitions
