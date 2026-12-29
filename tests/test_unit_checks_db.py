"""Unit tests for checks.py (each rule), db.py (storage + audit trail), evals.py and pipeline.run."""
import time
from datetime import date, timedelta
from types import SimpleNamespace as NS

import pytest

from hearing_scheduler import db
from hearing_scheduler.checks import (CheckSettings, connected_matters, day_load_and_history, listing_vs_order,
                                      run_all, unclear_orders)
from hearing_scheduler.evals import (LABELLED_NOTES, PLANTED_CONFLICTS, QA_CASES, RAG_CASES, eval_cross_check,
                                     eval_note_reading, eval_qa, eval_rag)
from hearing_scheduler.models import Flag, Hearing, NoteExtraction, Petition

AS_OF = date(2027, 1, 4)
LAST = date(2026, 12, 21)
S = CheckSettings()


def H(num, d, t="MP"):
    return Hearing(hearing_date=d, petition_number=num, petition_type=t)


def Pt(num, last=LAST, adj=0, notes="", subj=""):
    return Petition(petition_number=num, last_hearing=last, adjournments=adj, notes=notes, subject=subj)


def N(**kw):
    return NoteExtraction(**{"action": "list_for_hearing", **kw})


# ---------------------------------------------------------------- listing_vs_order
def test_lvo_empty():
    assert listing_vs_order([], {}, {}, AS_OF, S) == []


def test_lvo_skips_petitions_without_record_or_note():
    hs = [H("1", date(2027, 1, 5)), H("2", date(2027, 1, 5))]
    assert listing_vs_order(hs, {"1": Pt("1")}, {"2": N(action="dispose")}, AS_OF, S) == []


def test_lvo_disposed_but_listed():
    f, = listing_vs_order([H("1", date(2027, 1, 12))], {"1": Pt("1")}, {"1": N(action="dispose")}, AS_OF, S)
    assert f.kind == "listing_vs_order" and "disposed" in f.detail and "order of 21 Dec 2026" in f.detail
    assert f.hearing_date == date(2027, 1, 12) and f.petition_number == "1"


def test_lvo_reserved_and_no_last_hearing_wording():
    f, = listing_vs_order([H("1", date(2027, 1, 12))], {"1": Pt("1", last=None)}, {"1": N(action="reserve_order")},
                          AS_OF, S)
    assert "reserved orders" in f.detail and "last order" in f.detail


def test_lvo_not_before_boundary():
    nb = date(2027, 1, 20)
    hs = [H("1", date(2027, 1, 19)), H("1", nb), H("1", date(2027, 1, 21))]
    fs = listing_vs_order(hs, {"1": Pt("1")}, {"1": N(not_before=nb)}, AS_OF, S)
    assert [f.hearing_date for f in fs] == [date(2027, 1, 19)]


def test_lvo_after_weeks_boundary_and_needs_last_hearing():
    due = LAST + timedelta(weeks=4)
    hs = [H("1", due - timedelta(days=1)), H("1", due)]
    fs = listing_vs_order(hs, {"1": Pt("1")}, {"1": N(after_weeks=4)}, AS_OF, S)
    assert len(fs) == 1 and f"on or after {due:%d %b}" in fs[0].detail
    assert listing_vs_order(hs, {"1": Pt("1", last=None)}, {"1": N(after_weeks=4)}, AS_OF, S) == []
    assert listing_vs_order(hs, {"1": Pt("1")}, {"1": N(after_weeks=0)}, AS_OF, S) == []


def test_lvo_holiday():
    hol = date(2027, 1, 26)
    fs = listing_vs_order([H("1", hol)], {"1": Pt("1")}, {"1": N()}, AS_OF, CheckSettings(holidays={hol}))
    assert len(fs) == 1 and "notified holiday" in fs[0].detail


def test_lvo_same_day_twice_flags_once_and_multiple_rules_stack():
    d = date(2027, 1, 5)
    fs = listing_vs_order([H("1", d), H("1", d)], {"1": Pt("1")},
                          {"1": N(action="dispose", not_before=date(2027, 2, 1))}, AS_OF, CheckSettings(holidays={d}))
    assert len(fs) == 3


@pytest.mark.parametrize("listed,flagged", [(None, True), (AS_OF + timedelta(days=7), False),
                                            (AS_OF + timedelta(days=8), True), (AS_OF - timedelta(days=1), False)])
def test_lvo_urgent_window(listed, flagged):
    hs = [H("1", listed)] if listed else []
    fs = [f for f in listing_vs_order(hs, {"1": Pt("1")}, {"1": N(urgent=True)}, AS_OF, S) if "urgent" in f.detail]
    assert bool(fs) is flagged
    if fs:
        assert ("not listed this month" in fs[0].detail) is (listed is None)
        assert fs[0].hearing_date == listed


def test_lvo_urgent_without_petition_record_is_skipped():
    assert listing_vs_order([], {}, {"1": N(urgent=True)}, AS_OF, S) == []


# ---------------------------------------------------------------- unclear_orders
def test_unclear_orders():
    notes = {"1": N(needs_human=True), "2": N(action="unknown"), "3": N(), "4": N(needs_human=True)}
    ps = {"1": Pt("1", notes="x" * 500), "2": Pt("2", notes="")}
    fs = unclear_orders(ps, notes, found_by="rule")
    assert [f.petition_number for f in fs] == ["1", "2", "4"] and all(f.found_by == "rule" for f in fs)
    assert f'"{"x" * 90}"' in fs[0].detail and "no note on file" in fs[1].detail and "no note on file" in fs[2].detail
    assert unclear_orders({}, {}) == []


# ---------------------------------------------------------------- day load / history
def test_heavy_day_threshold_and_repeated_adjournments():
    d = date(2027, 1, 5)
    hs = [H(str(i), d) for i in range(9)] + [H("x", date(2027, 1, 6))]
    ps = {"0": Pt("0", adj=3), "1": Pt("1", adj=2)}
    fs = day_load_and_history(hs, ps, S)
    heavy = [f for f in fs if f.kind == "heavy_day"]
    assert len(heavy) == 1 and heavy[0].hearing_date == d and heavy[0].severity == "info" and "9 matters" in heavy[0].detail
    rep = [f for f in fs if f.kind == "repeated_adjournment"]
    assert [f.petition_number for f in rep] == ["0"]
    assert day_load_and_history(hs[:8], {}, S) == []         # exactly 8 is not heavy
    assert day_load_and_history([], {}, S) == []


# ---------------------------------------------------------------- connected matters
def test_connected_matters():
    hs = [H("A", date(2027, 1, 5)), H("B", date(2027, 1, 6)), H("C", date(2027, 1, 7)), H("C", date(2027, 1, 7)),
          H("D", date(2027, 1, 7)), H("E", date(2027, 1, 8))]
    fs = connected_matters(hs, [{"A", "B"}, {"C", "D"}, {"E", "Z"}, set()], {}, found_by="rule")
    assert len(fs) == 1 and fs[0].petition_number == "A" and fs[0].found_by == "rule"
    assert "A on 05 Jan; B on 06 Jan" in fs[0].detail
    assert connected_matters([], [{"A", "B"}], {}) == []


# ---------------------------------------------------------------- run_all
def test_run_all_orders_check_before_info_and_by_date():
    d1, d2 = date(2027, 1, 5), date(2027, 1, 6)
    hs = [H("1", d2), H("2", d1)] + [H(str(i), d1) for i in range(10, 19)]
    ps = {"1": Pt("1", adj=5), "2": Pt("2")}
    notes = {"1": N(action="dispose"), "2": N(action="dispose"), "3": N(needs_human=True)}
    parse_flag = Flag(kind="data_quality", found_by="rule", detail="d", human_action="Check this record in CCMAS.")
    fs = run_all(hs, ps, notes, [], [parse_flag], AS_OF, S, notes_by="rule")
    sev = [f.severity for f in fs]
    assert sev == sorted(sev, key={"check": 0, "info": 1}.get)
    checks = [f for f in fs if f.severity == "check"]
    assert [f.hearing_date for f in checks][:2] == [d1, d2] and checks[-1].hearing_date is None
    assert {f.kind for f in fs} == {"data_quality", "listing_vs_order", "unclear_order", "heavy_day",
                                    "repeated_adjournment"}


def test_run_all_empty():
    assert run_all([], {}, {}, [], [], AS_OF, S) == []


# ---------------------------------------------------------------- db
@pytest.fixture
def eng():
    e = db.get_engine("sqlite://")
    yield e
    e.dispose()


def flag(**kw):
    return Flag(**{"kind": "data_quality", "found_by": "rule", "detail": "d", "human_action": "act now please", **kw})


def test_get_engine_uses_env_url(monkeypatch, tmp_path):
    url = f"sqlite:///{tmp_path / 'x.db'}"
    monkeypatch.setenv("DATABASE_URL", url)
    e = db.get_engine()
    assert str(e.url) == url and (tmp_path / "x.db").exists()
    e.dispose()


def test_open_flags_empty_db(eng):
    assert db.open_flags(eng) == []


def test_save_month_empty_and_replace(eng):
    db.save_month(eng, [], [])
    db.save_month(eng, [Petition(petition_number="1/MP/2026", subject="सौर")],
                  [Hearing(hearing_date=date(2027, 1, 5), petition_number="1/MP/2026")])
    db.save_month(eng, [Petition(petition_number="2/MP/2026")], [])
    with eng.connect() as c:
        assert [r.petition_number for r in c.execute(db.petitions_t.select())] == ["2/MP/2026"]
        assert list(c.execute(db.hearings_t.select())) == []


def test_save_flags_and_open_flags_latest_run_only(eng):
    db.save_flags(eng, [flag(detail="old")])
    time.sleep(0.002)
    run_at = db.save_flags(eng, [flag(detail="b", severity="info"), flag(detail="a", hearing_date=date(2027, 1, 5),
                                                                        evidence="“quote”")])
    rows = db.open_flags(eng)
    assert [r["detail"] for r in rows] == ["a", "b"] and all(r["run_at"] == run_at for r in rows)
    assert rows[0]["status"] == "open" and rows[0]["evidence"] == "“quote”"


def test_mark_flag_statuses_and_invalid(eng):
    db.save_flags(eng, [flag(), flag()])
    ids = [r["id"] for r in db.open_flags(eng)]
    db.mark_flag(eng, ids[0], "not_an_issue", checked_by="officer ✓", comment="")
    assert [r["id"] for r in db.open_flags(eng)] == ids[1:]
    db.mark_flag(eng, ids[0], "open", checked_by="officer")
    assert len(db.open_flags(eng)) == 2
    for bad in ["DONE", "closed", "", None]:
        with pytest.raises(ValueError, match="status must be"):
            db.mark_flag(eng, ids[0], bad, checked_by="x")
    with pytest.raises(LookupError):                         # unknown id: say so, staff must not think it closed
        db.mark_flag(eng, 99999, "done", checked_by="x")
    assert len(db.open_flags(eng)) == 2


def test_mark_flag_records_who_and_when(eng):
    db.save_flags(eng, [flag()])
    fid = db.open_flags(eng)[0]["id"]
    db.mark_flag(eng, fid, "done", checked_by="R. Officer", comment="re-listed " * 500)
    with eng.connect() as c:
        r = c.execute(db.flags_t.select().where(db.flags_t.c.id == fid)).one()
    assert r.status == "done" and r.checked_by == "R. Officer" and r.checked_at is not None and len(r.comment) == 5000


def test_open_flags_after_clean_rerun_is_empty(eng):
    db.save_flags(eng, [flag()])
    time.sleep(0.002)
    db.save_flags(eng, [])
    assert db.open_flags(eng) == []


# ---------------------------------------------------------------- evals
class Boom:
    name = "boom"

    def extract(self, note, as_of=None):
        raise RuntimeError("x")

    def ask(self, q):
        raise RuntimeError("x")


def test_eval_note_reading_counts_errors_as_misses():
    rep = eval_note_reading(Boom())
    assert rep["engine"] == "boom" and rep["notes_fully_right"].endswith(f"/{len(LABELLED_NOTES)}")
    assert 0 < rep["field_accuracy"] < 1 and rep["misses"]


def test_eval_note_reading_perfect_oracle():
    answers = {n: e for n, e in LABELLED_NOTES}

    class Oracle:
        def extract(self, note, as_of=None):
            return NoteExtraction(**{"action": "unknown", **answers[note]})
    rep = eval_note_reading(Oracle())
    assert rep["engine"] == "Oracle" and rep["field_accuracy"] == 1.0 and rep["misses"] == []


def test_eval_cross_check_partial():
    fs = [flag(kind="listing_vs_order", petition_number="101/TP/2026", hearing_date=date(2027, 1, 11)),
          flag(kind="listing_vs_order", petition_number="1/X/2026", hearing_date=date(2027, 1, 1)),
          flag(kind="unclear_order", petition_number="104/MP/2026", hearing_date=date(2027, 1, 12))]
    rep = eval_cross_check(NS(flags=fs))
    assert rep["caught"] == 1 and rep["recall"] == round(1 / len(PLANTED_CONFLICTS), 2)
    assert len(rep["missed"]) == 2 and len(rep["false_alarms"]) == 1


def test_eval_qa_errors_count_as_ungrounded():
    rep = eval_qa(Boom())
    assert rep["passed"] == f"0/{len(QA_CASES)}" and rep["ungrounded_answers"] == len(QA_CASES)
    assert rep["rows"][0]["answer"] == "error: x"


def test_eval_rag_with_always_not_found():
    from hearing_scheduler.rag import NOT_FOUND, RagAnswer
    idx = NS(backend="fake", search=lambda q, k=3: [])
    rag = NS(name="nf", ask=lambda q: RagAnswer(question=q, answer=NOT_FOUND, verified=True))
    rep = eval_rag(rag, idx)
    assert rep["retrieval_hit@3"] == "0/6" and rep["answers_right"] == "2/8"
    assert rep["answers_with_checked_quotes"] == "0/0" and len(rep["rows"]) == len(RAG_CASES)


# ---------------------------------------------------------------- pipeline
def test_pipeline_fetches_from_ccmas_url(monkeypatch):
    import hearing_scheduler.pipeline as pl
    from hearing_scheduler.sample_data import make_ccmas_payload
    seen = {}

    class FakeClient:
        def __init__(self, url):
            seen["url"] = url

        def fetch(self, t, m, y):
            seen["args"] = (t, m, y)
            return make_ccmas_payload()
    monkeypatch.setattr(pl, "CCMASClient", FakeClient)
    r = pl.run(prefer_llm=False, use_embeddings=False, briefs=False, ccmas_url="http://ccmas", month=2, year=2027)
    assert seen == {"url": "http://ccmas", "args": ("Tentative", 2, 2027)} and r.hearings and r.briefs == {}


def test_pipeline_used_engines_offline(monkeypatch):
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    from hearing_scheduler.pipeline import run
    r = run(prefer_llm=True, use_embeddings=False)
    assert r.used == {"notes": "regex-baseline", "connected_matters": "tfidf", "order_index": "tfidf",
                      "briefs": "template", "rag": "extractive", "qa": "offline-patterns"}
    assert set(r.briefs) == {h.hearing_date for h in r.hearings}


def test_pipeline_with_own_petitions_and_no_order_sheets_present():
    from hearing_scheduler.pipeline import run
    from hearing_scheduler.orders import make_order_sheets
    from hearing_scheduler.sample_data import make_ccmas_payload, make_petitions
    r = run(payload=make_ccmas_payload(), petitions=make_petitions(), as_of=date(2027, 1, 4), prefer_llm=False,
            use_embeddings=False, briefs=False, order_sheets=make_order_sheets()[:4])
    assert not any(f.hearing_date == date(2027, 1, 26) and "holiday" in f.detail for f in r.flags)
    assert len(r.index.chunks) == 16


def test_open_flags_from_database_made_before_runs_table(eng):
    """Databases created by the earlier version have flags but no runs rows: their flags must still show."""
    db.save_flags(eng, [flag()])
    with eng.begin() as c:
        c.execute(db.runs_t.delete())
    assert len(db.open_flags(eng)) == 1
