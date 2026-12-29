"""Multi-month ranges and the per-run AI budget (no timeouts, no quota burn on long ranges)."""
from datetime import date

import pytest

from hearing_scheduler.llm import RegexExtractor, extract_all
from hearing_scheduler.pipeline import run
from hearing_scheduler.sample_data import month_shift, sample_range


@pytest.mark.parametrize("year,month,months", [(2027, 1, 1), (2023, 11, 3), (2015, 1, 24), (2026, 12, 12)])
def test_range_covers_the_months_with_weekday_hearings(year, month, months):
    payload, pets, hol, sheets, as_of = sample_range(year, month, months)
    r = run(payload=payload, petitions=pets, holidays=hol, as_of=as_of, order_sheets=sheets,
            prefer_llm=False, use_embeddings=False)
    days = {h.hearing_date for h in r.hearings}
    assert all(d.weekday() < 5 for d in days)                       # shifts are whole weeks
    assert len({p.petition_number for p in pets}) == len(pets)       # every month gets its own petitions
    first, last = min(days), max(days)
    assert first >= date(year, month, 1)
    assert (last.year - year) * 12 + last.month - month <= months    # nothing far past the range


def test_run_months_argument_uses_the_range():
    r = run(year=2024, month=3, months=6, prefer_llm=False, use_embeddings=False)
    assert {(h.hearing_date.year, h.hearing_date.month) for h in r.hearings} >= {(2024, 3), (2024, 8)}
    assert len(r.petitions) == 6 * 16


def test_default_run_is_unchanged_january_2027():
    r = run(prefer_llm=False, use_embeddings=False)
    assert min(h.hearing_date for h in r.hearings).isoformat().startswith("2027-01")


class CountingAI:
    kind, name = "ai", "fake-ai"

    def __init__(self):
        self.calls = 0

    def extract(self, note, as_of=None):
        self.calls += 1
        return RegexExtractor().extract(note, as_of)


def test_ai_budget_caps_calls_and_marks_the_rest():
    _, pets, *_ = sample_range(2025, 1, 3)
    ai = CountingAI()
    out = extract_all(ai, pets, budget=10)
    assert ai.calls == 10
    assert sum(n.evidence.startswith("AI budget") for n in out.values()) == len(pets) - 10


def test_no_budget_means_every_note_goes_to_ai():
    _, pets, *_ = sample_range(2025, 1, 2)
    ai = CountingAI()
    extract_all(ai, pets, budget=None)
    assert ai.calls == len(pets)


def test_month_shift_is_whole_weeks():
    for y, m in [(2015, 1), (2026, 7), (2030, 12)]:
        assert month_shift(y, m).days % 7 == 0
