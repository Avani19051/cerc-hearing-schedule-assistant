"""Unit tests for orders.py (sample sheets, load_order_texts) and search.py (RelatedFinder)."""
from datetime import date

import numpy as np
import pytest

from hearing_scheduler.models import Petition
from hearing_scheduler.orders import OrderSheet, load_order_texts, make_order_sheets
from hearing_scheduler.sample_data import ROWS, make_petitions
from hearing_scheduler.search import RelatedFinder


# ---------------------------------------------------------------- orders
def test_make_order_sheets_two_per_petition_last_is_newest():
    sheets = make_order_sheets()
    assert len(sheets) == 2 * len(ROWS)
    assert len({s.doc_id for s in sheets}) == len(sheets)
    by = {}
    for s in sheets:
        by.setdefault(s.petition_number, []).append(s)
    for num, (earlier, last) in by.items():
        assert earlier.order_date < last.order_date and len(earlier.paragraphs) == len(last.paragraphs) == 4
        assert num in last.title


def test_make_order_sheets_last_order_carries_the_note():
    sheets = {s.doc_id: s for s in make_order_sheets()}
    assert sheets["ROP-106-TT-2026-20261218"].paragraphs[2] == "Adjourned. List not before 20.01.2027."


def test_load_order_texts_empty_and_missing_folder(tmp_path):
    assert load_order_texts(str(tmp_path)) == []
    assert load_order_texts(str(tmp_path / "nope")) == []


def test_load_order_texts_parses_name_date_and_paragraphs(tmp_path):
    (tmp_path / "101-MP-2026_20261221.txt").write_text(
        "The matter was called out.\n\n  Adjourned. List after 4 weeks.  \n\n\n\n", encoding="utf-8")
    (tmp_path / "007-TT-2027_20270105.txt").write_text("एक\n\nदो — “quoted”", encoding="utf-8")
    (tmp_path / "ignore.pdf").write_text("x")
    out = load_order_texts(str(tmp_path))
    assert [o.doc_id for o in out] == ["007-TT-2027_20270105", "101-MP-2026_20261221"]   # sorted
    o = out[1]
    assert isinstance(o, OrderSheet) and o.petition_number == "101/MP/2026" and o.order_date == date(2026, 12, 21)
    assert o.paragraphs == ["The matter was called out.", "Adjourned. List after 4 weeks."]
    assert o.title == "Order in 101/MP/2026 dated 21.12.2026"
    assert out[0].paragraphs == ["एक", "दो — “quoted”"]


def test_load_order_texts_windows_newlines(tmp_path):
    (tmp_path / "1-MP-2026_20260101.txt").write_bytes(b"para one\r\n\r\npara two\r\n")
    assert load_order_texts(str(tmp_path))[0].paragraphs == ["para one", "para two"]


def test_load_order_texts_empty_file_has_no_paragraphs(tmp_path):
    (tmp_path / "1-MP-2026_20260101.txt").write_text("   \n\n  ")
    assert load_order_texts(str(tmp_path))[0].paragraphs == []


def test_load_order_texts_very_long_paragraph(tmp_path):
    (tmp_path / "1-MP-2026_20260101.txt").write_text("word " * 50_000)
    assert len(load_order_texts(str(tmp_path))[0].paragraphs[0]) > 200_000


@pytest.mark.parametrize("name", ["README.txt", "1-MP-2026_2026.txt", "1-MP-2026_20261340.txt"])
def test_load_order_texts_misnamed_file_raises(tmp_path, name):
    """Current contract: a file not named <petition>_<YYYYMMDD>.txt stops the whole load with ValueError."""
    (tmp_path / name).write_text("x")
    with pytest.raises(ValueError):
        load_order_texts(str(tmp_path))


def test_load_order_texts_whitespace_blank_line_splits(tmp_path):
    (tmp_path / "1-MP-2026_20260101.txt").write_text("para one\n   \npara two")
    assert load_order_texts(str(tmp_path))[0].paragraphs == ["para one", "para two"]


# ---------------------------------------------------------------- search
def P(n, subj):
    return Petition(petition_number=n, subject=subj)


@pytest.fixture(scope="module")
def finder():
    return RelatedFinder(make_petitions(), use_embeddings=False)


def test_finder_falls_back_to_tfidf_when_no_embeddings(finder):
    assert finder.backend == "tfidf" and finder.threshold == 0.6
    assert finder.sim.shape == (len(ROWS), len(ROWS))


def test_finder_embeddings_missing_falls_back(monkeypatch):
    import builtins
    real = builtins.__import__

    def no_st(name, *a, **kw):
        if name == "sentence_transformers":
            raise ImportError("not installed")
        return real(name, *a, **kw)

    monkeypatch.setattr(builtins, "__import__", no_st)
    f = RelatedFinder([P("1/MP/2026", "solar GST"), P("2/MP/2026", "solar GST change")], use_embeddings=True)
    assert f.backend == "tfidf"


def test_finder_explicit_threshold(finder):
    f = RelatedFinder(make_petitions(), threshold=0.0, use_embeddings=False)
    assert f.threshold == 0.0 and len(f.groups()) == 1 and len(f.groups()[0]) == len(ROWS)


def test_search_ranks_the_matching_subject_first(finder):
    res = finder.search("GST solar modules Bhadla phase II", k=3)
    assert len(res) == 3 and res[0][0] == "107/MP/2026"
    assert res[0][1] >= res[1][1] >= res[2][1] and all(isinstance(s, float) for _, s in res)


def test_search_k_bounds(finder):
    assert finder.search("tariff", k=0) == []
    hits = finder.search("tariff", k=100)                    # only real matches, never padded to k
    assert 0 < len(hits) <= len(ROWS) and all(score > 0 for _, score in hits)


def test_search_unicode_and_long_query_does_not_crash(finder):
    assert finder.search("सौर ऊर्जा 太陽光 ☀️", k=2) == []       # no shared words: nothing, not a fake match
    assert finder.search("tariff " * 5000, k=1)[0][1] > 0


def test_search_no_match_returns_nothing(finder):
    assert finder.search("cricket weather", k=3) == []


def test_related_finds_connected_and_respects_k(finder):
    assert "108/MP/2026" in finder.related("107/MP/2026")
    assert "107/MP/2026" not in finder.related("107/MP/2026")
    assert finder.related("107/MP/2026", k=0) == []
    assert finder.related("999/MP/2026") == []


def test_groups_finds_the_planted_connected_pairs(finder):
    gs = finder.groups()
    assert {"107/MP/2026", "108/MP/2026"} in gs and {"101/TP/2026", "115/TP/2026"} in gs
    assert all(len(g) > 1 for g in gs)
    flat = [n for g in gs for n in g]
    assert len(flat) == len(set(flat))           # a petition is in at most one group


def test_groups_transitive_chain():
    f = RelatedFinder([P("1", "alpha beta"), P("2", "beta gamma"), P("3", "gamma delta"), P("4", "zeta eta")],
                      threshold=0.1, use_embeddings=False)
    assert f.groups() == [{"1", "2", "3"}]


def test_groups_none_when_nothing_similar():
    f = RelatedFinder([P("1", "solar tariff"), P("2", "hydro dispute")], use_embeddings=False)
    assert f.groups() == [] and f.related("1") == []


def test_finder_single_petition():
    f = RelatedFinder([P("1/MP/2026", "solar")], use_embeddings=False)
    assert f.groups() == [] and f.search("solar") == [("1/MP/2026", pytest.approx(1.0))]


def test_finder_some_empty_subjects_are_ok():
    f = RelatedFinder([P("1", ""), P("2", "solar tariff"), P("3", "solar tariff")], use_embeddings=False)
    assert f.groups() == [{"2", "3"}] and f.related("1") == []


def test_finder_all_subjects_empty_does_not_crash():
    f = RelatedFinder([P("1/MP/2026", ""), P("2/MP/2026", "the of")], use_embeddings=False)
    assert f.groups() == []


# ---------------------------------------------------------------- embeddings backend (fake model, no download)
class _FakeST:
    def __init__(self, name):
        self.name = name

    def encode(self, texts, normalize_embeddings=True):
        out = np.zeros((len(texts), 64))
        for i, t in enumerate(texts):
            for w in t.lower().split():
                out[i, sum(map(ord, w)) % 64] += 1
        n = np.linalg.norm(out, axis=1, keepdims=True)
        return out / np.where(n == 0, 1, n)


def test_finder_with_embeddings_backend(monkeypatch):
    import sys
    import types
    monkeypatch.setitem(sys.modules, "sentence_transformers", types.SimpleNamespace(SentenceTransformer=_FakeST))
    f = RelatedFinder(make_petitions(), use_embeddings=True, model_name="fake-mini")
    assert f.backend == "embeddings:fake-mini" and f.threshold == 0.85
    res = f.search("Bhadla phase II GST solar modules", k=2)
    assert len(res) == 2 and res[0][1] >= res[1][1]
    assert {"107/MP/2026", "108/MP/2026"} in f.groups()
