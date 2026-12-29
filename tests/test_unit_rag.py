"""Unit tests for hearing_scheduler.rag: chunks, OrderIndex (tfidf + fake embeddings), verify, unknown_names,
ExtractiveRag, LLMRag (fake client), get_rag, attach_evidence."""
import sys
import types
from datetime import date
from types import SimpleNamespace as NS

import numpy as np
import pytest
from hypothesis import given, settings, strategies as st

from hearing_scheduler import rag
from hearing_scheduler.models import Flag
from hearing_scheduler.orders import OrderSheet, make_order_sheets
from hearing_scheduler.rag import (NOT_FOUND, Chunk, Citation, ExtractiveRag, LLMRag, LLMRagReply, OrderIndex,
                                   RagAnswer, _clean, attach_evidence, build_chunks, get_rag, unknown_names, verify)


@pytest.fixture(scope="module")
def idx():
    return OrderIndex(build_chunks(make_order_sheets()), use_embeddings=False)


def sheet(num, d, paras, doc=None):
    return OrderSheet(doc_id=doc or f"D-{num.replace('/', '-')}-{d:%Y%m%d}", petition_number=num, order_date=d,
                      title="t", paragraphs=paras)


class FakeST:
    """Deterministic stand-in for SentenceTransformer: hashed bag of words, L2-normalised."""
    def __init__(self, name):
        self.name = name

    def encode(self, texts, normalize_embeddings=True):
        out = np.zeros((len(texts), 64))
        for i, t in enumerate(texts):
            for w in t.lower().split():
                out[i, sum(map(ord, w)) % 64] += 1
        n = np.linalg.norm(out, axis=1, keepdims=True)
        return out / np.where(n == 0, 1, n)


@pytest.fixture
def fake_st(monkeypatch):
    monkeypatch.setitem(sys.modules, "sentence_transformers", types.SimpleNamespace(SentenceTransformer=FakeST))


def reply_client(reply, counter=None):
    def parse(**kw):
        if counter is not None:
            counter.append(kw)
        if isinstance(reply, Exception):
            raise reply
        return NS(choices=[NS(message=NS(parsed=reply))])
    return NS(chat=NS(completions=NS(parse=parse)))


# ---------------------------------------------------------------- chunks
def test_build_chunks_empty_and_ids():
    assert build_chunks([]) == []
    ch = build_chunks([sheet("1/MP/2026", date(2026, 1, 1), ["a", "b"]), sheet("2/MP/2026", date(2026, 1, 2), [])])
    assert [c.chunk_id for c in ch] == ["D-1-MP-2026-20260101#p1", "D-1-MP-2026-20260101#p2"]
    assert ch[1].para == 2 and ch[0].cite() == "1/MP/2026, order dated 01.01.2026, para 1"


# ---------------------------------------------------------------- OrderIndex
def test_index_tfidf_backend_and_metadata(idx):
    assert idx.backend == "tfidf" and idx.E is None
    assert idx.latest["106/TT/2026"] == date(2026, 12, 18) and idx.earliest["106/TT/2026"] < date(2026, 12, 18)
    assert len(idx.by_petition["106/TT/2026"]) == 8
    boiler = {c.text for c, b in zip(idx.chunks, idx.boiler) if b}
    assert "This order was dictated in open court." in boiler


def test_index_norm_helper():
    m = OrderIndex._norm(np.array([[3.0, 4.0], [0.0, 0.0]]))
    assert np.allclose(m, [[0.6, 0.8], [0, 0]])


def test_index_with_fake_embeddings_is_hybrid(fake_st):
    i = OrderIndex(build_chunks(make_order_sheets()), use_embeddings=True)
    assert i.backend == "hybrid:all-MiniLM-L6-v2+tfidf" and i.E.shape[0] == len(i.chunks)
    hits = i.search("What did the last order in 106/TT/2026 direct?")
    assert hits and all(c.petition_number == "106/TT/2026" for c, _ in hits)


def test_index_embeddings_failure_falls_back(monkeypatch):
    class Broken:
        def __init__(self, name):
            raise OSError("model download blocked")
    monkeypatch.setitem(sys.modules, "sentence_transformers", types.SimpleNamespace(SentenceTransformer=Broken))
    i = OrderIndex(build_chunks(make_order_sheets()), use_embeddings=True)
    assert i.backend == "tfidf" and i.E is None


def test_search_named_petition_filters_by_metadata(idx):
    hits = idx.search("reply", petition_number="105/IA/2026", k=10)
    assert len(hits) == 8 and {c.petition_number for c, _ in hits} == {"105/IA/2026"}
    assert [s for _, s in hits] == sorted((s for _, s in hits), reverse=True)


def test_search_petition_from_question_lowercase(idx):
    hits = idx.search("what happened in 106/tt/2026")
    assert {c.petition_number for c, _ in hits} == {"106/TT/2026"}


def test_search_unknown_petition_is_empty(idx):
    assert idx.search("anything", petition_number="999/MP/2026") == []
    assert idx.search("What did the order in 999/MP/2026 direct?") == []


def test_search_k(idx):
    assert idx.search("tariff", k=0) == []
    assert len(idx.search("tariff", k=1)) == 1


def test_first_vs_last_boosts(idx):
    last = idx.search("What did the last order in 106/TT/2026 direct?", k=1)[0][0]
    first = idx.search("What did the first order in 105/IA/2026 direct?", k=1)[0][0]
    assert last.order_date == idx.latest["106/TT/2026"] and first.order_date == idx.earliest["105/IA/2026"]


def test_last_order_question_lands_on_latest_order_105(idx):
    c = idx.search("What did the last order in 105/IA/2026 direct?", k=1)[0][0]
    assert c.order_date == idx.latest["105/IA/2026"]


@pytest.mark.parametrize("num", ["102/MP/2026", "107/MP/2026", "114/MP/2026", "116/MP/2026"])
def test_first_order_question_lands_on_earliest_order(idx, num):
    c = idx.search(f"What did the first order in {num} direct?", k=1)[0][0]
    assert c.order_date == idx.earliest[num]


def test_two_step_retrieval_finds_petition_by_subject(idx):
    hits = idx.search("What was decided about the Khavda transmission scheme?")
    assert {c.petition_number for c, _ in hits} == {"112/TT/2026"}
    assert hits[0][0].order_date == idx.latest["112/TT/2026"]


def test_two_step_with_earliest(idx):
    hits = idx.search("What was directed at the first hearing about Subansiri hydro?")
    assert {c.petition_number for c, _ in hits} == {"109/TP/2026"}
    assert hits[0][0].order_date == idx.earliest["109/TP/2026"]


def test_plain_question_without_direction_words_is_one_step(idx):
    hits = idx.search("Subansiri hydro tariff")
    assert hits[0][0].petition_number == "109/TP/2026"
    assert len({c.petition_number for c, _ in hits}) >= 1


def test_search_unicode_and_long_query(idx):
    assert isinstance(idx.search("सुनवाई ☀️ " * 1000), list)


def test_empty_paragraph_text_index():
    i = OrderIndex(build_chunks([sheet("1/MP/2026", date(2026, 1, 1), ["solar tariff", ""])]), use_embeddings=False)
    assert len(i.search("solar", k=5)) == 2


def test_empty_index_does_not_crash():
    i = OrderIndex([], use_embeddings=False)
    assert i.search("anything") == []


# ---------------------------------------------------------------- _clean / verify
@pytest.mark.parametrize("raw,clean", [("  A  “B”  'c' \"d\"\n e ", "a b c d e"), ("", ""), ("ÄÖ", "äö")])
def test_clean(raw, clean):
    assert _clean(raw) == clean


@settings(max_examples=80, deadline=None)
@given(st.text(max_size=120))
def test_clean_is_idempotent(s):
    assert _clean(_clean(s)) == _clean(s)


def test_verify_good_bad_and_unknown_chunk(idx):
    c = idx.chunks[2]
    ok = verify(RagAnswer(question="q", answer="a", citations=[Citation(chunk_id=c.chunk_id, quote=c.text.upper())]),
                idx.chunks)
    assert ok.verified and ok.sources == [c.cite()] and "Check needed" not in ok.answer
    bad = verify(RagAnswer(question="q", answer="a", citations=[Citation(chunk_id="nope#p1", quote="x"),
                                                                Citation(chunk_id=c.chunk_id, quote="")]), idx.chunks)
    assert not bad.verified and bad.citations == [] and bad.sources == [] and "Check needed" in bad.answer


def test_verify_no_citations_is_unverified_without_warning(idx):
    a = verify(RagAnswer(question="q", answer="a"), idx.chunks)
    assert not a.verified and a.answer == "a"


def test_verify_curly_quotes_and_spacing_tolerated(idx):
    c = next(c for c in idx.chunks if "20.01.2027" in c.text)
    a = verify(RagAnswer(question="q", answer="a", citations=[
        Citation(chunk_id=c.chunk_id, quote="“List   not before\n20.01.2027”")]), idx.chunks)
    assert a.verified


@pytest.mark.parametrize("quote", ["   ", "“”", "\"'"])
def test_verify_rejects_empty_after_cleaning(idx, quote):
    a = verify(RagAnswer(question="q", answer="a", citations=[Citation(chunk_id=idx.chunks[0].chunk_id, quote=quote)]),
               idx.chunks)
    assert not a.verified


# ---------------------------------------------------------------- unknown_names
def test_unknown_names(idx):
    assert unknown_names("What penalty did the Commission impose on NTPC in 1987?", idx) == ["NTPC", "1987"]
    assert unknown_names("Anything from 2019?", idx) == []            # 2019 appears ('2019-24')
    assert unknown_names("Which petition is about Subansiri hydro tariff?", idx) == []
    assert unknown_names("Was 104/MP/2026 disposed?", idx) == []            # petition number and first word ignored
    assert unknown_names("Tell me about Zorgon and Zorgon", idx) == ["Zorgon"]   # de-duplicated
    assert unknown_names("", idx) == []


def test_unknown_names_caches_corpus():
    i = OrderIndex(build_chunks([sheet("1/MP/2026", date(2026, 1, 1), ["Solar tariff"])]), use_embeddings=False)
    unknown_names("About Solar", i)
    assert i._corpus == "solar tariff"


# ---------------------------------------------------------------- ExtractiveRag
def test_extractive_answers_with_citation(idx):
    a = ExtractiveRag(idx).ask("What did the last order in 106/TT/2026 direct?")
    assert a.verified and "20.01.2027" in a.answer and a.sources[0].endswith("para 3") and a.engine == "extractive"
    assert a.retrieved and a.citations[0].chunk_id == a.retrieved[0]


def test_extractive_not_found_paths(idx):
    assert ExtractiveRag(idx).ask("anything", petition_number="999/MP/2026").answer == NOT_FOUND
    assert ExtractiveRag(idx, min_score=10).ask("Subansiri hydro tariff").answer == NOT_FOUND
    a = ExtractiveRag(idx).ask("What did the Supreme Court say in 2024?")
    assert a.answer == NOT_FOUND and a.verified


@pytest.mark.parametrize("q", ["What was decided about cricket?", "what happened to the moon?"])
def test_extractive_unrelated_question_is_not_found(idx, q):
    assert ExtractiveRag(idx).ask(q).answer == NOT_FOUND


# ---------------------------------------------------------------- LLMRag
Q106 = "What did the last order in 106/TT/2026 direct?"


def test_llm_rag_not_found_before_calling_llm(idx):
    calls = []
    r = LLMRag(idx, client=reply_client(None, calls))
    assert r.ask("What penalty did the Commission impose on NTPC in 2019?").answer == NOT_FOUND
    assert r.ask("x", petition_number="999/MP/2026").answer == NOT_FOUND
    assert LLMRag(idx, client=reply_client(None, calls), min_score=10).ask(Q106).answer == NOT_FOUND
    assert calls == []


@pytest.mark.parametrize("reply", [None, LLMRagReply(answer="dunno", found=False)])
def test_llm_rag_model_says_not_found(idx, reply):
    a = LLMRag(idx, client=reply_client(reply)).ask(Q106)
    assert a.answer == NOT_FOUND and a.verified and a.engine == "openai-rag" and a.retrieved


def test_llm_rag_prompt_has_paragraph_ids(idx):
    calls = []
    LLMRag(idx, client=reply_client(LLMRagReply(answer="a", found=False), calls), model="m").ask(Q106)
    kw = calls[0]
    assert kw["model"] == "m" and kw["temperature"] == 0 and kw["response_format"] is LLMRagReply
    assert "[ROP-106-TT-2026-20261218#p3]" in kw["messages"][1]["content"]
    assert kw["messages"][0]["content"] == rag.RAG_PROMPT


def test_llm_rag_citation_outside_retrieved_is_rejected(idx):
    other = next(c for c in idx.chunks if c.petition_number == "101/TP/2026")
    reply = LLMRagReply(answer="a", found=True, citations=[Citation(chunk_id=other.chunk_id, quote=other.text)])
    a = LLMRag(idx, client=reply_client(reply)).ask(Q106)
    assert not a.verified and "Check needed" in a.answer


def test_llm_rag_failure_falls_back_and_stays_dead(idx):
    calls = []
    class APIConnectionError(Exception):          # same name as the OpenAI SDK's network error
        pass
    err = APIConnectionError("connection refused")
    r = LLMRag(idx, client=reply_client(err, calls))
    a = r.ask(Q106)
    assert a.engine == "extractive (LLM failed: APIConnectionError)" and "20.01.2027" in a.answer
    b = r.ask("Who sought adjournment in 107/MP/2026?")
    assert b.engine.startswith("extractive") and len(calls) == 1


def test_llm_rag_default_client_and_model(idx, monkeypatch):
    import hearing_scheduler.llm as llm
    fake = reply_client(None)
    monkeypatch.setattr(llm, "make_client", lambda: fake)
    r = LLMRag(idx)
    assert r.client is fake and r.model == llm.DEFAULT_MODEL


def test_get_rag_switching(idx, monkeypatch, capsys):
    import hearing_scheduler.llm as llm
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    assert isinstance(get_rag(idx), ExtractiveRag)
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test")
    assert isinstance(get_rag(idx), LLMRag)
    assert isinstance(get_rag(idx, prefer_llm=False), ExtractiveRag)
    monkeypatch.setattr(llm, "make_client", lambda: (_ for _ in ()).throw(RuntimeError("down")))
    assert isinstance(get_rag(idx), ExtractiveRag)
    assert "using extractive answers" in capsys.readouterr().out


# ---------------------------------------------------------------- attach_evidence
def F(kind, num):
    return Flag(kind=kind, found_by="rule", petition_number=num, detail="d", human_action="do something useful")


def test_attach_evidence_only_order_flags_from_latest_order(idx):
    fs = [F("listing_vs_order", "106/TT/2026"), F("unclear_order", "112/TT/2026"), F("heavy_day", "106/TT/2026"),
          F("listing_vs_order", None), F("listing_vs_order", "999/MP/2026")]
    out = attach_evidence(fs, idx)
    assert out is fs
    assert "20.01.2027" in fs[0].evidence and fs[0].evidence.startswith("\u201c")
    assert "18.12.2026" in fs[0].evidence
    assert "11.12.2026" in fs[1].evidence
    assert fs[2].evidence is None and fs[3].evidence is None and fs[4].evidence is None


def test_attach_evidence_empty():
    assert attach_evidence([], NS()) == []
