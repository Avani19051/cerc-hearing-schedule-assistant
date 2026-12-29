"""RAG tests: retrieval, quote checking, refusing to guess."""
from types import SimpleNamespace as NS

from hearing_scheduler.evals import eval_rag
from hearing_scheduler.orders import make_order_sheets
from hearing_scheduler.pipeline import run
from hearing_scheduler.rag import (NOT_FOUND, Citation, ExtractiveRag, LLMRag, LLMRagReply, OrderIndex, RagAnswer,
                                   build_chunks, verify)


def index():
    return OrderIndex(build_chunks(make_order_sheets()), use_embeddings=False)


def test_chunks_carry_their_source():
    ch = build_chunks(make_order_sheets())
    assert all(c.petition_number and c.order_date and c.para >= 1 for c in ch)
    assert len({c.chunk_id for c in ch}) == len(ch)


def test_retrieval_and_answers_pass_eval():
    idx = index()
    rep = eval_rag(ExtractiveRag(idx), idx)
    assert rep["retrieval_hit@3"] == "6/6", rep["rows"]
    assert rep["answers_right"] == "8/8", rep["rows"]


def test_last_order_beats_earlier_order():
    hits = index().search("What did the last order in 106/TT/2026 direct?")
    assert hits[0][0].chunk_id == "ROP-106-TT-2026-20261218#p3"


def test_unanswerable_question_is_not_guessed():
    a = ExtractiveRag(index()).ask("What penalty did the Commission impose on NTPC in 2019?")
    assert a.answer == NOT_FOUND


def test_fake_quote_is_caught():
    idx = index()
    real = idx.chunks[2]
    ans = RagAnswer(question="q", answer="x", citations=[
        Citation(chunk_id=real.chunk_id, quote=real.text[:30]),
        Citation(chunk_id=real.chunk_id, quote="the Commission imposed a penalty of Rs 10 lakh")])
    out = verify(ans, idx.chunks)
    assert not out.verified and len(out.citations) == 1 and "Check needed" in out.answer


def _client(reply):
    return NS(chat=NS(completions=NS(parse=lambda **kw: NS(choices=[NS(message=NS(parsed=reply))]))))


def test_llm_rag_with_real_quote_is_verified():
    reply = LLMRagReply(answer="The order says not before 20 January 2027.", found=True, citations=[
        Citation(chunk_id="ROP-106-TT-2026-20261218#p3", quote="List not before 20.01.2027")])
    a = LLMRag(index(), client=_client(reply)).ask("What did the last order in 106/TT/2026 direct?")
    assert a.verified and a.sources == ["106/TT/2026, order dated 18.12.2026, para 3"]


def test_llm_rag_invented_quote_is_flagged():
    reply = LLMRagReply(answer="It was listed for 30 January.", found=True, citations=[
        Citation(chunk_id="ROP-106-TT-2026-20261218#p3", quote="list on 30.01.2027")])
    a = LLMRag(index(), client=_client(reply)).ask("What did the last order in 106/TT/2026 direct?")
    assert not a.verified and "Check needed" in a.answer


def test_order_flags_carry_their_paragraph():
    r = run(prefer_llm=False, use_embeddings=False, briefs=False)
    f = next(f for f in r.flags if f.kind == "listing_vs_order" and f.petition_number == "106/TT/2026")
    assert f.evidence and "20.01.2027" in f.evidence and "para 3" in f.evidence


def test_agent_can_search_orders():
    r = run(prefer_llm=False, use_embeddings=False, briefs=False)
    out = r.qa.data.search_orders("what was directed", "104/MP/2026")
    assert out["results"] and out["results"][0]["source"].startswith("104/MP/2026")


def test_app_survives_llm_failure(monkeypatch):
    """No credits / bad key / API down: every AI step falls back instead of crashing."""
    import hearing_scheduler.llm as llm, hearing_scheduler.rag as rag, hearing_scheduler.qa as qa
    monkeypatch.setenv("OPENAI_API_KEY", "test")
    broken = NS(chat=NS(completions=NS(parse=lambda **kw: (_ for _ in ()).throw(RuntimeError("429")),
                                       create=lambda **kw: (_ for _ in ()).throw(RuntimeError("429")))))
    import hearing_scheduler.pipeline as pl
    monkeypatch.setattr(pl, "get_extractor", lambda prefer_llm=True: llm.OpenAIExtractor(client=broken))
    monkeypatch.setattr(pl, "get_brief_writer", lambda prefer_llm=True: llm.OpenAIBriefWriter(client=broken))
    monkeypatch.setattr(pl, "get_rag", lambda index, prefer_llm=True: rag.LLMRag(index, client=broken))
    monkeypatch.setattr(pl, "get_qa", lambda data, prefer_llm=True, today=None: qa.ScheduleAgent(data, client=broken, today=today))
    r = pl.run(prefer_llm=True, use_embeddings=False)
    assert "LLM failed" in r.used["notes"] and "LLM failed" in r.used["briefs"]
    assert "20.01.2027" in r.rag.ask("What did the last order in 106/TT/2026 direct?").answer
    assert "15 Jan" in r.qa.ask("When is 106/TT/2026 listed?").answer
