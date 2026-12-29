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
