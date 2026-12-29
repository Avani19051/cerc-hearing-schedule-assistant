"""RAG over the order sheets: "ask the order sheets".

  order sheets -> paragraph chunks (with petition, order date, paragraph no.)
               -> hybrid index: MiniLM embeddings + TF-IDF keywords
  question     -> retrieve top chunks (filtered to a petition if one is named,
                  newest order boosted when the question says last/latest)
               -> LLM answers ONLY from those chunks, quoting them (structured output)
               -> every quote is checked word for word against its chunk
               -> no good chunk? "Not found in the order sheets" (no guessing)

Without an API key, an extractive answer (the best paragraph itself) is returned.
"""
from __future__ import annotations

import os
import re
from datetime import date
from typing import List, Optional, Sequence, Tuple

import numpy as np
from pydantic import BaseModel, Field

from .orders import OrderSheet

PNUM = re.compile(r"\b\d{1,4}/[A-Z]{2,7}/\d{4}\b")
RECENT = re.compile(r"\b(last|latest|recent|most recent|current|next)\b", re.I)
EARLIEST = re.compile(r"\b(first|earlier|earliest|previous|initial)\b", re.I)
ASKS_DIRECTION = re.compile(r"\b(direct\w*|order\w*|next|listed|listing|told|asked|decid\w*|happen\w*)\b", re.I)
DIRECTION_WORDS = "list listed adjourned adjournment not before after weeks disposed reserved file reply tag notice"


class Chunk(BaseModel):
    chunk_id: str            # e.g. ROP-106-TT-2026-20261218#p3
    petition_number: str
    order_date: date
    para: int
    title: str
    text: str

    def cite(self) -> str:
        return f"{self.petition_number}, order dated {self.order_date:%d.%m.%Y}, para {self.para}"


def build_chunks(sheets: Sequence[OrderSheet]) -> List[Chunk]:
    """One chunk per numbered paragraph: orders are written paragraph by paragraph,
    so a paragraph is the natural unit to quote."""
    out = []
    for s in sheets:
        for i, p in enumerate(s.paragraphs, 1):
            out.append(Chunk(chunk_id=f"{s.doc_id}#p{i}", petition_number=s.petition_number,
                             order_date=s.order_date, para=i, title=s.title, text=p))
    return out


class OrderIndex:
    def __init__(self, chunks: Sequence[Chunk], use_embeddings: bool = True,
                 model_name: str = "all-MiniLM-L6-v2", w_emb: float = 0.6):
        from sklearn.feature_extraction.text import TfidfVectorizer
        self.chunks = list(chunks)
        texts = [c.text for c in self.chunks]          # petition filtering is done by metadata, not words
        self.tfidf = TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True, stop_words="english").fit(texts)
        from sklearn.preprocessing import normalize
        self._normalize = normalize
        self.T = normalize(self.tfidf.transform(texts))          # sparse: memory grows with words used, not vocab
        self.backend, self.E, self._model, self.w_emb = "tfidf", None, None, w_emb
        if use_embeddings:
            try:
                from sentence_transformers import SentenceTransformer
                self._model = SentenceTransformer(model_name)
                self.E = self._model.encode([c.text for c in self.chunks], normalize_embeddings=True)
                self.backend = f"hybrid:{model_name}+tfidf"
            except Exception:
                self.E = None
        # paragraphs repeated word for word across many orders ("dictated in open court") say nothing
        # about the case, so they are pushed down
        from collections import Counter
        seen = Counter(_clean(c.text) for c in self.chunks)
        n_docs = len({c.chunk_id.split("#")[0] for c in self.chunks})
        cutoff = max(3, int(0.25 * n_docs))          # repeated in a quarter of all orders = boilerplate
        self.boiler = np.array([seen[_clean(c.text)] >= cutoff for c in self.chunks])
        self.latest, self.earliest, self.by_petition = {}, {}, {}
        for i, c in enumerate(self.chunks):
            n = c.petition_number
            self.latest[n] = max(self.latest.get(n, c.order_date), c.order_date)
            self.earliest[n] = min(self.earliest.get(n, c.order_date), c.order_date)
            self.by_petition.setdefault(n, []).append(i)
        self.by_petition = {n: np.array(ix) for n, ix in self.by_petition.items()}

    @staticmethod
    def _norm(m):
        n = np.linalg.norm(m, axis=1, keepdims=True)
        return m / np.where(n == 0, 1, n)

    def search(self, query: str, petition_number: Optional[str] = None, k: int = 4) -> List[Tuple[Chunk, float]]:
        petition_number = petition_number or next(iter(PNUM.findall(query.upper())), None)
        if petition_number is None and ASKS_DIRECTION.search(query):
            # two-step retrieval: "what was decided about Khavda?" -> find the petition by subject,
            # then read that petition's directions
            first = self._search(query, None, 1, expand=False)
            if first:
                petition_number = first[0][0].petition_number
                # step 2 searches for directions only: the subject words already did their job in step 1
                step2 = DIRECTION_WORDS + (" first earlier" if EARLIEST.search(query) else " last")
                return self._search(step2, petition_number, k, expand=False, recent_default=True)
        return self._search(query, petition_number, k, expand=True)

    def _search(self, query: str, petition_number: Optional[str], k: int, expand: bool = True,
                recent_default: bool = False) -> List[Tuple[Chunk, float]]:
        # query expansion: "what did the order direct" should match how orders actually phrase directions
        kw_query = f"{query} {DIRECTION_WORDS}" if expand and ASKS_DIRECTION.search(query) else query
        # score only the rows we need: one petition's paragraphs when a petition is named
        rows = self.by_petition.get(petition_number, np.array([], dtype=int)) if petition_number \
            else np.arange(len(self.chunks))
        if len(rows) == 0:
            return []
        q_t = self._normalize(self.tfidf.transform([kw_query]))
        score = (self.T[rows] @ q_t.T).toarray().ravel()
        if self.E is not None:
            q_e = self._model.encode([query], normalize_embeddings=True)[0]
            score = self.w_emb * (self.E[rows] @ q_e) + (1 - self.w_emb) * score
        want_recent = bool(RECENT.search(query)) or (recent_default and not EARLIEST.search(query))
        want_first = bool(EARLIEST.search(query)) and not want_recent
        ranked = []
        for j, i in enumerate(rows):
            c = self.chunks[i]
            s = float(score[j]) - (0.3 if self.boiler[i] else 0.0)
            if want_recent and c.order_date == self.latest[c.petition_number]:
                s += 0.15          # "last order" questions should land on the newest order
            if want_first and c.order_date == self.earliest[c.petition_number]:
                s += 0.15
            ranked.append((c, s))
        ranked.sort(key=lambda x: -x[1])
        return ranked[:k]


# ---------------------------------------------------------------- answers
class Citation(BaseModel):
    chunk_id: str = Field(description="id of the paragraph being quoted, exactly as given")
    quote: str = Field(description="exact words copied from that paragraph that support the answer")


class LLMRagReply(BaseModel):
    answer: str = Field(description="1-3 plain sentences, using only the paragraphs given")
    citations: List[Citation] = []
    found: bool = Field(description="false if the paragraphs do not answer the question")


class RagAnswer(BaseModel):
    question: str
    answer: str
    citations: List[Citation] = []
    sources: List[str] = []          # human-readable "petition, order date, para"
    verified: bool = False           # set by the checker, never by the model
    retrieved: List[str] = []        # chunk ids the model was shown
    engine: str = ""


def _clean(s: str) -> str:
    return re.sub(r"\s+", " ", re.sub(r"[“”\"']", "", s)).strip().lower()


def verify(ans: RagAnswer, chunks: Sequence[Chunk]) -> RagAnswer:
    """Every citation must point to a retrieved chunk and its quote must appear in it."""
    by_id = {c.chunk_id: c for c in chunks}
    good, bad = [], []
    for c in ans.citations:
        ch = by_id.get(c.chunk_id)
        (good if ch is not None and c.quote and _clean(c.quote) in _clean(ch.text) else bad).append(c)
    ans.citations = good
    ans.sources = [by_id[c.chunk_id].cite() for c in good]
    ans.verified = bool(good) and not bad
    if bad:
        ans.answer += " [Check needed: part of this answer cited text that is not in the order sheets.]"
    return ans


NOT_FOUND = "Not found in the order sheets. Please check the physical file."

GENERIC = {"commission", "cerc", "petition", "petitioner", "respondent", "order", "orders", "what", "who", "when",
           "which", "was", "is", "did", "the", "in", "a", "an", "of", "for", "list", "hearing"}


def unknown_names(question: str, index: "OrderIndex") -> List[str]:
    """Names, acronyms and years in the question that appear nowhere in the order sheets.
    If staff ask about 'NTPC in 2019' and no order mentions either, the honest answer is 'not found'."""
    q = PNUM.sub(" ", question)
    words = re.findall(r"\b[A-Z][A-Za-z]+\b|\b[A-Z]{2,}\b|\b(?:19|20)\d{2}\b", q)
    first = re.match(r"\s*(\w+)", q)
    words = [w for w in words if w.lower() not in GENERIC and not (first and w == first.group(1))]
    corpus = getattr(index, "_corpus", None)
    if corpus is None:
        corpus = index._corpus = " ".join(c.text.lower() for c in index.chunks)
    return [w for w in dict.fromkeys(words) if w.lower() not in corpus]

RAG_PROMPT = """You answer questions from CERC registry staff using ONLY the order-sheet paragraphs below.
Each paragraph starts with its id in square brackets, then the petition, order date and paragraph number.
Rules:
- If the paragraphs do not answer the question, set found=false and say so. Do not guess.
- Every fact in your answer must be supported by a citation: the paragraph id and the exact words you rely on.
- When asked about the last order, use the most recent order date.
- Never suggest, change or predict a hearing date."""


class LLMRag:
    name = "openai-rag"

    def __init__(self, index: OrderIndex, client=None, model: Optional[str] = None, min_score: float = 0.12):
        if client is None:
            from .llm import make_client
            client = make_client()
        from .llm import DEFAULT_MODEL, _parse_client
        self.index, self.client, self.model = index, client, model or DEFAULT_MODEL
        self._parse, self.min_score = _parse_client, min_score

    def ask(self, question: str, petition_number: Optional[str] = None) -> RagAnswer:
        hits = self.index.search(question, petition_number)
        ret = [c.chunk_id for c, _ in hits]
        if not hits or hits[0][1] < self.min_score or unknown_names(question, self.index):
            return RagAnswer(question=question, answer=NOT_FOUND, retrieved=ret, verified=True, engine=self.name)
        ctx = "\n".join(f"[{c.chunk_id}] ({c.cite()}) {c.text}" for c, _ in hits)
        try:
            if getattr(self, "_dead", None):     # failed once already: go straight to the fallback
                raise self._dead
            return self._llm_answer(question, ctx, hits, ret)
        except Exception as e:              # API down, no credits, bad key: answer from the paragraph itself
            self._dead = e
            a = ExtractiveRag(self.index, self.min_score).ask(question, petition_number)
            a.engine = f"extractive (LLM failed: {type(e).__name__})"
            return a

    def _llm_answer(self, question, ctx, hits, ret) -> "RagAnswer":
        res = self._parse(self.client)(
            model=self.model, temperature=0, response_format=LLMRagReply,
            messages=[{"role": "system", "content": RAG_PROMPT},
                      {"role": "user", "content": f"Paragraphs:\n{ctx}\n\nQuestion: {question}"}])
        r = res.choices[0].message.parsed
        if r is None or not r.found:
            return RagAnswer(question=question, answer=NOT_FOUND, retrieved=ret, verified=True, engine=self.name)
        return verify(RagAnswer(question=question, answer=r.answer, citations=r.citations, retrieved=ret,
                                engine=self.name), [c for c, _ in hits])


class ExtractiveRag:
    """No-LLM fallback: return the best paragraph itself, with its citation."""
    name = "extractive"

    def __init__(self, index: OrderIndex, min_score: float = 0.12):
        self.index, self.min_score = index, min_score

    def ask(self, question: str, petition_number: Optional[str] = None) -> RagAnswer:
        hits = self.index.search(question, petition_number)
        ret = [c.chunk_id for c, _ in hits]
        if not hits or hits[0][1] < self.min_score or unknown_names(question, self.index):
            return RagAnswer(question=question, answer=NOT_FOUND, retrieved=ret, verified=True, engine=self.name)
        c = hits[0][0]
        return verify(RagAnswer(question=question, answer=f"{c.text} ({c.cite()})",
                                citations=[Citation(chunk_id=c.chunk_id, quote=c.text)], retrieved=ret,
                                engine=self.name), [h for h, _ in hits])


def get_rag(index: OrderIndex, prefer_llm: bool = True):
    if prefer_llm and os.environ.get("OPENAI_API_KEY"):
        try:
            return LLMRag(index)
        except Exception as e:
            print(f"LLM unavailable ({e}); using extractive answers")
    return ExtractiveRag(index)


DIRECTIVE_QUERY = "directed listed list adjourned not before after weeks disposed reserved order hearing"


def attach_evidence(flags, index: OrderIndex):
    """Give each order-related flag the paragraph of the petition's latest order that it rests on."""
    for f in flags:
        if f.kind not in ("listing_vs_order", "unclear_order") or not f.petition_number:
            continue
        hits = [(c, s) for c, s in index.search(DIRECTIVE_QUERY, f.petition_number, k=8)
                if c.order_date == index.latest.get(c.petition_number)]
        if hits:
            c = hits[0][0]
            f.evidence = f"\u201c{c.text}\u201d ({c.cite()})"
    return flags
