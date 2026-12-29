"""Semantic search over petition subjects: find matters that may need to be heard together.

Uses sentence-transformers (all-MiniLM-L6-v2, the model v1 loaded but never used)
when it is installed, and falls back to TF-IDF otherwise. Either way the output
is a ranked list with scores, and the threshold is a setting, not a guess hidden in code.
"""
from __future__ import annotations

from typing import Dict, List, Optional, Sequence, Set, Tuple

import numpy as np

from .models import Petition


class RelatedFinder:
    def __init__(self, petitions: Sequence[Petition], threshold: Optional[float] = None,
                 use_embeddings: bool = True, model_name: str = "all-MiniLM-L6-v2"):
        self.ids = [p.petition_number for p in petitions]
        texts = [p.subject or "" for p in petitions]
        self._texts = texts
        self.backend = "tfidf"
        vecs = None
        if use_embeddings:
            try:
                from sentence_transformers import SentenceTransformer
                self._model = SentenceTransformer(model_name)
                vecs = self._model.encode(texts, normalize_embeddings=True)
                self.backend = f"embeddings:{model_name}"
            except Exception:
                vecs = None
        if vecs is None:
            from sklearn.feature_extraction.text import TfidfVectorizer
            m = TfidfVectorizer(ngram_range=(1, 2), stop_words="english").fit_transform(texts)
            vecs = m.toarray()
            norms = np.linalg.norm(vecs, axis=1, keepdims=True)
            vecs = vecs / np.where(norms == 0, 1, norms)
        self.vecs = np.asarray(vecs, dtype=float)
        self.sim = self.vecs @ self.vecs.T
        self.threshold = threshold if threshold is not None else (0.85 if self.backend != "tfidf" else 0.6)
        self._index = {pid: i for i, pid in enumerate(self.ids)}

    def search(self, query: str, k: int = 5) -> List[Tuple[str, float]]:
        """Free-text search, e.g. 'change in law GST solar'."""
        if self.backend.startswith("embeddings"):
            q = self._model.encode([query], normalize_embeddings=True)[0]
        else:
            from sklearn.feature_extraction.text import TfidfVectorizer
            v = TfidfVectorizer(ngram_range=(1, 2), stop_words="english")
            m = v.fit_transform([*self._texts, query]).toarray()
            m = m / np.where(np.linalg.norm(m, axis=1, keepdims=True) == 0, 1, np.linalg.norm(m, axis=1, keepdims=True))
            q, base = m[-1], m[:-1]
            scores = base @ q
            order = np.argsort(-scores)[:k]
            return [(self.ids[i], float(scores[i])) for i in order]
        scores = self.vecs @ q
        order = np.argsort(-scores)[:k]
        return [(self.ids[i], float(scores[i])) for i in order]

    def related(self, petition_number: str, k: int = 5) -> List[str]:
        i = self._index.get(petition_number)
        if i is None:
            return []
        order = np.argsort(-self.sim[i])
        return [self.ids[j] for j in order if j != i and self.sim[i, j] >= self.threshold][:k]

    def groups(self) -> List[Set[str]]:
        """Connected groups of petitions whose subjects match above the threshold."""
        n, seen, out = len(self.ids), set(), []
        for i in range(n):
            if i in seen:
                continue
            stack, comp = [i], set()
            while stack:
                a = stack.pop()
                if a in comp:
                    continue
                comp.add(a)
                stack.extend(j for j in range(n) if j not in comp and self.sim[a, j] >= self.threshold)
            seen |= comp
            if len(comp) > 1:
                out.append({self.ids[j] for j in comp})
        return out
