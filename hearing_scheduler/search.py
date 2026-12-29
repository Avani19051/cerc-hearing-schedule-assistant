"""Semantic search over petition subjects: find matters that may need to be heard together.

Uses sentence-transformers (all-MiniLM-L6-v2, the model v1 loaded but never used)
when it is installed, and falls back to TF-IDF otherwise. Either way the output
is a ranked list with scores, and the threshold is a setting, not a guess hidden in code.

Scale: nothing here builds an N x N matrix. Similarity is computed in row blocks
and only pairs at or above the threshold are kept, so 50,000 petitions fit in
well under 2 GB (the old dense version ran out of memory at 20,000).
"""
from __future__ import annotations

from typing import Dict, List, Optional, Sequence, Set, Tuple

import numpy as np
from scipy import sparse
from scipy.sparse.csgraph import connected_components

from .models import Petition

BLOCK = 1024           # rows of the similarity matrix computed at a time


class RelatedFinder:
    def __init__(self, petitions: Sequence[Petition], threshold: Optional[float] = None,
                 use_embeddings: bool = True, model_name: str = "all-MiniLM-L6-v2"):
        self.ids = [p.petition_number for p in petitions]
        texts = [p.subject or "" for p in petitions]
        self._texts = texts
        self._index = {pid: i for i, pid in enumerate(self.ids)}
        self.backend = "tfidf"
        self._vectorizer = None
        self.vecs = None                      # dense (embeddings) or sparse (tf-idf), rows L2-normalised
        if use_embeddings and texts:
            try:
                from sentence_transformers import SentenceTransformer
                self._model = SentenceTransformer(model_name)
                self.vecs = np.asarray(self._model.encode(texts, normalize_embeddings=True), dtype=np.float32)
                self.backend = f"embeddings:{model_name}"
            except Exception:
                self.vecs = None
        if self.vecs is None:
            from sklearn.feature_extraction.text import TfidfVectorizer
            v = TfidfVectorizer(ngram_range=(1, 2), stop_words="english", dtype=np.float32)   # rows already L2-normalised
            try:
                self.vecs = v.fit_transform(texts).tocsr()
                self._vectorizer = v              # fitted once; search() only transforms the query
            except ValueError:                    # no petitions, or every subject empty / only stop words
                self.vecs = sparse.csr_matrix((len(texts), 0), dtype=np.float32)
        self.threshold = threshold if threshold is not None else (0.85 if self.backend != "tfidf" else 0.6)
        self._pairs = self._above_threshold()

    # ------------------------------------------------------------------ internals
    def _block_sims(self, rows: slice):
        part = self.vecs[rows] @ self.vecs.T
        return part.toarray() if sparse.issparse(part) else np.asarray(part)

    def _above_threshold(self) -> sparse.csr_matrix:
        """Sparse matrix holding only the pairs (i != j) with similarity >= threshold."""
        n = len(self.ids)
        if n == 0 or self.vecs.shape[1] == 0:
            return sparse.csr_matrix((n, n), dtype=np.float32)
        r_all, c_all, v_all = [], [], []
        for start in range(0, n, BLOCK):
            sims = self._block_sims(slice(start, min(start + BLOCK, n)))
            r, c = np.nonzero(sims >= self.threshold - 1e-6)
            keep = (r + start) != c
            r, c = r[keep], c[keep]
            r_all.append(r + start); c_all.append(c); v_all.append(sims[r, c].astype(np.float32))
        rows, cols, vals = (np.concatenate(x) for x in (r_all, c_all, v_all))
        return sparse.csr_matrix((vals, (rows, cols)), shape=(n, n))

    def _query_vec(self, query: str):
        if self.backend.startswith("embeddings"):
            return np.asarray(self._model.encode([query], normalize_embeddings=True)[0], dtype=np.float32)
        if self._vectorizer is None:
            return None
        return self._vectorizer.transform([query])

    # ------------------------------------------------------------------ public API
    def search(self, query: str, k: int = 5) -> List[Tuple[str, float]]:
        """Free-text search, e.g. 'change in law GST solar'. Only real matches (score > 0) are returned."""
        if not (query or "").strip() or not self.ids:
            return []
        q = self._query_vec(query)
        if q is None:
            return []
        scores = self.vecs @ q.T if sparse.issparse(q) else self.vecs @ q
        scores = np.asarray(scores.toarray() if sparse.issparse(scores) else scores, dtype=float).ravel()
        if k < len(scores):
            top = np.argpartition(-scores, k)[:k]
            top = top[np.argsort(-scores[top])]
        else:
            top = np.argsort(-scores)
        return [(self.ids[i], float(scores[i])) for i in top if scores[i] > 1e-9]

    @property
    def sim(self) -> np.ndarray:
        """Dense similarity matrix, for small inputs and debugging only (it is N x N)."""
        if len(self.ids) > 5000:
            raise MemoryError("sim is N x N; use related() or groups() for large inputs")
        if self.vecs.shape[1] == 0:
            return np.zeros((len(self.ids), len(self.ids)))
        return self._block_sims(slice(0, len(self.ids)))

    def related(self, petition_number: str, k: int = 5) -> List[str]:
        i = self._index.get(petition_number)
        if i is None:
            return []
        row = self._pairs.getrow(i)
        order = np.argsort(-row.data, kind="stable")
        return [self.ids[row.indices[j]] for j in order][:k]

    def groups(self) -> List[Set[str]]:
        """Connected groups of petitions whose subjects match above the threshold."""
        n = len(self.ids)
        if n == 0 or self._pairs.nnz == 0:
            return []
        _, labels = connected_components(self._pairs, directed=False)
        members: Dict[int, List[int]] = {}
        for i, lab in enumerate(labels):
            members.setdefault(int(lab), []).append(i)
        return [{self.ids[j] for j in comp} for comp in members.values() if len(comp) > 1]
