from __future__ import annotations

import pickle
from math import sqrt
from typing import Any

from ai_recruiter.preprocessing.normalize import tokenize

STOPWORDS = {
    "the",
    "and",
    "with",
    "for",
    "that",
    "have",
    "this",
    "from",
    "into",
    "your",
    "what",
    "will",
    "been",
    "they",
    "their",
    "about",
    "where",
    "which",
    "most",
    "need",
    "strong",
}


class SemanticRetriever:
    """Dependency-light retrieval with optional sklearn acceleration."""

    def __init__(self, use_sklearn_if_available: bool = True, use_lsa: bool = False) -> None:
        self.use_sklearn_if_available = use_sklearn_if_available
        self.use_lsa = use_lsa
        self._candidate_ids: list[str] = []
        self._documents: list[str] = []
        self._token_sets: list[set[str]] = []
        self._backend = "token_overlap"
        self._vectorizer = None
        self._matrix = None
        self._svd = None
        self._dense_matrix = None

    def fit(self, candidate_rows: list[dict[str, Any]]) -> None:
        self._candidate_ids = [row["candidate_id"] for row in candidate_rows]
        self._documents = [row["_candidate_text"] for row in candidate_rows]
        self._token_sets = [self._signature_tokens(doc) for doc in self._documents]
        if not self.use_sklearn_if_available:
            return
        try:
            from sklearn.feature_extraction.text import TfidfVectorizer
            from sklearn.preprocessing import normalize
        except ImportError:
            return
        vectorizer = TfidfVectorizer(
            analyzer="word",
            ngram_range=(1, 2),
            min_df=2,
            max_df=0.98,
            max_features=60000,
        )
        matrix = vectorizer.fit_transform(self._documents)
        self._vectorizer = vectorizer
        self._matrix = normalize(matrix)
        if self.use_lsa:
            try:
                from sklearn.decomposition import TruncatedSVD

                svd = TruncatedSVD(n_components=128, random_state=42)
                dense = normalize(svd.fit_transform(self._matrix))
                self._svd = svd
                self._dense_matrix = dense
                self._backend = "tfidf_lsa"
                return
            except Exception:
                self._svd = None
                self._dense_matrix = None
        self._backend = "tfidf"

    def search(self, query_text: str, top_k: int) -> list[tuple[str, float]]:
        if self._backend in {"tfidf", "tfidf_lsa"} and self._vectorizer is not None and self._matrix is not None:
            query_vector = self._vectorizer.transform([query_text])
            if self._backend == "tfidf_lsa" and self._svd is not None and self._dense_matrix is not None:
                from sklearn.preprocessing import normalize

                dense_query = normalize(self._svd.transform(query_vector))
                scores = (self._dense_matrix @ dense_query.T).ravel()
            else:
                scores = (self._matrix @ query_vector.T).toarray().ravel()
            ranked = sorted(
                zip(self._candidate_ids, scores.tolist(), strict=False),
                key=lambda item: (-item[1], item[0]),
            )
            return [(candidate_id, float(score)) for candidate_id, score in ranked[:top_k]]
        return self._search_with_token_overlap(query_text, top_k)

    def serialize(self) -> bytes:
        payload = {
            "use_sklearn_if_available": self.use_sklearn_if_available,
            "use_lsa": self.use_lsa,
            "candidate_ids": self._candidate_ids,
            "documents": self._documents,
            "token_sets": self._token_sets,
            "backend": self._backend,
            "vectorizer": self._vectorizer,
            "matrix": self._matrix,
            "svd": self._svd,
            "dense_matrix": self._dense_matrix,
        }
        return pickle.dumps(payload, protocol=pickle.HIGHEST_PROTOCOL)

    @classmethod
    def deserialize(cls, payload: bytes) -> "SemanticRetriever":
        data = pickle.loads(payload)
        retriever = cls(
            use_sklearn_if_available=data["use_sklearn_if_available"],
            use_lsa=data.get("use_lsa", False),
        )
        retriever._candidate_ids = data["candidate_ids"]
        retriever._documents = data["documents"]
        retriever._token_sets = data["token_sets"]
        retriever._backend = data["backend"]
        retriever._vectorizer = data["vectorizer"]
        retriever._matrix = data["matrix"]
        retriever._svd = data["svd"]
        retriever._dense_matrix = data["dense_matrix"]
        return retriever

    def _search_with_token_overlap(self, query_text: str, top_k: int) -> list[tuple[str, float]]:
        query_tokens = self._signature_tokens(query_text)
        query_norm = sqrt(len(query_tokens)) or 1.0
        results: list[tuple[str, float]] = []
        for candidate_id, candidate_tokens in zip(
            self._candidate_ids,
            self._token_sets,
            strict=False,
        ):
            overlap = len(query_tokens & candidate_tokens)
            candidate_norm = sqrt(len(candidate_tokens)) or 1.0
            score = overlap / (query_norm * candidate_norm)
            results.append((candidate_id, score))
        results.sort(key=lambda item: (-item[1], item[0]))
        return results[:top_k]

    @staticmethod
    def _signature_tokens(text: str) -> set[str]:
        return {
            token
            for token in tokenize(text)
            if len(token) > 2 and token not in STOPWORDS
        }
