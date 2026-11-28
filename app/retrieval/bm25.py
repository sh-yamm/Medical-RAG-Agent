"""Small in-house BM25 (Okapi). Exists because clinical abbreviations (CHF, MDD, CKD) are lexical
signals dense embeddings sometimes miss; tokens are expanded so "CHF" also matches "heart failure"."""
import math
import re
from collections import Counter

import numpy as np

ABBREV: dict[str, list[str]] = {
    "chf": ["heart", "failure"],
    "hf": ["heart", "failure"],
    "hfref": ["heart", "failure"],
    "mdd": ["major", "depressive", "disorder"],
    "ckd": ["chronic", "kidney", "disease"],
    "t2dm": ["type", "2", "diabetes"],
    "dm2": ["type", "2", "diabetes"],
    "dm": ["diabetes"],
    "copd": ["chronic", "obstructive", "pulmonary", "disease"],
    "cva": ["stroke"],
    "afib": ["atrial", "fibrillation"],
    "htn": ["hypertension"],
    "r/o": ["rule", "out"],
}
_TOKEN = re.compile(r"r/o|[a-z0-9]+(?:\.[0-9]+)?")


def expand_query(query: str) -> str:
    """Append the meaning of clinical abbreviations so the dense embedder sees them too.
    Measured: "Is CHF supported for P-102?" scored cosine 0.11 against its own evidence; expanded, 0.31."""
    low = query.lower()
    extra = [" ".join(v) for k, v in ABBREV.items()
             if k not in ("dm", "hf") and re.search(r"(?<![a-z0-9])" + re.escape(k) + r"(?![a-z0-9])", low)]
    return f"{query} ({'; '.join(extra)})" if extra else query


def tokenize(text: str) -> list[str]:
    out = []
    for tok in _TOKEN.findall(text.lower()):
        out.append(tok)
        out.extend(ABBREV.get(tok, []))
    return out


class BM25:
    def __init__(self, corpus_tokens: list[list[str]], k1: float = 1.5, b: float = 0.75):
        self.k1, self.b = k1, b
        self.docs = [Counter(toks) for toks in corpus_tokens]
        self.lens = np.array([len(t) for t in corpus_tokens], dtype="float32")
        self.avgdl = float(self.lens.mean()) if len(self.lens) else 0.0
        n = len(corpus_tokens)
        df = Counter(tok for toks in corpus_tokens for tok in set(toks))
        self.idf = {t: math.log(1 + (n - f + 0.5) / (f + 0.5)) for t, f in df.items()}

    def scores(self, query_tokens: list[str]) -> np.ndarray:
        out = np.zeros(len(self.docs), dtype="float32")
        for t in set(query_tokens):
            idf = self.idf.get(t)
            if idf is None:
                continue
            for i, doc in enumerate(self.docs):
                f = doc.get(t, 0)
                if f:
                    denom = f + self.k1 * (1 - self.b + self.b * self.lens[i] / self.avgdl)
                    out[i] += idf * f * (self.k1 + 1) / denom
        return out
