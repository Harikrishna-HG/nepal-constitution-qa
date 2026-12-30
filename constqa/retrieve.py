"""Find the passages most likely to answer a question: keyword search, meaning search, or both."""
import hashlib
import math
import re
from collections import Counter

import numpy as np

from .corpus import DATA, Passage

EMBED_MODEL = "intfloat/multilingual-e5-small"
EMBED_REVISION = "614241f622f53c4eeff9890bdc4f31cfecc418b3"
METHODS = ("keyword", "meaning", "hybrid")


def tokens(text: str) -> list[str]:
    # Dropping a final "s" is enough for "member" to match "members".
    return [w[:-1] if len(w) > 3 and w.endswith("s") else w for w in re.findall(r"\w+", text.lower())]


class BM25:
    """Keyword search: rare words that appear often in a short passage score highest."""

    def __init__(self, texts: list[str], k1: float = 1.5, b: float = 0.75):
        self.docs = [Counter(tokens(t)) for t in texts]
        lengths = np.array([sum(d.values()) for d in self.docs])
        self.norm = k1 * (1 - b + b * lengths / lengths.mean())
        self.k1 = k1
        df = Counter(w for d in self.docs for w in d)
        self.idf = {w: math.log(1 + (len(texts) - n + 0.5) / (n + 0.5)) for w, n in df.items()}

    def scores(self, query: str) -> np.ndarray:
        out = np.zeros(len(self.docs))
        for w in set(tokens(query)) & self.idf.keys():
            tf = np.array([d[w] for d in self.docs])
            out += self.idf[w] * tf * (self.k1 + 1) / (tf + self.norm)
        return out


class Embedder:
    """Turns text into vectors so that similar meanings are close, across languages. Runs on the CPU."""

    def __init__(self):
        from transformers import AutoModel, AutoTokenizer

        self.tok = AutoTokenizer.from_pretrained(EMBED_MODEL, revision=EMBED_REVISION)
        self.model = AutoModel.from_pretrained(EMBED_MODEL, revision=EMBED_REVISION).eval()

    def __call__(self, texts: list[str], kind: str) -> np.ndarray:
        import torch

        out = []
        for i in range(0, len(texts), 16):
            # This model was trained with a "query: " or "passage: " prefix on every text.
            batch = [f"{kind}: {t}" for t in texts[i : i + 16]]
            enc = self.tok(batch, padding=True, truncation=True, max_length=512, return_tensors="pt")
            with torch.inference_mode():
                hidden = self.model(**enc).last_hidden_state
            mask = enc["attention_mask"].unsqueeze(-1)
            mean = (hidden * mask).sum(1) / mask.sum(1)
            out.append(torch.nn.functional.normalize(mean, dim=1).numpy())
        return np.concatenate(out)


def ranks(scores: np.ndarray) -> np.ndarray:
    r = np.empty(len(scores))
    r[np.argsort(-scores, kind="stable")] = np.arange(len(scores))
    return r


class Retriever:
    def __init__(self, passages: list[Passage], embed=None):
        self.passages = passages
        self.embed = embed or Embedder()
        texts = [p.full for p in passages]
        self.bm25 = BM25(texts)
        self.vectors = self._vectors(texts, cache=embed is None)

    def _vectors(self, texts, cache):
        if not cache:
            return self.embed(texts, "passage")
        key = hashlib.sha256("\n".join([EMBED_REVISION, *texts]).encode()).hexdigest()[:16]
        path = DATA / f"vectors-{key}.npy"  # a changed text or model gets a new file
        if path.exists():
            return np.load(path)
        vectors = self.embed(texts, "passage")
        np.save(path, vectors)
        return vectors

    def search(self, query: str, method: str = "meaning", k: int = 5) -> list[Passage]:
        if method not in METHODS:
            raise ValueError(f"method must be one of {METHODS}")
        if method == "keyword":
            scores = self.bm25.scores(query)
        else:
            scores = self.vectors @ self.embed([query], "query")[0]
        if method == "hybrid":
            # Reciprocal rank fusion: add up 1/(60 + rank), so the two score scales never mix.
            scores = 1 / (60 + ranks(scores)) + 1 / (60 + ranks(self.bm25.scores(query)))
        return [self.passages[i] for i in np.argsort(-scores, kind="stable")[:k]]
