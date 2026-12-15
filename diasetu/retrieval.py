"""Sparse, dense and graph retrieval with reciprocal rank fusion and cross-encoder reranking."""
import re
from pathlib import Path
import numpy as np
from rank_bm25 import BM25Okapi

TOK = re.compile(r"[a-z0-9]+(?:\.[0-9]+)?")
STOP = set("the a an of and or to in on for with is are was were be been by as at from that this these those it its "
           "which who what when how why does do did can could should would may might has have had not no yes".split())


def toks(t):
    return [w for w in TOK.findall((t or "").lower()) if w not in STOP]


class Retriever:
    def __init__(self, corpus, models, kg, out_dir, log):
        self.P = corpus
        self.models, self.kg = models, kg
        self.texts = [f"{p['title']}. {p['text']}" for p in corpus]
        self.bm25 = BM25Okapi([toks(t) for t in self.texts], k1=0.9, b=0.4)
        emb_p = Path(out_dir) / "corpus_emb.npy"
        if emb_p.exists() and np.load(emb_p, mmap_mode="r").shape[0] == len(corpus):
            self.E = np.load(emb_p)
        else:
            log(f"[retrieval] encoding {len(corpus)} passages ...")
            self.E = models.embedder.encode(self.texts, batch_size=64)
            np.save(emb_p, self.E)
        # passage -> KG node mentions (for graph retrieval)
        self.node_index = {}
        for i, t in enumerate(self.texts):
            for n in kg.link(t[:1500]):
                self.node_index.setdefault(n, []).append(i)

    def sparse(self, q, k=50):
        s = self.bm25.get_scores(toks(q))
        idx = np.argsort(-s)[:k]
        return [int(i) for i in idx if s[i] > 0]

    def dense(self, q, k=50):
        qv = self.models.embedder.encode([q])[0]
        s = self.E @ qv
        return [int(i) for i in np.argsort(-s)[:k]]

    def graph(self, ppr: dict, k=50):
        if not ppr:
            return []
        score = {}
        top_nodes = sorted(ppr.items(), key=lambda x: -x[1])[:15]
        for n, p in top_nodes:
            for i in self.node_index.get(n, [])[:2000]:
                score[i] = score.get(i, 0.0) + p
        return [i for i, _ in sorted(score.items(), key=lambda x: -x[1])[:k]]

    @staticmethod
    def rrf(lists, k=60):
        sc = {}
        for L in lists:
            for r, i in enumerate(L):
                sc[i] = sc.get(i, 0.0) + 1.0 / (k + r + 1)
        return [i for i, _ in sorted(sc.items(), key=lambda x: -x[1])]

    def rerank(self, q, cand, k=8):
        if not cand:
            return []
        s = self.models.reranker.score(q, [self.texts[i][:1500] for i in cand])
        order = np.argsort(-np.array(s))
        return [cand[i] for i in order[:k]]

    @staticmethod
    def order_ends(ids):
        """place best passages at the start and end (lost-in-the-middle mitigation)."""
        front, back = [], []
        for j, i in enumerate(ids):
            (front if j % 2 == 0 else back).append(i)
        return front + back[::-1]

    def passage(self, i):
        return self.P[i]
