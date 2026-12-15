"""Auxiliary neural models (embedder, reranker, NLI, MT, LaBSE) with offline mocks."""
import re, threading
import numpy as np

_DEV_DIGITS = str.maketrans("०१२३४५६७८९", "0123456789")


def sent_split(text: str):
    parts = re.split(r"(?<=[.!?।])\s+|\n+", text or "")
    return [p.strip() for p in parts if p.strip()]


class _Locked:
    def __init__(self):
        self.lock = threading.Lock()


# ---------------------------------------------------------------- embeddings
class Embedder(_Locked):
    def __init__(self, name: str, device: str, mock: bool):
        super().__init__()
        self.mock = mock
        if mock:
            from sklearn.feature_extraction.text import HashingVectorizer
            self.vec = HashingVectorizer(analyzer="char_wb", ngram_range=(3, 4), n_features=2 ** 14, alternate_sign=False)
        else:
            from sentence_transformers import SentenceTransformer
            kw = {}
            if device.startswith("cuda"):
                import torch
                kw = {"model_kwargs": {"torch_dtype": torch.float16}}
            self.m = SentenceTransformer(name, device=device, **kw)
            if "bge-m3" in name.lower():
                self.m.max_seq_length = 512

    def encode(self, texts, batch_size=32):
        texts = [t if t else " " for t in texts]
        if self.mock:
            X = self.vec.transform(texts).toarray().astype("float32")
            n = np.linalg.norm(X, axis=1, keepdims=True) + 1e-9
            return X / n
        with self.lock:
            return self.m.encode(texts, batch_size=batch_size, normalize_embeddings=True,
                                 convert_to_numpy=True, show_progress_bar=False).astype("float32")


class Reranker(_Locked):
    def __init__(self, name: str, device: str, mock: bool, embedder: Embedder):
        super().__init__()
        self.mock, self.emb = mock, embedder
        if not mock:
            from sentence_transformers import CrossEncoder
            self.m = CrossEncoder(name, device=device, max_length=512)
            if device.startswith("cuda"):
                self.m.model.half()

    def score(self, query: str, docs):
        if not docs:
            return []
        if self.mock:
            q = self.emb.encode([query]); D = self.emb.encode(docs)
            return list((D @ q.T).ravel())
        with self.lock:
            return list(self.m.predict([(query, d) for d in docs], batch_size=16, show_progress_bar=False))


# ---------------------------------------------------------------------- NLI
class NLI(_Locked):
    """predict(pairs) -> array (n,3) with columns [entail, neutral, contradiction]."""

    def __init__(self, name: str, device: str, mock: bool):
        super().__init__()
        self.mock = mock
        if not mock:
            import torch
            from transformers import AutoTokenizer, AutoModelForSequenceClassification
            self.torch = torch
            self.tok = AutoTokenizer.from_pretrained(name)
            # NLI models stay in fp32: DeBERTa-v3 can overflow in fp16
            self.m = AutoModelForSequenceClassification.from_pretrained(name).to(device).eval()
            self.device = device
            lab = {i: l.lower() for i, l in self.m.config.id2label.items()}
            self.idx = [next(i for i, l in lab.items() if "entail" in l),
                        next(i for i, l in lab.items() if "neutral" in l),
                        next(i for i, l in lab.items() if "contra" in l)]

    def predict(self, pairs, batch_size=32):
        if not pairs:
            return np.zeros((0, 3), dtype="float32")
        if self.mock:
            out = []
            for p, h in pairs:
                pt = set(re.findall(r"\w+", p.lower())); ht = set(re.findall(r"\w+", h.lower()))
                ov = len(pt & ht) / max(1, len(ht))
                neg = (" not " in h.lower()) != (" not " in p.lower())
                e = ov if not neg else ov * 0.2
                c = 0.6 * ov if neg else 0.05
                out.append([e, max(0.0, 1 - e - c), c])
            return np.array(out, dtype="float32")
        res = []
        with self.lock, self.torch.no_grad():
            for i in range(0, len(pairs), batch_size):
                b = pairs[i:i + batch_size]
                enc = self.tok([p for p, _ in b], [h for _, h in b], truncation="only_first", max_length=512,
                               padding=True, return_tensors="pt").to(self.device)
                logits = self.m(**enc).logits.float()
                pr = self.torch.softmax(logits, -1).cpu().numpy()
                res.append(pr[:, self.idx])
        return np.concatenate(res, 0)

    def entail_max(self, premises, hypothesis):
        """max entailment / contradiction of one hypothesis over several premises."""
        if not premises:
            return 0.0, 0.0
        P = self.predict([(p, hypothesis) for p in premises])
        return float(P[:, 0].max()), float(P[:, 2].max())


def windows(text: str, size=3):
    """overlapping windows of `size` sentences (premises short enough for NLI)."""
    s = sent_split(text)
    if len(s) <= size:
        return [" ".join(s)] if s else []
    return [" ".join(s[i:i + size]) for i in range(0, len(s) - size + 1, max(1, size - 1))]


# ----------------------------------------------------------------------- MT
class MT(_Locked):
    CODES = {"en": "eng_Latn", "hi": "hin_Deva"}

    def __init__(self, name: str, device: str, mock: bool):
        super().__init__()
        self.mock = mock
        if not mock:
            import torch
            from transformers import AutoTokenizer, AutoModelForSeq2SeqLM
            self.torch, self.device, self.name = torch, device, name
            self.tok = AutoTokenizer.from_pretrained(name)
            self.m = AutoModelForSeq2SeqLM.from_pretrained(name).to(device).eval()
            if device.startswith("cuda"):
                self.m.half()

    def translate(self, texts, src: str, tgt: str, batch_size=16):
        if self.mock or src == tgt:
            return list(texts)
        out = []
        for t in texts:
            # translate sentence groups to avoid truncation of long answers
            sents = sent_split(t) or [""]
            groups, cur = [], ""
            for s in sents:
                if len(cur) + len(s) > 400 and cur:
                    groups.append(cur); cur = s
                else:
                    cur = (cur + " " + s).strip()
            groups.append(cur)
            out.append(" ".join(self._tr(groups, src, tgt, batch_size)))
        return out

    def _tr(self, texts, src, tgt, batch_size):
        res = []
        with self.lock, self.torch.no_grad():
            self.tok.src_lang = self.CODES[src]
            bos = self.tok.convert_tokens_to_ids(self.CODES[tgt])
            for i in range(0, len(texts), batch_size):
                enc = self.tok(texts[i:i + batch_size], return_tensors="pt", padding=True, truncation=True,
                               max_length=256).to(self.device)
                gen = self.m.generate(**enc, forced_bos_token_id=bos, max_new_tokens=320, num_beams=2)
                res.extend(self.tok.batch_decode(gen, skip_special_tokens=True))
        return res


class Models:
    """Lazy container so stages only load what they need."""

    def __init__(self, cfg: dict, mock: bool):
        self.cfg, self.mock = cfg, mock
        self._c = {}
        self._lock = threading.RLock()
        self.dev = cfg.get("device", "cuda:0")

    def _get(self, key, fn):
        with self._lock:
            if key not in self._c:
                self._c[key] = fn()
            return self._c[key]

    @property
    def embedder(self):
        return self._get("emb", lambda: Embedder(self.cfg["embedder"], self.dev, self.mock))

    @property
    def reranker(self):
        return self._get("rr", lambda: Reranker(self.cfg["reranker"], self.dev, self.mock, self.embedder))

    @property
    def nli_verifier(self):
        return self._get("nliv", lambda: NLI(self.cfg["nli_verifier"], self.dev, self.mock))

    @property
    def nli_judge(self):
        return self._get("nlij", lambda: NLI(self.cfg["nli_judge"], self.dev, self.mock))

    @property
    def mt(self):
        return self._get("mt", lambda: MT(self.cfg["mt"], self.dev, self.mock))

    @property
    def labse(self):
        return self._get("labse", lambda: Embedder(self.cfg["labse"], self.dev, self.mock))


def norm_digits(t: str) -> str:
    return (t or "").translate(_DEV_DIGITS)


NUM_RE = re.compile(r"(?<![\w.])(\d+(?:[.,]\d+)?)(?![\w])")


def numbers(text: str):
    """numeric values in text (Devanagari digits normalized; citation markers removed)."""
    t = norm_digits(text)
    t = re.sub(r"\[[EK]\d+\]", " ", t)
    t = re.sub(r"(?m)^\s*\d+[.)]\s+", " ", t)          # list numbering
    t = re.sub(r"Final answer:.*", " ", t, flags=re.I)
    t = re.sub(r"(\d),(\d{3})\b", r"\1\2", t)          # thousands separators
    vals = []
    for m in NUM_RE.finditer(t):
        try:
            vals.append(round(float(m.group(1).replace(",", ".")), 2))
        except ValueError:
            pass
    return vals
