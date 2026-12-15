"""Test-set construction (DiaBench-HiEn, automatic version) and evidence corpus."""
import hashlib, json, random, re
from pathlib import Path

DIAB = re.compile(r"diabet|hba1c|\ba1c\b|insulin|blood sugar|blood glucose|glucose|hyperglyc|hypoglyc|metformin|"
                  r"glyc(?:a|o)?ted ha?emoglobin|ketoacidosis|sulfonylurea|gliptin|gliflozin|glutide", re.I)
ROOT = Path(__file__).resolve().parents[1]


def _jsonl(p):
    return [json.loads(l) for l in open(p, encoding="utf-8") if l.strip()]


def _write(p, rows):
    with open(p, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def load_hf_mcq(cfg, log):
    items = []
    rng = random.Random(cfg["data"]["seed"])
    try:
        from datasets import load_dataset
    except Exception as e:
        log(f"[data] datasets not available ({e}); skipping MedQA/MedMCQA")
        return items
    # MedQA (USMLE, 4 options)
    n = cfg["data"].get("n_medqa", 0)
    if n:
        try:
            ds = load_dataset("GBaker/MedQA-USMLE-4-options", split="test")
            pool = [r for r in ds if DIAB.search(r["question"] + " " + " ".join(r["options"].values()))]
            rng.shuffle(pool)
            for r in pool[:n]:
                items.append(dict(id="medqa_" + hashlib.md5(r['question'].encode()).hexdigest()[:10], source="MedQA", format="mcq",
                                  q_en=r["question"].strip(), options=dict(r["options"]), answer=r["answer_idx"],
                                  ref_en=None, ref_hi=None, gold_context=None))
            log(f"[data] MedQA diabetes pool={len(pool)} used={min(n, len(pool))}")
        except Exception as e:
            log(f"[data] MedQA failed: {e}")
    n = cfg["data"].get("n_medmcqa", 0)
    if n:
        try:
            ds = load_dataset("openlifescienceai/medmcqa", split="validation")
            pool = [r for r in ds if DIAB.search(r["question"] + " " + " ".join([r["opa"], r["opb"], r["opc"], r["opd"]]))
                    and r.get("choice_type", "single") == "single"]
            rng.shuffle(pool)
            for r in pool[:n]:
                exp = (r.get("exp") or "").strip()
                exp = re.sub(r"(?i)^(ans(wer)?\.?\s*(is)?\s*['\"(]?[a-d]['\")]?[.:,]?\s*)", "", exp)
                items.append(dict(id=f"medmcqa_{r['id']}", source="MedMCQA", format="mcq", q_en=r["question"].strip(),
                                  options={"A": r["opa"], "B": r["opb"], "C": r["opc"], "D": r["opd"]},
                                  answer="ABCD"[int(r["cop"])], ref_en=exp if len(exp) > 40 else None, ref_hi=None,
                                  gold_context=None))
            log(f"[data] MedMCQA diabetes pool={len(pool)} used={min(n, len(pool))}")
        except Exception as e:
            log(f"[data] MedMCQA failed: {e}")
    return items


def build_testset(cfg, models, out_dir, log):
    p = Path(out_dir) / "testset.jsonl"
    if p.exists():
        return _jsonl(p)
    base = []
    if cfg["data"].get("use_pubmedqa", True):
        base += _jsonl(ROOT / "data" / "pubmedqa_diabetes.jsonl")
    if cfg["data"].get("use_xling", True):
        base += _jsonl(ROOT / "data" / "xlinghealth_diabetes.jsonl")
    d = cfg["data"]
    pq, pm = d.get("pilot_n_medqa", 40), d.get("pilot_n_medmcqa", 40)
    mcq = []
    if not cfg.get("mock"):
        big = dict(cfg, data=dict(d, n_medqa=max(d.get("n_medqa", 0), pq), n_medmcqa=max(d.get("n_medmcqa", 0), pm)))
        mcq = load_hf_mcq(big, log)   # per-source samples are prefixes of one fixed shuffle
    medqa = [x for x in mcq if x["source"] == "MedQA"]
    medmcqa = [x for x in mcq if x["source"] == "MedMCQA"]
    lim = d.get("limit_items")
    if lim:
        items = base + medqa[:d.get("n_medqa", 0)] + medmcqa[:d.get("n_medmcqa", 0)]
        random.Random(d["seed"]).shuffle(items)
        items = items[:lim]
    else:
        items = base + medqa[:d.get("n_medqa", 0)] + medmcqa[:d.get("n_medmcqa", 0)]
        if d.get("exclude_pilot", True):
            # the 8-item pilot (--quick run, used to set thresholds) was drawn from the 40+40 configuration
            pilot_pool = base + medqa[:pq] + medmcqa[:pm]
            random.Random(d["seed"]).shuffle(pilot_pool)
            pilot = {it["id"] for it in pilot_pool[:8]}
            items = [it for it in items if it["id"] not in pilot]
            (Path(out_dir) / "pilot_ids.txt").write_text("\n".join(sorted(pilot)))
            log(f"[data] excluded {len(pilot)} pilot items used to set thresholds")
    # Hindi versions: XLingHealth has human-curated translations; others are machine-translated
    mt = models.mt
    need_q = [it for it in items if not it.get("q_hi")]
    if need_q:
        qs = mt.translate([it["q_en"] for it in need_q], "en", "hi")
        for it, q in zip(need_q, qs):
            it["q_hi"], it["q_hi_mt"] = q, True
    for it in items:
        it.setdefault("q_hi_mt", False)
        if it.get("options") and it["format"] == "mcq":
            keys = list(it["options"])
            vals = mt.translate([it["options"][k] for k in keys], "en", "hi")
            it["options_hi"] = dict(zip(keys, vals))
        if it.get("ref_en") and not it.get("ref_hi"):
            it["ref_hi"] = mt.translate([it["ref_en"]], "en", "hi")[0]
            it["ref_hi_mt"] = True
        else:
            it.setdefault("ref_hi_mt", False)
    _write(p, items)
    log(f"[data] test set: {len(items)} items -> {p}")
    return items


def chunk(text, words=220):
    w = text.split()
    if len(w) <= words * 1.3:
        return [text]
    return [" ".join(w[i:i + words]) for i in range(0, len(w), int(words * 0.85))]


def build_corpus(cfg, out_dir, log):
    p = Path(out_dir) / "corpus.jsonl"
    if p.exists():
        return _jsonl(p)
    cc = cfg["corpus"]
    docs = _jsonl(ROOT / "data" / "pubmedqa_labeled_contexts.jsonl")
    if not cfg.get("mock"):
        try:
            from datasets import load_dataset
            for split_name in [s for s in ("pqa_unlabeled", "pqa_artificial") if cc.get(s.replace("pqa_", "pubmedqa_"), True)]:
                try:
                    ds = load_dataset("qiaojin/PubMedQA", split_name, split="train")
                    n0 = len(docs)
                    for r in ds:
                        txt = " ".join(r["context"]["contexts"])
                        if DIAB.search(r["question"] + " " + txt):
                            docs.append(dict(id=f"pmqa_{split_name}_{r['pubid']}", title=r["question"], text=txt,
                                             source=f"PubMedQA-{split_name}"))
                    log(f"[corpus] {split_name}: +{len(docs) - n0}")
                except Exception as e:
                    log(f"[corpus] {split_name} failed: {e}")
            if cc.get("medrag_textbooks", True):
                try:
                    ds = load_dataset("MedRAG/textbooks", split="train")
                    n0 = len(docs)
                    for r in ds:
                        if DIAB.search(r["content"]):
                            docs.append(dict(id=f"tb_{r['id']}", title=r["title"], text=r["content"], source="MedRAG-textbooks"))
                    log(f"[corpus] textbooks: +{len(docs) - n0}")
                except Exception as e:
                    log(f"[corpus] textbooks failed: {e}")
        except Exception as e:
            log(f"[corpus] datasets unavailable: {e}")
    # de-duplicate, cap, chunk
    seen, out = set(), []
    rng = random.Random(cfg["data"]["seed"])
    labeled = [d for d in docs if d["source"] == "PubMedQA-labeled"]
    other = [d for d in docs if d["source"] != "PubMedQA-labeled"]
    rng.shuffle(other)
    for d in labeled + other[: max(0, cc.get("max_docs", 30000) - len(labeled))]:
        key = d["text"][:200]
        if key in seen:
            continue
        seen.add(key)
        for j, c in enumerate(chunk(d["text"], cc.get("chunk_words", 220))):
            out.append(dict(pid=f"{d['id']}#{j}", title=d["title"], text=c, source=d["source"]))
    _write(p, out)
    log(f"[corpus] {len(out)} passages -> {p}")
    return out
