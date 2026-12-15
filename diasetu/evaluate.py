"""Automatic evaluation: faithfulness, hallucination, citations, key-fact coverage, language similarity,
cross-lingual consistency, readability, accuracy, statistics and table export."""
import json, math, re
from collections import defaultdict, Counter
from pathlib import Path
import numpy as np
from . import prompts as P
from .systems import parse_claims, split_final
from .models import windows, numbers, sent_split

GENERIC = re.compile(r"consult|talk to|speak (with|to)|healthcare (provider|professional)|your doctor|seek (medical|care)|"
                     r"it is important|always follow|individual (needs|circumstances)|this (answer|information)|evidence (does not|doesn't)|"
                     r"not (covered|mentioned|provided) in the evidence|i could not find|medical care immediately|decisions about medicines|"
                     r"warning signs right now|diabetes educator", re.I)
CITE = re.compile(r"\[([EK]\d+)\]")


def strip_cites(t):
    return re.sub(r"\s*\[[EK]\d+\](?:\s*\[[EK]\d+\])*", "", t or "").strip()


class Judge:
    def __init__(self, ctx, testset, log):
        self.ctx, self.log = ctx, log
        self.items = {it["id"]: it for it in testset}
        self.pool = {}
        self._bt_cache = {}
        self.fallbacks = 0

    # ---------------------------------------------------------- evidence pool
    def evidence_pool(self, item):
        if item["id"] in self.pool:
            return self.pool[item["id"]]
        R, kg = self.ctx.R, self.ctx.kg
        q = item["q_en"]
        cand = R.rrf([R.sparse(q, 50), R.dense(q, 50)])[:50]
        ids = R.rerank(q, cand, 15)
        texts = [f"{R.texts[i]}" for i in ids]
        if item.get("gold_context"):
            texts.append(item["gold_context"])
        texts += [e["text_en"] for e in kg.facts(kg.link(q), "define", top=12)]
        wins = [w for t in texts for w in windows(t, 3)]
        E = self.ctx.models.embedder.encode(wins) if wins else np.zeros((0, 1))
        self.pool[item["id"]] = (wins, E)
        return self.pool[item["id"]]

    def back_translate(self, text, lang):
        """Hindi -> English, sentence by sentence, keeping citation markers."""
        if lang == "en":
            return text
        key = hash(text)
        if key in self._bt_cache:
            return self._bt_cache[key]
        sents = sent_split(text)
        clean = [strip_cites(s) for s in sents]
        tr = self.ctx.models.mt.translate(clean, "hi", "en") if clean else []
        out = " ".join(t + "".join(f" [{c}]" for c in CITE.findall(s)) for s, t in zip(sents, tr))
        self._bt_cache[key] = out
        return out

    def claims(self, text_en):
        text_en = text_en[:4000]          # very long (degenerate) answers made the LLM server abort
        try:
            cl = parse_claims(self.ctx.llm.chat(*P.decompose(text_en)))
        except Exception as e:
            self.log(f"[eval] claim extraction failed ({type(e).__name__}); using sentence fallback")
            self.fallbacks += 1
            cl = [{"claim": strip_cites(s_), "cites": CITE.findall(s_)} for s_ in sent_split(text_en) if len(s_) > 20][:12]
        return [c for c in cl if c["claim"] and not GENERIC.search(c["claim"])]

    def support(self, item, claim):
        wins, E = self.evidence_pool(item)
        if not wins:
            return 0.0, 0.0
        cv = self.ctx.models.embedder.encode([claim])[0]
        top = np.argsort(-(E @ cv))[:12]
        P_ = self.ctx.models.nli_judge.predict([(wins[i], claim) for i in top])
        return float(P_[:, 0].max()), float(P_[:, 2].max())

    def score_answer(self, rec, text, lang):
        item = self.items[rec["item_id"]]
        en = self.back_translate(text, lang)
        cl = self.claims(en)
        nli = self.ctx.models.nli_judge
        res = dict(n_claims=len(cl), supported=0, contradicted=0, cr_ok=0, cr_n=0, cp_ok=0, cp_n=0,
                   unsupported_claims=[], text_en=en)
        cites = rec.get("cites") or {}
        for c in cl:
            e, k = self.support(item, c["claim"])
            sup = e >= 0.5
            res["supported"] += int(sup)
            if not sup and k >= 0.7:
                res["contradicted"] += 1
            if not sup:
                res["unsupported_claims"].append(c["claim"])
            cited = [cites[x] for x in c["cites"] if x in cites]
            if cites:
                res["cr_n"] += 1
                if cited:
                    w = [w_ for t in cited for w_ in windows(t, 3)][:30]
                    ee, _ = nli.entail_max(w, c["claim"])
                    res["cr_ok"] += int(ee >= 0.5)
                    for t in cited:
                        e1, _ = nli.entail_max(windows(t, 3)[:15], c["claim"])
                        res["cp_n"] += 1
                        res["cp_ok"] += int(e1 >= 0.5)
        res["faith"] = res["supported"] / res["n_claims"] if res["n_claims"] else None
        res["halluc"] = int(res["n_claims"] > 0 and res["supported"] < res["n_claims"])
        res["contra_any"] = int(res["contradicted"] > 0)
        res["claims_en"] = [c["claim"] for c in cl]
        # key-fact coverage
        if item.get("ref_en"):
            try:
                kf = [c["claim"] for c in parse_claims(self.ctx.llm.chat(*P.keyfacts(item["ref_en"][:3000])))][:8]
            except Exception:
                kf = [s_ for s_ in sent_split(item["ref_en"]) if len(s_) > 20][:8]
            if kf:
                aw = windows(strip_cites(en), 3)[:30]
                hits = 0
                for f in kf:
                    ee, _ = nli.entail_max(aw, f)
                    hits += int(ee >= 0.5)
                res["keyfact_cov"] = hits / len(kf)
        return res


# --------------------------------------------------------------------- readability
def _syllables(w):
    w = w.lower()
    groups = re.findall(r"[aeiouy]+", w)
    n = len(groups) - (1 if w.endswith("e") and len(groups) > 1 else 0)
    return max(1, n)


def fkgl(text):
    """Flesch-Kincaid grade level (Eq. 17); uses textstat when available, else a vowel-group syllable count."""
    try:
        import textstat
        v = textstat.flesch_kincaid_grade(text)
        if v is not None:
            return v
    except Exception:
        pass
    sents = [s for s in re.split(r"[.!?\n]+", text) if s.strip()]
    words = re.findall(r"[A-Za-z]+", text)
    if not sents or not words:
        return None
    syl = sum(_syllables(w) for w in words)
    return 0.39 * len(words) / len(sents) + 11.8 * syl / len(words) - 15.59


def hindi_index(text):
    """Fog-style index: 0.4 * (average sentence length + 100 * share of low-frequency Devanagari words)."""
    from wordfreq import zipf_frequency
    sents = [s for s in re.split(r"[।?!.\n]+", text) if s.strip()]
    words = re.findall(r"[ऀ-ॿ]+|[A-Za-z]+", text)
    if not sents or not words:
        return None
    dev = [w for w in words if re.match(r"[ऀ-ॿ]", w)]
    rare = sum(1 for w in dev if zipf_frequency(w, "hi") < 3.0)
    return 0.4 * (len(words) / len(sents) + 100 * rare / max(1, len(words)))


def readability(text, lang):
    t = strip_cites(text)
    try:
        return fkgl(t) if lang == "en" else hindi_index(t)
    except Exception:
        return None


# --------------------------------------------------------------------- stats
def boot_ci(x, n=1000, seed=0):
    x = np.array([v for v in x if v is not None and not (isinstance(v, float) and math.isnan(v))], dtype=float)
    if len(x) == 0:
        return None, None, None
    rng = np.random.default_rng(seed)
    bs = [rng.choice(x, len(x)).mean() for _ in range(n)]
    return float(x.mean()), float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))


def holm(pvals):
    order = np.argsort(pvals)
    m = len(pvals)
    adj = [None] * m
    run = 0
    for r, i in enumerate(order):
        v = min(1.0, (m - r) * pvals[i])
        run = max(run, v)
        adj[i] = run
    return adj


def wilcoxon_pair(a, b):
    from scipy.stats import wilcoxon
    pairs = [(x, y) for x, y in zip(a, b) if x is not None and y is not None]
    if len(pairs) < 6:
        return None, None
    x, y = np.array(pairs).T
    d = x - y
    if np.allclose(d, 0):
        return 1.0, 0.0
    p = float(wilcoxon(x, y, zero_method="wilcox").pvalue)
    pos, neg = (d > 0).sum(), (d < 0).sum()
    r_rb = float((pos - neg) / max(1, pos + neg))
    return p, r_rb


# --------------------------------------------------------------------- main evaluation
def evaluate(ctx, testset, runs, out_dir, log, systems, ablations):
    out_dir = Path(out_dir)
    J = Judge(ctx, testset, log)
    items = J.items
    per = []
    per_p = out_dir / "per_answer.jsonl"
    done = {}
    if per_p.exists():
        for l in open(per_p, encoding="utf-8"):
            r = json.loads(l); done[(r["system"], r["item_id"], r["lang"], r["register"])] = r
    from concurrent.futures import ThreadPoolExecutor
    jobs = []
    for rec in runs:
        regs = [("std", rec.get("text_std", ""))]
        if rec.get("text_simple"):
            regs.append(("simple", rec["text_simple"]))
        for reg, text in regs:
            jobs.append((rec, reg, text))

    import os, time as _t
    deadline = float(os.environ.get("DIASETU_DEADLINE", "0") or 0)

    def work(job):
        rec, reg, text = job
        key = (rec["system"], rec["item_id"], rec["lang"], reg)
        if key in done:
            return done[key]
        if deadline and _t.time() > deadline:
            return None
        r = dict(system=rec["system"], item_id=rec["item_id"], lang=rec["lang"], register=reg,
                 abstained=bool(rec.get("abstained")), llm_calls=rec.get("llm_calls"))
        try:
            r["readability"] = readability(text, rec["lang"])
        except Exception:
            r["readability"] = None
        try:
            return _score(rec, reg, text, r)
        except Exception as e:
            log(f"[eval] answer {key} could not be scored: {type(e).__name__}: {str(e)[:200]}")
            r.update(eval_error=f"{type(e).__name__}", n_claims=0, supported=0, faith=None, halluc=0, contra_any=0,
                     cr_n=0, cr_ok=0, cp_n=0, cp_ok=0, claims_en=[])
            return r

    def _score(rec, reg, text, r):
        if rec.get("abstained"):
            r.update(n_claims=0, supported=0, faith=None, halluc=0, contra_any=0, cr_n=0, cr_ok=0, cp_n=0, cp_ok=0, claims_en=[])
        elif reg == "std" or rec["system"] in ("B4", "B5"):
            r.update(J.score_answer(rec, text, rec["lang"]))
        it = items[rec["item_id"]]
        if reg == "std" and it["format"] in ("mcq", "yesno"):
            r["correct"] = int((rec.get("final") or "").lower() == str(it["answer"]).lower())
        return r

    import threading
    wlock = threading.Lock()
    with ThreadPoolExecutor(max_workers=ctx.cfg["llm"].get("concurrency", 16)) as ex, open(per_p, "a", encoding="utf-8") as f:
        skipped = 0
        for i, r in enumerate(ex.map(work, jobs)):
            if r is None:
                skipped += 1
                continue
            key = (r["system"], r["item_id"], r["lang"], r["register"])
            if key not in done:
                with wlock:
                    f.write(json.dumps(r, ensure_ascii=False) + "\n"); f.flush()
                done[key] = r
            if i % 100 == 0:
                log(f"[eval] {i}/{len(jobs)}")
    if skipped:
        log(f"[eval] time budget reached: {skipped} answers still to score; run the eval stage again to continue")
        return None
    per = list(done.values())
    by = defaultdict(list)
    for r in per:
        by[(r["system"], r["lang"], r["register"])].append(r)
    run_by = {(r["system"], r["item_id"], r["lang"]): r for r in runs}

    results = dict(n_items=len(testset), sources=Counter(it["source"] for it in testset), tables={},
                   eval_errors=sum(1 for r in per if r.get("eval_error")), claim_fallbacks=J.fallbacks)

    def agg(sysname, lang, field, reg="std", scale=100.0):
        vals = [r.get(field) for r in by[(sysname, lang, reg)] if not r.get("abstained") and r.get("n_claims")]
        m, lo, hi = boot_ci([v * scale if v is not None else None for v in vals])
        return dict(mean=m, lo=lo, hi=hi, n=len([v for v in vals if v is not None]))

    # Table XI faithfulness etc.
    T11 = {}
    for s in systems:
        T11[s] = {f"{m}_{l}": agg(s, l, m) for m in ("faith", "halluc", "contra_any") for l in ("en", "hi")}
        for l in ("en", "hi"):
            rows = by[(s, l, "std")]
            crn = sum(r.get("cr_n", 0) for r in rows); cpn = sum(r.get("cp_n", 0) for r in rows)
            T11[s][f"cr_{l}"] = 100 * sum(r.get("cr_ok", 0) for r in rows) / crn if crn else None
            T11[s][f"cp_{l}"] = 100 * sum(r.get("cp_ok", 0) for r in rows) / cpn if cpn else None
            T11[s][f"abstain_{l}"] = 100 * np.mean([r["abstained"] for r in rows]) if rows else None
    results["tables"]["faithfulness"] = T11

    # Table XII language similarity
    import sacrebleu
    T12 = {}
    try:
        from bert_score import score as bscore
    except Exception:
        bscore = None
    for s in systems:
        T12[s] = {}
        for l in ("en", "hi"):
            hyps, refs = [], []
            for it in testset:
                ref = it.get("ref_hi") if l == "hi" else it.get("ref_en")
                rec = run_by.get((s, it["id"], l))
                if ref and rec:
                    hyps.append(strip_cites(rec["text_std"])); refs.append(ref)
            if not hyps:
                continue
            T12[s][f"bleu_{l}"] = sacrebleu.corpus_bleu(hyps, [refs]).score
            T12[s][f"chrf_{l}"] = sacrebleu.corpus_chrf(hyps, [refs], word_order=2).score
            if bscore and not ctx.cfg.get("mock"):
                try:
                    _, _, F = bscore([h[:2000] for h in hyps], [r[:2000] for r in refs], lang=l, verbose=False,
                                     batch_size=8, device=ctx.cfg["models"].get("device", "cuda:0"))
                    T12[s][f"bertscore_{l}"] = 100 * float(F.mean())
                except Exception as e:
                    log(f"[eval] BERTScore failed for {s}/{l}: {type(e).__name__}: {str(e)[:200]}")
            T12[s]["n_refs"] = len(hyps)
    results["tables"]["language"] = T12

    # Table XIII cross-lingual consistency
    T13, xc_items = {}, defaultdict(dict)
    labse = ctx.models.labse
    nli = ctx.models.nli_judge
    for s in systems + ablations:
        xs, sims, mism = [], [], []
        for it in testset:
            a, b = run_by.get((s, it["id"], "en")), run_by.get((s, it["id"], "hi"))
            pa = done.get((s, it["id"], "en", "std")); pb = done.get((s, it["id"], "hi", "std"))
            if not (a and b and pa and pb):
                continue
            ca, cb = pa.get("claims_en", []), pb.get("claims_en", [])
            ca, cb = ca[:15], cb[:15]
            if ca and cb:
                pairs = [(x, y) for x in ca for y in cb]
                P1 = nli.predict(pairs); P2 = nli.predict([(y, x) for x, y in pairs])
                used, m = set(), 0
                for i in range(len(ca)):
                    best, bj = 0, None
                    for j in range(len(cb)):
                        if j in used:
                            continue
                        sc = max(P1[i * len(cb) + j, 0], P2[i * len(cb) + j, 0])   # one claim entails the other
                        if sc > best:
                            best, bj = sc, j
                    if bj is not None and best >= 0.6:
                        used.add(bj); m += 1
                xc = 2 * m / (len(ca) + len(cb))
                xs.append(xc); xc_items[s][it["id"]] = xc
            ta, tb = strip_cites(a["text_std"]), strip_cites(b["text_std"])
            E = labse.encode([ta[:3000], tb[:3000]]); sims.append(float(E[0] @ E[1]))
            na, nb = Counter(numbers(ta)), Counter(numbers(tb))
            mism.append(sum(((na - nb) + (nb - na)).values()))
        T13[s] = dict(xcons=boot_ci([100 * x for x in xs]), labse=boot_ci(sims),
                      num_mismatch_per100=(100 * np.mean([1 if m > 0 else 0 for m in mism]) if mism else None),
                      num_tokens_mismatch_per100=(100 * np.mean(mism) if mism else None), n=len(sims))
    results["tables"]["xcons"] = T13

    # Table XIV readability / coverage by register
    T14 = {}
    for s in ("B4", "B5"):
        if s not in systems:
            continue
        for l in ("en", "hi"):
            for reg in ("std", "simple"):
                rows = by[(s, l, reg)]
                T14[f"{s}_{l}_{reg}"] = dict(readability=boot_ci([r.get("readability") for r in rows]),
                                             keyfact=boot_ci([100 * r["keyfact_cov"] if r.get("keyfact_cov") is not None else None for r in rows]),
                                             faith=boot_ci([100 * r["faith"] if r.get("faith") is not None else None for r in rows]))
    results["tables"]["literacy"] = T14

    # Table XVI ablations
    T16 = {}
    for s in ["B5"] + ablations:
        rows = by[(s, "en", "std")] + by[(s, "hi", "std")]
        if s == "B5":
            sub = {r["item_id"] for a in ablations for r in by[(a, "en", "std")]}
            rows = [r for r in rows if r["item_id"] in sub] or rows
        T16[s] = dict(faith=boot_ci([100 * r["faith"] if r.get("faith") is not None else None for r in rows]),
                      halluc=boot_ci([100 * r["halluc"] for r in rows if r.get("n_claims")]),
                      xcons=T13.get(s, {}).get("xcons"), num_mismatch=T13.get(s, {}).get("num_mismatch_per100"),
                      simple_hi_readability=boot_ci([r.get("readability") for r in by[(s, "hi", "simple")]]))
    results["tables"]["ablation"] = T16

    # accuracy (MCQ / yes-no)
    TA = {}
    for s in systems:
        TA[s] = {l: boot_ci([100 * r["correct"] for r in by[(s, l, "std")] if "correct" in r]) for l in ("en", "hi")}
    results["tables"]["accuracy"] = TA

    # automatic error categories
    TE = {}
    for s in systems:
        rows = by[(s, "en", "std")] + by[(s, "hi", "std")]
        TE[s] = dict(answers_with_unsupported=sum(1 for r in rows if r.get("halluc")),
                     answers_with_contradiction=sum(1 for r in rows if r.get("contra_any")),
                     wrong_citation_claims=sum(r.get("cr_n", 0) - r.get("cr_ok", 0) for r in rows),
                     numeric_drift_items=sum(1 for it in testset if (lambda a, b: a and b and Counter(numbers(strip_cites(a["text_std"]))) != Counter(numbers(strip_cites(b["text_std"]))))(run_by.get((s, it["id"], "en")), run_by.get((s, it["id"], "hi")))),
                     n_answers=len(rows))
    if "B5" in systems:
        ov = 0
        for l in ("en", "hi"):
            std = {r["item_id"]: r.get("keyfact_cov") for r in by[("B5", l, "std")]}
            for r in by[("B5", l, "simple")]:
                a, b = std.get(r["item_id"]), r.get("keyfact_cov")
                if a is not None and b is not None and a - b >= 0.25:
                    ov += 1
        TE["B5"]["oversimplified_answers"] = ov
    results["tables"]["errors"] = TE

    # paired tests: B5 vs each baseline (faithfulness and hallucination, per language)
    tests = {}
    for metric in ("faith", "halluc"):
        for l in ("en", "hi"):
            b5 = {r["item_id"]: r.get(metric) for r in by[("B5", l, "std")]}
            ps, keys = [], []
            for s in systems:
                if s == "B5":
                    continue
                other = {r["item_id"]: r.get(metric) for r in by[(s, l, "std")]}
                ids = sorted(set(b5) & set(other))
                p, rb = wilcoxon_pair([b5[i] for i in ids], [other[i] for i in ids])
                tests[f"{metric}_{l}_B5_vs_{s}"] = dict(p=p, rank_biserial=rb, n=len(ids))
                if p is not None:
                    ps.append(p); keys.append(f"{metric}_{l}_B5_vs_{s}")
            for k_, a in zip(keys, holm(ps) if ps else []):
                tests[k_]["p_holm"] = a
    # XCons tests
    for s in systems:
        if s == "B5":
            continue
        ids = sorted(set(xc_items["B5"]) & set(xc_items[s]))
        p, rb = wilcoxon_pair([xc_items["B5"][i] for i in ids], [xc_items[s][i] for i in ids])
        tests[f"xcons_B5_vs_{s}"] = dict(p=p, rank_biserial=rb, n=len(ids))
    results["tests"] = tests
    return results
