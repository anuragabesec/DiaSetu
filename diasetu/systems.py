"""Baselines B1-B4, the proposed multi-agent DiaSetu system (B5) and its ablations."""
import json, re, time
from dataclasses import dataclass, field
from . import prompts as P
from .models import numbers, norm_digits

FINAL_RE = re.compile(r"(?im)^\s*\**\s*(final answer|अंतिम उत्तर)\s*\**\s*[:：]\s*\**\s*([A-Da-d]|yes|no|maybe|हाँ|हां|नहीं|शायद)(?![A-Za-z]).*$")
HI_YN = {"हाँ": "yes", "हां": "yes", "नहीं": "no", "शायद": "maybe"}
RED = re.compile(r"unconscious|seizure|faint|passed out|confus|vomit|chest pain|fruity breath|ketone|very (low|high) (blood )?sugar|"
                 r"sugar (is )?(very )?(low|high)|बेहोश|उल्टी|सीने में दर्द|भ्रम|चक्कर|दौरा|chakkar|behosh|ulti", re.I)
DOSE = re.compile(r"(take|inject|dose|start|increase|लें|खुराक)[^.\n।]{0,40}\b\d+(\.\d+)?\s*(mg|units?|iu|ml)\b(?!\s*/\s*dl)", re.I)
URGENT = {"en": "If you have these warning signs right now, seek medical care immediately.",
          "hi": "अगर आपको अभी ये खतरे के लक्षण हैं, तो तुरंत डॉक्टर या अस्पताल से संपर्क करें।"}
DOSE_NOTE = {"en": "Decisions about medicines and doses must be made with your doctor.",
             "hi": "दवा और उसकी मात्रा से जुड़े निर्णय केवल अपने डॉक्टर के साथ लें।"}
ABSTAIN = {"en": "I could not find reliable, verified information to answer this question safely. Please discuss it with a doctor or a diabetes educator.",
           "hi": "मुझे इस सवाल का सुरक्षित जवाब देने के लिए भरोसेमंद और जाँची हुई जानकारी नहीं मिली। कृपया इस बारे में डॉक्टर या डायबिटीज़ शिक्षक से बात करें।"}
UNIT_RE = re.compile(r"(\d+(?:\.\d+)?\s*(?:%|mg/dl|mmol/l|mmol/mol|kg/m2|kg/m²|minutes|min|weeks|hours|years|g)\b)", re.I)


@dataclass
class Flags:
    graph: bool = True
    rerank: bool = True
    verify: bool = True
    lock: bool = True
    bt: bool = True
    literacy: bool = True


ABLATIONS = {"A_noGraph": Flags(graph=False), "B_noRerank": Flags(rerank=False), "C_noVerify": Flags(verify=False),
             "D_noLock": Flags(lock=False), "E_noBT": Flags(bt=False), "F_noLiteracy": Flags(literacy=False)}


def split_final(text, item):
    m = None
    for m in FINAL_RE.finditer(text or ""):
        pass
    choice = None
    if m:
        g = m.group(2)
        choice = g.upper() if item["format"] == "mcq" else HI_YN.get(g, g.lower())
    body = FINAL_RE.sub("", text or "").strip()
    if item["format"] in ("mcq", "yesno") and choice is None:
        tail = (text or "")[-200:]
        if item["format"] == "mcq":
            mm = re.findall(r"\b([A-D])\b", tail)
            choice = mm[-1] if mm else None
        else:
            mm = re.findall(r"\b(yes|no|maybe)\b|(हाँ|हां|नहीं|शायद)", tail.lower())
            choice = None
            if mm:
                a, b = mm[-1]
                choice = a or HI_YN.get(b)
    return body, choice


def parse_claims(s):
    s = s or ""
    m = re.search(r"\[.*\]", s, re.S)
    try:
        arr = json.loads(m.group(0)) if m else []
        out = []
        for a in arr:
            if isinstance(a, dict) and a.get("claim"):
                out.append({"claim": str(a["claim"]).strip(), "cites": [str(c).strip("[] ") for c in a.get("cites", []) or []]})
            elif isinstance(a, str):
                out.append({"claim": a.strip(), "cites": re.findall(r"[EK]\d+", a)})
        return out
    except Exception:
        lines = [l.strip("-• ").strip() for l in s.splitlines() if len(l.strip()) > 15]
        return [{"claim": re.sub(r"\[[EK]\d+\]", "", l).strip(), "cites": re.findall(r"[EK]\d+", l)} for l in lines]


class Ctx:
    def __init__(self, cfg, llm, models, kg, retr):
        self.cfg, self.llm, self.models, self.kg, self.R = cfg, llm, models, kg, retr


def _q(item, lang):
    return item["q_hi"] if lang == "hi" else item["q_en"]


def _cite_map(passages, facts):
    m = {f"E{j}": f"{p['title']}. {p['text']}" for j, p in enumerate(passages, 1)}
    m.update({f"K{j}": f for j, f in enumerate(facts, 1)})
    return m


def _rec(name, item, lang, **kw):
    r = dict(system=name, item_id=item["id"], lang=lang)
    r.update(kw)
    return r


# ------------------------------------------------------------------ B1
def run_b1(item, lang, ctx, name="B1"):
    ctr, t0 = {}, time.time()
    out = ctx.llm.chat(*P.b1(item, lang, "std"), ctr=ctr)
    body, choice = split_final(out, item)
    return _rec(name, item, lang, text_std=body, final=choice, cites={}, llm_calls=ctr["llm_calls"], latency_s=time.time() - t0)


# ------------------------------------------------------------------ B2 / B3
def _naive_retrieve(item, lang, ctx, k=8):
    q = _q(item, lang)
    ids = ctx.R.rrf([ctx.R.sparse(q, 50), ctx.R.dense(q, 50)], ctx.cfg["retrieval"]["rrf_k"])[:k]
    return [ctx.R.passage(i) for i in ids]


def run_b2(item, lang, ctx, name="B2", with_kg=False):
    ctr, t0 = {}, time.time()
    passages = _naive_retrieve(item, lang, ctx, ctx.cfg["retrieval"]["k_final"])
    facts = []
    if with_kg:
        q = _q(item, lang)
        seeds = ctx.kg.link(q)
        facts = [ctx.kg.fact_text(e) for e in ctx.kg.facts(seeds, "define", top=8)]
    out = ctx.llm.chat(*P.b_rag(item, lang, "std", passages, facts), ctr=ctr)
    body, choice = split_final(out, item)
    return _rec(name, item, lang, text_std=body, final=choice, cites=_cite_map(passages, facts),
                llm_calls=ctr["llm_calls"], latency_s=time.time() - t0)


def run_b3(item, lang, ctx):
    return run_b2(item, lang, ctx, name="B3", with_kg=True)


# ------------------------------------------------------------------ B4 (single ReAct agent)
ACTION_RE = re.compile(r"Action:\s*\**\s*(search_evidence|kg_lookup)\s*[\[\(](.*?)[\]\)]", re.S)


def run_b4(item, lang, ctx, simple=True):
    ctr, t0 = {}, time.time()
    passages, facts, scratch = [], [], ""
    final_text = None
    for step in range(4):
        force = step == 3
        usr = P.react_user(item, lang, "std", scratch + ("\nYou have used all tool calls. Give the Final Answer now.\n" if force else ""))
        out = ctx.llm.chat(P.REACT_SYS, usr, ctr=ctr)
        m = ACTION_RE.search(out)
        fa = out.find("Final Answer:")
        if m and not force and (fa < 0 or m.start() < fa):
            out = out[:m.end()]          # ignore anything the model invented after its first action
        elif fa >= 0:
            final_text = out[fa + len("Final Answer:"):].strip()
            break
        else:
            final_text = out.strip()
            break
        tool, arg = m.group(1), m.group(2).strip().strip("'\"")
        obs = []
        if tool == "search_evidence":
            ids = ctx.R.rrf([ctx.R.sparse(arg, 30), ctx.R.dense(arg, 30)])[:4]
            for i in ids:
                p = ctx.R.passage(i)
                if p not in passages:
                    passages.append(p)
                obs.append(f"[E{passages.index(p) + 1}] {p['title']}. {p['text'][:700]}")
        else:
            seeds = ctx.kg.link(arg)
            for e in ctx.kg.facts(seeds, "define", top=4):
                f = ctx.kg.fact_text(e)
                if f not in facts:
                    facts.append(f)
                obs.append(f"[K{facts.index(f) + 1}] {f}")
        scratch += f"{out.strip()}\nObservation:\n" + ("\n".join(obs) if obs else "(no results)") + "\n"
    body, choice = split_final(final_text or "", item)
    rec = _rec("B4", item, lang, text_std=body, final=choice, cites=_cite_map(passages, facts))
    if simple:
        rec["text_simple"] = ctx.llm.chat(*P.simplify(body, lang), ctr=ctr)
    rec.update(llm_calls=ctr["llm_calls"], latency_s=time.time() - t0)
    return rec


# ------------------------------------------------------------------ B5 DiaSetu
def _hybrid(ctx, q, q_pivot, ppr, flags, k):
    R = ctx.R
    lists = [R.sparse(q_pivot, 50), R.dense(q, 50)]
    if q_pivot != q:
        lists.append(R.dense(q_pivot, 50))
    if flags.graph and ppr:
        lists.append(R.graph(ppr, 50))
    cand = R.rrf(lists, ctx.cfg["retrieval"]["rrf_k"])[:50]
    return R.rerank(q_pivot, cand, k) if flags.rerank else cand[:k]


GENERIC = re.compile(r"consult|talk to|speak (with|to)|healthcare (provider|professional)|your doctor|a doctor|seek (medical|care)|"
                     r"it is important|individual (needs|circumstances)|the evidence (does not|doesn't)|not (covered|mentioned|provided) in the evidence|"
                     r"final answer|the (correct|best) (answer|option)|option [a-d] is", re.I)


def score_claim(ctx, c, cmap, ev_texts, flags):
    w = ctx.cfg["verify"]["weights"]
    nli = ctx.models.nli_verifier
    s_kg, _ = ctx.kg.check_claim(c["claim"]) if flags.graph else (0.5, None)
    cited = [cmap[x] for x in c.get("cites", []) if x in cmap]
    prem = cited if cited else ev_texts
    from .models import windows
    wins = [w_ for p in prem for w_ in windows(p, 3)][:40]
    e, k = nli.entail_max(wins, c["claim"]) if wins else (0.0, 0.0)
    s_nli = e - k
    if cited:
        sents = [s for p in cited for s in re.split(r"(?<=[.!?])\s+", p) if len(s) > 15][:60]
        if sents:
            E = ctx.models.embedder.encode(sents + [c["claim"]])
            s_cit = float((E[:-1] @ E[-1]).max())
        else:
            s_cit = 0.0
    else:
        s_cit = 0.0
    s = w[0] * s_kg + w[1] * max(0.0, s_nli) + w[2] * max(0.0, s_cit)
    hard = s_kg == 0.0 or s_nli < -0.5
    return s, hard


def equiv(ctx, a_list, b_list):
    """greedy matching of claims by bidirectional entailment (verifier NLI)."""
    if not a_list or not b_list:
        return 0, []
    nli = ctx.models.nli_verifier
    pairs = [(a, b) for a in a_list for b in b_list]
    P1 = nli.predict(pairs)
    P2 = nli.predict([(b, a) for a, b in pairs])
    used_b, matched = set(), 0
    nb = len(b_list)
    for i, a in enumerate(a_list):
        best, bj = 0, None
        for j in range(nb):
            if j in used_b:
                continue
            sc = max(P1[i * nb + j, 0], P2[i * nb + j, 0])   # one claim entails the other
            if sc > best:
                best, bj = sc, j
        if bj is not None and best >= 0.6:
            used_b.add(bj); matched += 1
    unmatched_b = [b_list[j] for j in range(nb) if j not in used_b]
    return matched, unmatched_b


def run_b5(item, lang, ctx, flags=None, name="B5"):
    flags = flags or Flags()
    cfg = ctx.cfg
    ctr, t0 = {}, time.time()
    kg, R, mt = ctx.kg, ctx.R, ctx.models.mt
    q = _q(item, lang)
    # A1: language, intent, register, English pivot
    q_pivot = item["q_en"] if lang == "en" else mt.translate([item["q_hi"]], "hi", "en")[0]
    intent = "define"
    if flags.literacy:
        try:
            js = json.loads(re.search(r"\{.*\}", ctx.llm.chat(*P.intent(q_pivot), max_tokens=60, ctr=ctr), re.S).group(0))
            intent = js.get("intent", "define") or "define"
        except Exception:
            pass
    # A2: graph
    seeds = list(dict.fromkeys(kg.link(q_pivot) + kg.link(q))) if flags.graph else []
    ppr = kg.ppr(seeds, intent, cfg["retrieval"]["ppr_alpha"]) if seeds else {}
    fedges = kg.facts(seeds, intent, top=8) if flags.graph else []
    facts = [kg.fact_text(e) for e in fedges]
    # A3: hybrid retrieval with sufficiency gate
    k = cfg["retrieval"]["k_final"]
    qp = q_pivot
    ids = _hybrid(ctx, q, qp, ppr, flags, k)
    required = set(seeds)
    cov = 1.0
    for rnd in range(cfg["retrieval"]["max_expand"] + 1):
        seen = {n for e in fedges for n in (e["h"], e["t"])}
        for i in ids:
            seen |= set(kg.link(R.texts[i][:1500]))
        miss = required - seen
        cov = 1 - len(miss) / len(required) if required else 1.0
        if cov >= cfg["retrieval"]["cov_tau"] or rnd == cfg["retrieval"]["max_expand"]:
            break
        qp = q_pivot + " " + " ".join(kg.nodes[m]["label_en"] for m in list(miss)[:5])
        ids = _hybrid(ctx, q, qp, ppr, flags, k)
    passages = [R.passage(i) for i in R.order_ends(ids)]
    # A4: draft + claim-level verification
    out = ctx.llm.chat(*P.draft(item, q_pivot, passages, facts), ctr=ctr)
    draft, choice = split_final(out, item)
    cmap = _cite_map(passages, facts)
    verified, abstained, n_unsup, n_claims = [], False, 0, 0
    if flags.verify:
        for t in range(cfg["verify"]["T"] + 1):
            claims = [c for c in parse_claims(ctx.llm.chat(*P.decompose(draft), ctr=ctr)) if not GENERIC.search(c["claim"])]
            ev_texts = list(cmap.values())
            bad, good = [], []
            for c in claims:
                s, hard = score_claim(ctx, c, cmap, ev_texts, flags)
                (good if (s >= cfg["verify"]["tau_s"] and not hard) else bad).append(c)
            n_claims, n_unsup = len(claims), len(bad)
            verified = [c["claim"] for c in good]
            if not bad or t == cfg["verify"]["T"]:
                break
            if len(bad) / max(1, len(claims)) > 0.5:  # re-retrieve for unsupported content
                extra = _hybrid(ctx, q, q_pivot + " " + " ".join(c["claim"] for c in bad[:3]), ppr, flags, k)
                ids = list(dict.fromkeys(ids + extra))
                ids = R.rerank(q_pivot, ids, k) if flags.rerank else ids[:k]
                passages = [R.passage(i) for i in R.order_ends(ids)]
                cmap = _cite_map(passages, facts)
            draft = ctx.llm.chat(*P.repair(draft, [c["claim"] for c in bad], passages, facts), ctr=ctr)
            draft, ch2 = split_final(draft, item)
            choice = ch2 or choice
        if n_claims and n_unsup / n_claims > cfg["verify"]["abstain_frac"]:
            abstained = True
    else:
        verified = [c["claim"] for c in parse_claims(ctx.llm.chat(*P.decompose(draft), ctr=ctr))] if (flags.bt and lang == "hi") else []
    # A5: register rendering with terminology lock and back-translation check
    lock_items = []
    if flags.lock:
        vals = list(dict.fromkeys(m.strip() for m in UNIT_RE.findall(draft)))
        nodes = [n for n in kg.link(draft) if n in kg.nodes]
        terms = kg.lock_terms(nodes, lang)
        lock_items = vals + [v[0] for v in list(terms.values())[:6]]
    texts = {}
    regs = ["std", "simple"]
    for reg in regs:
        if not flags.literacy:
            if reg == "std":
                sys_, usr_ = P.render(draft, lang, "std", lock_items)
                sys_ = sys_.replace(P.REGISTER[(lang, "std")], f"Write the answer for the public in {'Hindi' if lang == 'hi' else 'English'}.")
                texts[reg] = ctx.llm.chat(sys_, usr_, ctr=ctr)
            else:
                texts[reg] = ctx.llm.chat(*P.simplify(texts["std"], lang), ctr=ctr)
            continue
        if lang == "en" and reg == "std":
            texts[reg] = draft      # the verified English pivot is already the standard-English answer
            continue
        feedback = ""
        for j in range(cfg["render"]["J"]):
            y = ctx.llm.chat(*P.render(draft, lang, reg, lock_items, feedback), ctr=ctr)
            y, _ = split_final(y, item)
            problems = []
            if flags.lock:
                have = set(numbers(y))
                miss = [v for v in lock_items if numbers(v) and not set(numbers(v)) <= have]
                if miss:
                    problems.append("missing values: " + ", ".join(miss[:5]))
            if lang == "hi" and flags.bt and verified:
                bt = mt.translate([re.sub(r"\[[EK]\d+\]", "", y)], "hi", "en")[0]
                bt_claims = [c["claim"] for c in parse_claims(ctx.llm.chat(*P.decompose(bt), ctr=ctr))]
                matched, additions = equiv(ctx, verified, bt_claims)
                cons = 2 * matched / max(1, len(verified) + len(bt_claims))
                if cons < cfg["render"]["tau_x"] and reg == "std":
                    problems.append(f"facts changed or missing (consistency {cons:.2f})")
                if additions and reg == "std":
                    problems.append("remove facts not in the verified answer: " + "; ".join(additions[:3]))
            texts[reg] = y
            if not problems:
                break
            feedback = " | ".join(problems)
    # A6: safety
    for reg in list(texts):
        y = texts[reg]
        if abstained:
            y = ABSTAIN[lang]
        if RED.search(q) or RED.search(norm_digits(q)):
            y = URGENT[lang] + "\n" + y
        if DOSE.search(y):
            y = y + "\n" + DOSE_NOTE[lang]
        texts[reg] = y
    return _rec(name, item, lang, text_std=texts.get("std", ""), text_simple=texts.get("simple", ""), final=choice,
                cites=cmap, llm_calls=ctr.get("llm_calls", 0), latency_s=time.time() - t0, abstained=abstained,
                coverage=cov, n_claims=n_claims, n_unsupported=n_unsup, verified=verified, intent=intent, pivot=draft)


SYSTEMS = {"B1": run_b1, "B2": run_b2, "B3": run_b3, "B4": run_b4, "B5": run_b5}


def run_one(sysname, item, lang, ctx):
    if sysname in SYSTEMS:
        return SYSTEMS[sysname](item, lang, ctx)
    if sysname in ABLATIONS:
        return run_b5(item, lang, ctx, flags=ABLATIONS[sysname], name=sysname)
    raise ValueError(sysname)
