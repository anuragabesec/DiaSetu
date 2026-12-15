"""DiaKG-HiEn seed graph: entity linking, personalised PageRank, path verbalisation and claim checks."""
import json, math, re
import networkx as nx
from .models import numbers

INTENT_RELATIONS = {
    "define": {"isA", "diagnosedBy", "hasThreshold", "indicates", "presentsWith", "occursIn"},
    "risk": {"riskFactorFor", "mayProgressTo", "screeningRecommended", "modifiesAdviceFor"},
    "symptom": {"presentsWith", "urgentSign"},
    "screening": {"diagnosedBy", "hasThreshold", "indicates", "screeningRecommended", "monitoredBy"},
    "interpret": {"hasThreshold", "indicates", "goal", "mayProgressTo", "diagnosedBy"},
    "complication": {"mayLeadTo", "detectedBy", "preventedBy", "worsens"},
    "lifestyle": {"reducesRiskOf", "reducesProgressionOf", "improves", "worsens"},
    "medication": {"occursIn", "goal", "improves"},
    "urgent": {"urgentSign"},
}
TESTS = {"a1c", "fpg", "ogtt", "rpg"}
DIAG_WORDS = re.compile(r"diagnos|indicat|range|cut-?off|threshold|defin|प्री|निदान|मधुमेह|prediabet|diabetes", re.I)


class KG:
    def __init__(self, path: str, alpha=1.0, beta=0.6, gamma=0.1):
        d = json.load(open(path, encoding="utf-8"))
        self.sources = d["sources"]
        self.nodes = {n["id"]: n for n in d["nodes"]}
        self.th = d["thresholds"]
        self.edges = d["edges"]
        for i, e in enumerate(self.edges):
            e["eid"] = i
            n = len(e["sources"])
            e["w"] = 1 / (1 + math.exp(-(alpha * 1.0 + beta * math.log(1 + n) - gamma * 0.0)))  # grade unknown -> g=1
        self.G = nx.MultiDiGraph()
        for n in self.nodes:
            self.G.add_node(n)
        for e in self.edges:
            self.G.add_edge(e["h"], e["t"], key=e["eid"], r=e["r"], w=e["w"])
        # surface forms
        self.forms = []  # (pattern, node)
        for nid, n in self.nodes.items():
            if n["type"] == "Threshold":
                continue
            forms_en = {n["label_en"].lower(), *[s.lower() for s in n["synonyms_en"]]}
            if n["label_hl"] and re.match(r"^[\x00-\x7f]+$", n["label_hl"]):
                forms_en.add(n["label_hl"].lower())
            for f in forms_en:
                if len(f) >= 3:
                    self.forms.append((re.compile(r"(?<![\w-])" + re.escape(f) + r"(?![\w])", re.I), nid))
            for f in {n["label_hi"]}:
                if f:
                    self.forms.append((re.compile(re.escape(f)), nid))
        # generic diabetes words
        self.forms.append((re.compile(r"\bdiabet\w*|\bsugar\b|मधुमेह|डायबिटीज़?|शुगर", re.I), "dm"))
        self.forms.append((re.compile(r"\bglucose\b|ग्लूकोज़?", re.I), "rpg"))

    # --------------------------------------------------------------- linking
    def link(self, text: str):
        found = []
        for pat, nid in self.forms:
            if pat.search(text or ""):
                found.append(nid)
        # prefer specific diabetes types over generic dm
        s = list(dict.fromkeys(found))
        return s

    # --------------------------------------------------------------- PPR
    def ppr(self, seeds, intent="define", alpha=0.85, restrict=True):
        if not seeds:
            return {}
        rels = INTENT_RELATIONS.get(intent, set()) if restrict else None
        H = nx.DiGraph()
        H.add_nodes_from(self.nodes)
        for h, t, k, a in self.G.edges(keys=True, data=True):
            if rels is None or a["r"] in rels or a["r"] in ("isA",):
                w = a["w"] * (1.0 if rels is None or a["r"] in rels else 0.3)
                for u, v in ((h, t), (t, h)):  # treat as undirected for relevance flow
                    H.add_edge(u, v, weight=max(H.get_edge_data(u, v, {}).get("weight", 0), w))
        pers = {n: (1.0 if n in seeds else 0.0) for n in H.nodes}
        try:
            return nx.pagerank(H, alpha=alpha, personalization=pers, weight="weight")
        except Exception:
            return {s: 1.0 / len(seeds) for s in seeds}

    def facts(self, seeds, intent="define", top=10, alpha=0.85):
        """top-scoring verbalised edges within 2 hops of the seeds."""
        if not seeds:
            return []
        p = self.ppr(seeds, intent, alpha)
        rels = INTENT_RELATIONS.get(intent, set())
        near = set(seeds)
        for s in seeds:
            near |= set(nx.single_source_shortest_path_length(self.G.to_undirected(as_view=True), s, cutoff=2))
        scored = []
        for e in self.edges:
            if e["h"] in near and e["t"] in near and (e["h"] in seeds or e["t"] in seeds or e["r"] in rels):
                sc = (p.get(e["h"], 0) + p.get(e["t"], 0)) * e["w"] * (1.5 if e["r"] in rels else 1.0)
                scored.append((sc, e))
        scored.sort(key=lambda x: -x[0])
        return [e for _, e in scored[:top]]

    def fact_text(self, e, lang="en"):
        src = "; ".join(e["sources"])
        return f"{e['text_en']} (source: {src})"

    # --------------------------------------------------------------- checks
    def check_claim(self, claim: str):
        """returns (s_kg, eid): w_e if matched, 0 if contradicted, 0.5 if the graph is silent."""
        linked = set(self.link(claim))
        nums = [v for v in numbers(claim)]
        tests = linked & TESTS
        if "hypo" in linked:
            tests |= {"rpg"}
        if tests and nums:
            allowed = set()
            eids = []
            for tid, t in self.th.items():
                if t["test"] in tests:
                    allowed |= {round(float(v), 2) for v in t["values"]}
                    eids += [e["eid"] for e in self.edges if e["t"] == tid]
            def ok(v):
                return any(abs(v - a) < 0.051 for a in allowed) or v in (1, 2, 3, 8, 24, 28, 75)
            if all(ok(v) for v in nums):
                return (max(self.edges[i]["w"] for i in eids) if eids else 0.9), (eids[0] if eids else None)
            if DIAG_WORDS.search(claim):
                return 0.0, None
            return 0.5, None
        best = None
        L = list(linked)
        for i in range(len(L)):
            for j in range(len(L)):
                if i != j and self.G.has_edge(L[i], L[j]):
                    for k, a in self.G.get_edge_data(L[i], L[j]).items():
                        if best is None or a["w"] > best[0]:
                            best = (a["w"], k)
        if best:
            return best
        return 0.5, None

    def lock_terms(self, nodes, lang):
        """approved surface forms for the terminology lock."""
        out = {}
        for n in nodes:
            nd = self.nodes.get(n)
            if not nd or nd["type"] == "Threshold":
                continue
            if lang == "hi":
                out[n] = [nd["label_hi"]] + ([nd["label_en"]] if re.search(r"hba1c|a1c|ogtt", nd["label_en"], re.I) else [])
            else:
                out[n] = [nd["label_en"]] + nd["synonyms_en"]
        return out
