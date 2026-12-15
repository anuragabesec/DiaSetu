"""Human-readable summary (markdown) and LaTeX rows matching the manuscript tables."""
import json
from collections import Counter
from pathlib import Path

NAMES = {"B1": "B1 Vanilla LLM", "B2": "B2 LLM + RAG", "B3": "B3 KG + RAG", "B4": "B4 Single-agent KG-RAG", "B5": "B5 DiaSetu",
         "A_noGraph": "(A) $-$ graph retrieval", "B_noRerank": "(B) $-$ cross-encoder reranking",
         "C_noVerify": "(C) $-$ verification agent", "D_noLock": "(D) $-$ terminology lock",
         "E_noBT": "(E) $-$ back-translation check", "F_noLiteracy": "(F) $-$ literacy agent"}


def f(x, d=1):
    if x is None:
        return "--"
    if isinstance(x, dict):
        if x.get("mean") is None:
            return "--"
        return f"{x['mean']:.{d}f}"
    if isinstance(x, (list, tuple)):
        return "--" if x[0] is None else f"{x[0]:.{d}f}"
    return f"{x:.{d}f}"


def fci(x, d=1):
    if isinstance(x, dict) and x.get("mean") is not None and x.get("lo") is not None:
        return f"{x['mean']:.{d}f} [{x['lo']:.{d}f}, {x['hi']:.{d}f}]"
    if isinstance(x, (list, tuple)) and x and x[0] is not None:
        return f"{x[0]:.{d}f} [{x[1]:.{d}f}, {x[2]:.{d}f}]"
    return f(x, d)


def write_reports(out: Path, testset, log):
    rp = out / "results.json"
    if not rp.exists():
        log("[report] results.json missing"); return
    R = json.load(open(rp))
    lat = json.load(open(out / "latency.json")) if (out / "latency.json").exists() else {}
    kg = json.load(open(Path(__file__).resolve().parents[1] / "data" / "kg_seed.json", encoding="utf-8"))
    T = R["tables"]
    md, tex = [], []
    md.append("# DiaSetu experiment results\n")
    src = Counter(it["source"] for it in testset)
    md.append("## Test set\n")
    md.append("| Source | Items | Hindi question origin | Reference answer |\n|---|---|---|---|")
    for s, n in sorted(src.items()):
        its = [it for it in testset if it["source"] == s]
        mt = sum(it.get("q_hi_mt", False) for it in its)
        refs = sum(1 for it in its if it.get("ref_en"))
        md.append(f"| {s} | {n} | {'machine-translated' if mt else 'dataset (human-curated MT)'} | {refs} with reference |")
    md.append(f"\nTotal items: {len(testset)}\n")
    nt = Counter(n["type"] for n in kg["nodes"]); et = Counter(e["r"] for e in kg["edges"])
    md.append(f"## Seed KG\nNodes: {len(kg['nodes'])} ({dict(nt)})\n\nEdges: {len(kg['edges'])} ({dict(et)})\n")

    # Faithfulness
    md.append("## Table XI: faithfulness / hallucination / citations (%, mean [95% CI])\n")
    md.append("| System | Faith EN | Faith HI | HR EN | HR HI | CR EN | CR HI | CP EN | CP HI | Abstain EN | Abstain HI |\n|---|---|---|---|---|---|---|---|---|---|---|")
    tex.append("% Table XI rows")
    for s, v in T["faithfulness"].items():
        md.append(f"| {NAMES.get(s, s)} | {fci(v['faith_en'])} | {fci(v['faith_hi'])} | {fci(v['halluc_en'])} | {fci(v['halluc_hi'])} | "
                  f"{f(v['cr_en'])} | {f(v['cr_hi'])} | {f(v['cp_en'])} | {f(v['cp_hi'])} | {f(v['abstain_en'])} | {f(v['abstain_hi'])} |")
        tex.append(f"{NAMES.get(s, s)} & {f(v['faith_en'])} & {f(v['faith_hi'])} & {f(v['halluc_en'])} & {f(v['halluc_hi'])} & "
                   f"{f(v['cr_en'])} & {f(v['cr_hi'])} & {f(v['cp_en'])} & {f(v['cp_hi'])} \\\\")
    md.append("\n## Table XII: similarity to references\n")
    md.append("| System | BLEU EN | chrF++ EN | BERTScore EN | BLEU HI | chrF++ HI | BERTScore HI | n refs |\n|---|---|---|---|---|---|---|---|")
    tex.append("% Table XII rows")
    for s, v in T["language"].items():
        md.append(f"| {NAMES.get(s, s)} | {f(v.get('bleu_en'))} | {f(v.get('chrf_en'))} | {f(v.get('bertscore_en'))} | "
                  f"{f(v.get('bleu_hi'))} | {f(v.get('chrf_hi'))} | {f(v.get('bertscore_hi'))} | {v.get('n_refs', '--')} |")
        tex.append(f"{NAMES.get(s, s)} & {f(v.get('bleu_en'))} & {f(v.get('chrf_en'))} & {f(v.get('bertscore_en'))} & "
                   f"{f(v.get('bleu_hi'))} & {f(v.get('chrf_hi'))} & {f(v.get('bertscore_hi'))} \\\\")
    md.append("\n## Table XIII: cross-lingual consistency\n")
    md.append("| System | XCons % | LaBSE sim | Items with numeric mismatch /100 | Mismatched number tokens /100 items | n |\n|---|---|---|---|---|---|")
    tex.append("% Table XIII rows")
    for s, v in T["xcons"].items():
        md.append(f"| {NAMES.get(s, s)} | {fci(v['xcons'])} | {fci(v['labse'], 3)} | {f(v['num_mismatch_per100'])} | {f(v['num_tokens_mismatch_per100'])} | {v['n']} |")
        if s.startswith("B"):
            tex.append(f"{NAMES.get(s, s)} & {f(v['xcons'])} & {f(v['labse'], 3)} & {f(v['num_mismatch_per100'])} \\\\")
    md.append("\n## Table XIV: registers (readability: FKGL for EN, Fog-style index for HI; lower = easier)\n")
    md.append("| System/lang/register | Readability | Key-fact coverage % | Faith % |\n|---|---|---|---|")
    tex.append("% Table XIV rows")
    for k, v in T["literacy"].items():
        md.append(f"| {k} | {fci(v['readability'])} | {fci(v['keyfact'])} | {fci(v['faith'])} |")
        tex.append(f"{k} & {f(v['readability'])} & {f(v['keyfact'])} & {f(v['faith'])} \\\\")
    md.append("\n## Table XVI: ablations (EN+HI pooled, ablation subset)\n")
    md.append("| Variant | Faith % | HR % | XCons % | Numeric mismatch /100 | Simple-HI readability |\n|---|---|---|---|---|---|")
    tex.append("% Table XVI rows")
    for s, v in T["ablation"].items():
        md.append(f"| {NAMES.get(s, s)} | {fci(v['faith'])} | {fci(v['halluc'])} | {fci(v['xcons'])} | {f(v['num_mismatch'])} | {f(v['simple_hi_readability'])} |")
        tex.append(f"{NAMES.get(s, s)} & {f(v['faith'])} & {f(v['halluc'])} & {f(v['xcons'])} & {f(v['num_mismatch'])} \\\\")
    md.append("\n## Accuracy on MCQ / yes-no items (%)\n")
    md.append("| System | EN | HI |\n|---|---|---|")
    for s, v in T["accuracy"].items():
        md.append(f"| {NAMES.get(s, s)} | {fci(v['en'])} | {fci(v['hi'])} |")
    md.append("\n## Automatic error counts\n")
    md.append("```\n" + json.dumps(T["errors"], indent=1) + "\n```")
    if lat:
        md.append("\n## Table XVIII: latency (Hindi queries, sequential, no cache)\n")
        md.append("| System | Median s | P90 s | LLM calls/query |\n|---|---|---|---|")
        tex.append("% Table XVIII rows")
        for s, v in lat.items():
            md.append(f"| {NAMES.get(s, s)} | {v['median_s']:.1f} | {v['p90_s']:.1f} | {v['mean_calls']:.1f} |")
            tex.append(f"{NAMES.get(s, s)} & {v['median_s']:.1f} & {v['p90_s']:.1f} & {v['mean_calls']:.1f} \\\\")
    md.append("\n## Paired tests (Wilcoxon signed-rank, Holm-corrected within metric/language)\n")
    md.append("```\n" + json.dumps(R.get("tests", {}), indent=1) + "\n```")
    (out / "summary.md").write_text("\n".join(md), encoding="utf-8")
    (out / "tables_rows.tex").write_text("\n".join(tex), encoding="utf-8")
    log(f"[report] {out / 'summary.md'}")
