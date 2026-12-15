"""Entry point.  python -m diasetu.run --config config.json [--stage all|data|systems|eval|latency] [--quick]"""
import argparse, json, random, statistics, sys, time, threading
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from .llm import LLM
from .models import Models
from .kg import KG
from .data import build_testset, build_corpus, ROOT
from .retrieval import Retriever
from .systems import Ctx, run_one, ABLATIONS
from .evaluate import evaluate
from .report import write_reports


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=str(ROOT / "config.json"))
    ap.add_argument("--stage", default="all", choices=["all", "data", "systems", "eval", "latency", "report"])
    ap.add_argument("--quick", action="store_true", help="smoke test on 8 items")
    ap.add_argument("--mock", action="store_true", help="offline mock models (for testing the code only)")
    ap.add_argument("--hours", type=float, default=0, help="stop starting new work after this many hours (resume later)")
    a = ap.parse_args()
    import os
    if a.hours:
        os.environ["DIASETU_DEADLINE"] = str(time.time() + a.hours * 3600)
    deadline = float(os.environ.get("DIASETU_DEADLINE", "0") or 0)
    cfg = json.load(open(a.config))
    if a.mock:
        cfg["mock"] = True
    if a.quick:
        cfg["data"]["limit_items"] = 8
        cfg["data"]["exclude_pilot"] = False
        cfg["data"]["ablation_subset"] = 4
        cfg["run_name"] = cfg.get("run_name", "main") + "_quick"
    out = Path(cfg.get("out_dir", "outputs")) / cfg.get("run_name", "main")
    out.mkdir(parents=True, exist_ok=True)
    logf = open(out / "log.txt", "a", encoding="utf-8")

    def log(m):
        line = f"{time.strftime('%H:%M:%S')} {m}"
        print(line, flush=True); logf.write(line + "\n"); logf.flush()

    json.dump(cfg, open(out / "config_used.json", "w"), indent=1)
    mock = bool(cfg.get("mock"))
    models = Models(cfg["models"], mock)
    llm = LLM(cfg["llm"], str(out / "llm_cache.sqlite"), mock=mock)
    kg = KG(str(ROOT / "data" / "kg_seed.json"))

    testset = build_testset(cfg, models, out, log)
    corpus = build_corpus(cfg, out, log)
    if a.stage == "data":
        return
    R = Retriever(corpus, models, kg, out, log)
    ctx = Ctx(cfg, llm, models, kg, R)

    systems = cfg["systems"]
    ablations = cfg.get("ablations", [])
    rng = random.Random(cfg["data"]["seed"])
    abl_items = [it["id"] for it in testset]
    rng.shuffle(abl_items)
    abl_items = set(abl_items[: cfg["data"].get("ablation_subset", 60)])

    runs_p = out / "runs.jsonl"
    if a.stage in ("all", "systems"):
        done = set()
        if runs_p.exists():
            for l in open(runs_p, encoding="utf-8"):
                r = json.loads(l); done.add((r["system"], r["item_id"], r["lang"]))
        jobs = [(s, it, l) for s in systems for it in testset for l in ("en", "hi") if (s, it["id"], l) not in done]
        jobs += [(s, it, l) for s in ablations for it in testset if it["id"] in abl_items for l in ("en", "hi")
                 if (s, it["id"], l) not in done]
        log(f"[systems] {len(jobs)} runs to do ({len(done)} already done)")
        lock = threading.Lock()
        errors = 0
        late = [0]

        def job(s, it, l):
            if deadline and time.time() > deadline:
                late[0] += 1
                return None
            return run_one(s, it, l, ctx)
        with ThreadPoolExecutor(max_workers=cfg["llm"].get("concurrency", 16)) as ex, open(runs_p, "a", encoding="utf-8") as f:
            futs = {ex.submit(job, s, it, l): (s, it["id"], l) for s, it, l in jobs}
            for i, fu in enumerate(as_completed(futs)):
                try:
                    r = fu.result()
                    if r is None:
                        continue
                    with lock:
                        f.write(json.dumps(r, ensure_ascii=False) + "\n"); f.flush()
                except Exception as e:
                    errors += 1
                    log(f"[systems] ERROR {futs[fu]}: {type(e).__name__}: {e}")
                if i % 25 == 0:
                    log(f"[systems] {i + 1}/{len(jobs)} done, errors={errors}")
        if late[0] or errors:
            log(f"[systems] INCOMPLETE: {late[0]} runs not started (time budget), {errors} errors. Run the systems stage again to finish.")
            if a.stage == "all":
                return
        else:
            log("[systems] finished: all runs complete")

    runs = [json.loads(l) for l in open(runs_p, encoding="utf-8")] if runs_p.exists() else []
    if a.stage in ("all", "eval"):
        res = evaluate(ctx, testset, runs, out, log, systems, [x for x in ablations])
        if res is None:
            log("[eval] INCOMPLETE - run the eval stage again to finish")
            return
        json.dump(res, open(out / "results.json", "w"), indent=1, default=float)
        log("[eval] results.json written")

    if a.stage in ("all", "latency"):
        lat_items = [it for it in testset][: cfg.get("latency_items", 20)]
        llm.use_cache = False
        rows = {}
        for s in systems:
            ts, calls = [], []
            for it in lat_items:
                t0 = time.time()
                try:
                    r = run_one(s, it, "hi", ctx)
                except Exception as e:
                    log(f"[latency] {s} {it['id']} failed: {e}")
                    continue
                ts.append(time.time() - t0); calls.append(r.get("llm_calls", 0))
            if not ts:
                continue
            rows[s] = dict(median_s=statistics.median(ts), p90_s=sorted(ts)[max(0, int(0.9 * len(ts)) - 1)],
                           mean_calls=statistics.mean(calls), n=len(ts))
            log(f"[latency] {s}: {rows[s]}")
        llm.use_cache = True
        json.dump(rows, open(out / "latency.json", "w"), indent=1)

    if a.stage in ("all", "eval", "latency", "report"):
        write_reports(out, testset, log)
    log("done")


if __name__ == "__main__":
    main()
