# DiaSetu: KG-enhanced multilingual agentic RAG for diabetes awareness

Code, seed knowledge graph and experiment outputs for the paper
*A Knowledge Graph-Enhanced Multilingual Agentic RAG Framework for Reliable and Personalized Diabetes Awareness*
(Anurag Gupta, ABES Engineering College, Ghaziabad, India).

DiaSetu answers diabetes-awareness questions in English and Hindi (standard and simple registers). It combines a
bilingual diabetes knowledge graph, hybrid retrieval (BM25 + BGE-M3 + personalized PageRank, fused by RRF),
claim-level verification on an English pivot, literacy-adaptive rendering under a terminology lock, and safety
screening with abstention.

## Repository contents

| Path | Content |
|---|---|
| `diasetu/` | Framework and evaluation code (`systems.py` = B1-B5 and ablations, `evaluate.py` = metrics, `run.py` = entry point) |
| `data/kg_seed.json` | Seed knowledge graph DiaKG-HiEn: 57 nodes, 78 edges, 20 relation types; every edge cites ADA Standards of Care 2026 or WHO. Not yet clinician-reviewed |
| `data/*.jsonl` | Diabetes subsets of PubMedQA and XLingHealth used in the benchmark |
| `config.json` | Configuration used for the reported runs |
| `DiaSetu_experiments_v3.ipynb`, `DiaSetu_finalize.ipynb` | Notebooks used to run the experiments on Kaggle (2 x T4 GPU) |
| `results/` | Outputs of the reported runs: `results.json` and `summary.md` (all paper numbers), `per_answer.jsonl` (per-answer scores), `runs.jsonl` (all generated answers), `testset.jsonl` (154 benchmark items), `latency.json`, `pilot_ids.txt` |
| `docs/KAGGLE_GUIDE.md` | Step-by-step guide to reproduce the runs on Kaggle |

## Reproducing the results

```bash
pip install -r requirements.txt
# an Ollama server with qwen2.5:7b-instruct (num_ctx 8192) is required; see docs/KAGGLE_GUIDE.md
python -m diasetu.run --config config.json
```

The full run (5 systems x 308 queries, 6 ablations x 60 queries) takes several hours on two T4 GPUs.
MedQA and MedMCQA items are downloaded from Hugging Face at run time.

## Data licences

PubMedQA (MIT), XLingHealth (Apache-2.0), MedQA and MedMCQA are used under their original licences; please cite the
original datasets. The benchmark is an automatic first version and has not been validated by clinicians.

## Disclaimer

This is research software for health awareness. It is not a medical device and must not be used for diagnosis or
treatment decisions.
