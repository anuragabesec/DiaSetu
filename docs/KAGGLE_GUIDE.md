# DiaSetu experiment kit

This kit runs the experiments for the paper *A Knowledge Graph-Enhanced Multilingual Agentic RAG Framework for
Reliable and Personalized Diabetes Awareness* on public data, and computes the automatic metrics for the
results tables.

## Quick start (Kaggle, free) - version 2

1. On Kaggle, open your `diasetu-kit` dataset and click **New Version**; upload `DiaSetu_experiment_kit_v2.zip`.
2. Create a new notebook (**Create > New Notebook**), then **File > Import Notebook** and upload `DiaSetu_experiments_v2.ipynb`.
3. **Add Input > Your Datasets > diasetu-kit** (latest version). **Settings > Accelerator > GPU T4 x2**; Internet must be on.
4. Click **Save Version > Save & Run All (Commit)**. You can close the browser; the run continues in the background
   for up to about 11 hours.
5. When the version finishes, open it and check the log at the end of cell 5:
   * it printed the results tables -> download `DiaSetu_results.zip` from the **Output** tab;
   * it printed `NOT FINISHED YET` -> open the notebook again, **Add Input > Your Work >** this notebook (its latest output),
     and click **Save & Run All** again. Cell 2 copies the saved progress and the run continues.

The 8 items used in the earlier `--quick` pilot (to set the verification thresholds) are excluded from the test set
automatically; their IDs are written to `outputs/main/pilot_ids.txt`.

## What the experiment does

| Part | Details |
|---|---|
| Test items | PubMedQA labelled items about diabetes (59, bundled), XLingHealth diabetes questions with English and Hindi answers (41, bundled), plus random diabetes items from MedQA-USMLE test (30) and MedMCQA validation (30) downloaded from Hugging Face, minus the 8 pilot items |
| Hindi questions | XLingHealth Hindi as provided by the dataset; other items machine-translated with NLLB-200 (flagged `q_hi_mt`) |
| Evidence corpus | PubMedQA abstracts (labelled set + diabetes abstracts from the unlabelled and artificial sets) and diabetes passages from the MedRAG textbooks corpus |
| Knowledge graph | `data/kg_seed.json`: 57 nodes, 78 edges, English/Hindi/romanized labels, every edge cites an ADA Standards of Care 2026 or WHO section. **Not yet clinician-reviewed** (`reviewed: false`) |
| LLM | Qwen2.5-7B-Instruct (Q4 GGUF) served by Ollama with an 8,192-token context window |
| Other models | BGE-M3 (dense retrieval), bge-reranker-v2-m3 (reranking), mDeBERTa-v3 XNLI (verifier inside DiaSetu), DeBERTa-v3-large MNLI/FEVER/ANLI (separate judge for evaluation), NLLB-200-600M (translation and back-translation), LaBSE (cross-lingual similarity) |
| Systems | B1 vanilla LLM, B2 LLM+RAG, B3 KG+RAG, B4 single ReAct agent, B5 DiaSetu (six agents), ablations A-F on a 30-item subset |
| Languages and registers | Every item is asked in English and in Hindi; B4 and B5 also produce simple-English and simple-Hindi versions |

## Metrics produced (maps to the paper tables)

| Paper table | Produced here | Notes |
|---|---|---|
| XI faithfulness, HR, CR, CP | yes | Claims are extracted by the LLM and judged by a separate DeBERTa-large NLI model against a fixed evidence pool per question (top-15 reranked passages + gold abstract + linked KG facts). Hindi answers are back-translated to English before judging. Generic advice sentences are excluded. Abstentions are reported separately |
| XII BLEU, chrF++, BERTScore | yes | On items with a reference answer. Hindi references are dataset translations (XLingHealth) or machine-translated (PubMedQA, MedMCQA). COMET is not computed (it is a translation metric, not suited to QA) |
| XIII cross-lingual consistency | yes | Claim-level XCons by bidirectional entailment, LaBSE similarity, numeric mismatches (share of items whose English and Hindi answers contain different numbers, and mismatched number tokens per 100 items) |
| XIV readability and coverage | partly | Readability (FKGL for English; a Fog-style index for Hindi based on sentence length and low-frequency words) and key-fact coverage (key facts extracted from the reference answer by the LLM). **Comprehension and lay clarity need human readers** |
| XV human evaluation | no | Needs clinicians and lay readers |
| XVI ablations | yes | Faithfulness, HR, XCons, numeric mismatch, simple-Hindi readability |
| XVII error analysis | partly | Automatic counts: answers with unsupported claims, contradictions, wrong-citation claims, numeric drift, over-simplification. Qualifier loss, term mistranslation and code-mix errors need human coding |
| XVIII latency | yes | 20 Hindi queries, sequential, cache off |
| Extra | yes | Accuracy on MCQ and yes/no items in English and Hindi; Wilcoxon tests with Holm correction and bootstrap 95% CIs |

## Important limitations to state in the paper

* The test set is an automatic version of DiaBench-HiEn: reference answers and key facts are **not** clinician-written,
  and most Hindi questions are machine-translated.
* Automatic faithfulness is judged by an NLI model; validate it on a sample with a clinician before submission.
* Thresholds (`tau_s`, `tau_x`, coverage) were set after an 8-item pilot run, which is excluded from the test set.
* The same backbone LLM extracts claims for evaluation; the judge NLI model is different from the verifier NLI model
  used inside DiaSetu, to avoid the system grading itself.

## Running elsewhere

Any OpenAI-compatible endpoint works: set `llm.base_url`, `llm.model` and `llm.api_key` in `config.json`
(for example a hosted Llama 3.1 8B endpoint). Command line:

```
pip install -r requirements.txt
python -m diasetu.run --quick            # 8-item smoke test
python -m diasetu.run --stage systems    # all runs (resumable)
python -m diasetu.run --stage eval       # metrics -> outputs/main/results.json, summary.md
python -m diasetu.run --stage latency
python -m diasetu.run --mock --quick     # offline code test with fake models (numbers are meaningless)
```

## Licences of bundled data

* `data/pubmedqa_*`: from PubMedQA (Jin et al., 2019), MIT licence.
* `data/xlinghealth_diabetes.jsonl`: from XLingHealth / XLingEval (Jin et al., WWW 2024), Apache-2.0 licence.
* `data/kg_seed.json`: written for this study; facts paraphrased from ADA Standards of Care 2026 and WHO documents.
