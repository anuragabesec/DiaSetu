# DiaSetu experiment results

## Test set

| Source | Items | Hindi question origin | Reference answer |
|---|---|---|---|
| MedMCQA | 30 | machine-translated | 17 with reference |
| MedQA | 30 | machine-translated | 0 with reference |
| PubMedQA | 57 | machine-translated | 57 with reference |
| XLingHealth-HealthQA | 13 | dataset (human-curated MT) | 13 with reference |
| XLingHealth-LiveQA | 3 | dataset (human-curated MT) | 3 with reference |
| XLingHealth-MedicationQA | 21 | dataset (human-curated MT) | 21 with reference |

Total items: 154

## Seed KG
Nodes: 57 ({'Condition': 7, 'RiskFactor': 10, 'Symptom': 6, 'Complication': 5, 'DiagnosticTest': 7, 'LifestyleFactor': 5, 'RedFlag': 4, 'Population': 3, 'Threshold': 10})

Edges: 78 ({'isA': 3, 'riskFactorFor': 13, 'mayProgressTo': 2, 'presentsWith': 6, 'mayLeadTo': 6, 'diagnosedBy': 8, 'hasThreshold': 10, 'indicates': 9, 'goal': 1, 'reducesRiskOf': 2, 'reducesProgressionOf': 2, 'worsens': 2, 'improves': 1, 'detectedBy': 3, 'preventedBy': 1, 'urgentSign': 4, 'occursIn': 1, 'modifiesAdviceFor': 1, 'screeningRecommended': 2, 'monitoredBy': 1})

## Table XI: faithfulness / hallucination / citations (%, mean [95% CI])

| System | Faith EN | Faith HI | HR EN | HR HI | CR EN | CR HI | CP EN | CP HI | Abstain EN | Abstain HI |
|---|---|---|---|---|---|---|---|---|---|---|
| B1 Vanilla LLM | 41.8 [37.3, 46.1] | 31.3 [26.9, 36.0] | 98.1 [95.5, 100.0] | 95.9 [92.5, 98.6] | -- | -- | -- | -- | 0.0 | 0.0 |
| B2 LLM + RAG | 56.2 [51.0, 61.0] | 44.3 [39.3, 49.7] | 87.7 [81.8, 92.2] | 82.7 [76.7, 88.7] | 28.0 | 19.5 | 44.3 | 29.3 | 0.0 | 0.0 |
| B3 KG + RAG | 55.4 [50.4, 60.3] | 41.4 [36.1, 46.1] | 87.0 [81.8, 92.2] | 88.1 [82.8, 93.4] | 26.9 | 18.1 | 38.4 | 26.4 | 0.0 | 0.0 |
| B4 Single-agent KG-RAG | 50.7 [46.5, 54.9] | 42.2 [36.4, 48.8] | 90.7 [86.1, 94.7] | 89.7 [83.5, 95.9] | 8.0 | 5.0 | 27.9 | 36.7 | 0.0 | 0.0 |
| B5 DiaSetu | 75.9 [70.9, 80.6] | 45.7 [40.0, 51.5] | 63.9 [54.6, 73.2] | 89.6 [83.3, 94.8] | 53.8 | 18.8 | 51.2 | 23.7 | 37.0 | 37.7 |

## Table XII: similarity to references

| System | BLEU EN | chrF++ EN | BERTScore EN | BLEU HI | chrF++ HI | BERTScore HI | n refs |
|---|---|---|---|---|---|---|---|
| B1 Vanilla LLM | 2.4 | 30.0 | 84.4 | 3.6 | 20.2 | 69.0 | 111 |
| B2 LLM + RAG | 3.0 | 30.6 | 85.2 | 4.0 | 20.5 | 69.5 | 111 |
| B3 KG + RAG | 3.1 | 30.7 | 85.3 | 3.9 | 20.6 | 69.5 | 111 |
| B4 Single-agent KG-RAG | 2.9 | 27.6 | 85.5 | 3.0 | 17.1 | -- | 111 |
| B5 DiaSetu | 3.5 | 22.9 | 84.5 | 1.5 | 14.7 | 66.7 | 111 |

## Table XIII: cross-lingual consistency

| System | XCons % | LaBSE sim | Items with numeric mismatch /100 | Mismatched number tokens /100 items | n |
|---|---|---|---|---|---|
| B1 Vanilla LLM | 17.0 [14.6, 19.8] | 0.627 [0.617, 0.638] | 51.9 | 137.0 | 154 |
| B2 LLM + RAG | 18.2 [15.8, 20.6] | 0.632 [0.618, 0.645] | 73.4 | 253.2 | 154 |
| B3 KG + RAG | 19.4 [17.0, 22.0] | 0.639 [0.627, 0.653] | 74.0 | 259.7 | 154 |
| B4 Single-agent KG-RAG | 20.0 [16.5, 23.7] | 0.556 [0.532, 0.581] | 44.2 | 113.6 | 154 |
| B5 DiaSetu | 20.6 [16.1, 25.6] | 0.574 [0.535, 0.610] | 43.5 | 129.2 | 154 |
| (A) $-$ graph retrieval | 23.6 [13.3, 34.9] | 0.549 [0.462, 0.637] | 53.3 | 153.3 | 30 |
| (B) $-$ cross-encoder reranking | 13.0 [6.9, 19.8] | 0.534 [0.462, 0.612] | 46.7 | 163.3 | 30 |
| (C) $-$ verification agent | 17.9 [12.5, 24.7] | 0.646 [0.621, 0.674] | 66.7 | 200.0 | 30 |
| (D) $-$ terminology lock | 25.9 [14.5, 38.1] | 0.520 [0.433, 0.610] | 43.3 | 143.3 | 30 |
| (E) $-$ back-translation check | 27.5 [18.1, 35.7] | 0.526 [0.440, 0.616] | 43.3 | 136.7 | 30 |
| (F) $-$ literacy agent | 14.3 [7.6, 21.4] | 0.520 [0.437, 0.607] | 53.3 | 170.0 | 30 |

## Table XIV: registers (readability: FKGL for EN, Fog-style index for HI; lower = easier)

| System/lang/register | Readability | Key-fact coverage % | Faith % |
|---|---|---|---|
| B4_en_std | 13.5 [13.2, 14.0] | 24.0 [18.5, 29.9] | 50.7 [46.5, 54.9] |
| B4_en_simple | 7.3 [7.0, 7.6] | 20.4 [15.7, 25.8] | 55.3 [51.2, 59.6] |
| B4_hi_std | 9.5 [8.7, 10.2] | 9.8 [5.9, 14.3] | 42.2 [36.4, 48.8] |
| B4_hi_simple | 7.1 [6.7, 7.6] | 4.2 [1.7, 7.2] | 41.7 [37.3, 46.4] |
| B5_en_std | 13.8 [13.3, 14.3] | 26.7 [20.0, 34.1] | 75.9 [70.9, 80.6] |
| B5_en_simple | 8.4 [8.0, 8.7] | 18.4 [12.3, 24.6] | 73.5 [69.5, 77.2] |
| B5_hi_std | 11.9 [11.2, 12.5] | 12.6 [8.2, 17.4] | 45.7 [40.0, 51.5] |
| B5_hi_simple | 9.0 [8.5, 9.5] | 9.5 [5.9, 13.8] | 50.2 [44.5, 56.0] |

## Table XVI: ablations (EN+HI pooled, ablation subset)

| Variant | Faith % | HR % | XCons % | Numeric mismatch /100 | Simple-HI readability |
|---|---|---|---|---|---|
| B5 DiaSetu | 58.9 [47.9, 70.1] | 73.7 [57.9, 86.8] | 20.6 [16.1, 25.6] | 43.5 | 9.0 |
| (A) $-$ graph retrieval | 63.2 [52.3, 73.8] | 64.1 [48.7, 77.0] | 23.6 [13.3, 34.9] | 53.3 | 8.8 |
| (B) $-$ cross-encoder reranking | 51.6 [38.6, 63.6] | 80.6 [66.7, 91.7] | 13.0 [6.9, 19.8] | 46.7 | 8.3 |
| (C) $-$ verification agent | 45.7 [36.6, 54.1] | 88.1 [79.7, 95.0] | 17.9 [12.5, 24.7] | 66.7 | 8.1 |
| (D) $-$ terminology lock | 56.2 [46.5, 66.3] | 81.6 [68.4, 92.1] | 25.9 [14.5, 38.1] | 43.3 | 10.2 |
| (E) $-$ back-translation check | 59.2 [50.4, 69.3] | 76.3 [63.1, 89.5] | 27.5 [18.1, 35.7] | 43.3 | 9.1 |
| (F) $-$ literacy agent | 52.8 [41.4, 63.9] | 72.5 [57.5, 85.0] | 14.3 [7.6, 21.4] | 53.3 | 8.2 |

## Accuracy on MCQ / yes-no items (%)

| System | EN | HI |
|---|---|---|
| B1 Vanilla LLM | 40.2 [31.6, 47.9] | 11.1 [5.1, 17.1] |
| B2 LLM + RAG | 44.4 [35.9, 53.8] | 17.9 [11.1, 24.8] |
| B3 KG + RAG | 48.7 [40.1, 58.1] | 16.2 [10.2, 23.1] |
| B4 Single-agent KG-RAG | 28.2 [20.5, 36.8] | 25.6 [18.8, 33.4] |
| B5 DiaSetu | 41.9 [33.3, 51.3] | 41.9 [33.3, 50.4] |

## Automatic error counts

```
{
 "B1": {
  "answers_with_unsupported": 291,
  "answers_with_contradiction": 173,
  "wrong_citation_claims": 0,
  "numeric_drift_items": 80,
  "n_answers": 308
 },
 "B2": {
  "answers_with_unsupported": 259,
  "answers_with_contradiction": 172,
  "wrong_citation_claims": 1299,
  "numeric_drift_items": 113,
  "n_answers": 308
 },
 "B3": {
  "answers_with_unsupported": 267,
  "answers_with_contradiction": 186,
  "wrong_citation_claims": 1329,
  "numeric_drift_items": 114,
  "n_answers": 308
 },
 "B4": {
  "answers_with_unsupported": 224,
  "answers_with_contradiction": 115,
  "wrong_citation_claims": 1041,
  "numeric_drift_items": 68,
  "n_answers": 308
 },
 "B5": {
  "answers_with_unsupported": 148,
  "answers_with_contradiction": 77,
  "wrong_citation_claims": 528,
  "numeric_drift_items": 67,
  "n_answers": 308,
  "oversimplified_answers": 23
 }
}
```

## Table XVIII: latency (Hindi queries, sequential, no cache)

| System | Median s | P90 s | LLM calls/query |
|---|---|---|---|
| B1 Vanilla LLM | 15.9 | 16.4 | 1.0 |
| B2 LLM + RAG | 17.8 | 18.5 | 1.0 |
| B3 KG + RAG | 16.1 | 16.3 | 1.0 |
| B4 Single-agent KG-RAG | 64.1 | 81.1 | 4.2 |
| B5 DiaSetu | 83.7 | 114.8 | 10.9 |

## Paired tests (Wilcoxon signed-rank, Holm-corrected within metric/language)

```
{
 "faith_en_B5_vs_B1": {
  "p": 5.235385232852993e-12,
  "rank_biserial": 0.6774193548387096,
  "n": 154,
  "p_holm": 2.0941540931411972e-11
 },
 "faith_en_B5_vs_B2": {
  "p": 0.0001051166701460048,
  "rank_biserial": 0.4318181818181818,
  "n": 154,
  "p_holm": 0.00011255742819426179
 },
 "faith_en_B5_vs_B3": {
  "p": 5.627871409713089e-05,
  "rank_biserial": 0.43529411764705883,
  "n": 154,
  "p_holm": 0.00011255742819426179
 },
 "faith_en_B5_vs_B4": {
  "p": 4.05610284605003e-09,
  "rank_biserial": 0.5777777777777777,
  "n": 154,
  "p_holm": 1.216830853815009e-08
 },
 "faith_hi_B5_vs_B1": {
  "p": 0.01471010886699958,
  "rank_biserial": 0.18072289156626506,
  "n": 154,
  "p_holm": 0.05884043546799832
 },
 "faith_hi_B5_vs_B2": {
  "p": 0.9305321435139231,
  "rank_biserial": -0.012345679012345678,
  "n": 154,
  "p_holm": 1.0
 },
 "faith_hi_B5_vs_B3": {
  "p": 0.7083071096700384,
  "rank_biserial": 0.012658227848101266,
  "n": 154,
  "p_holm": 1.0
 },
 "faith_hi_B5_vs_B4": {
  "p": 0.6966967956080212,
  "rank_biserial": 0.1320754716981132,
  "n": 154,
  "p_holm": 1.0
 },
 "halluc_en_B5_vs_B1": {
  "p": 1.0613589049132896e-20,
  "rank_biserial": -0.978021978021978,
  "n": 154,
  "p_holm": 4.245435619653158e-20
 },
 "halluc_en_B5_vs_B2": {
  "p": 1.9714083875566957e-14,
  "rank_biserial": -0.8021978021978022,
  "n": 154,
  "p_holm": 2.833479104389448e-14
 },
 "halluc_en_B5_vs_B3": {
  "p": 8.231808356348e-15,
  "rank_biserial": -0.8372093023255814,
  "n": 154,
  "p_holm": 2.4695425069043998e-14
 },
 "halluc_en_B5_vs_B4": {
  "p": 1.416739552194724e-14,
  "rank_biserial": -0.7894736842105263,
  "n": 154,
  "p_holm": 2.833479104389448e-14
 },
 "halluc_hi_B5_vs_B1": {
  "p": 1.0876728652262918e-10,
  "rank_biserial": -0.7714285714285715,
  "n": 154,
  "p_holm": 4.350691460905167e-10
 },
 "halluc_hi_B5_vs_B2": {
  "p": 9.989051586896954e-06,
  "rank_biserial": -0.5135135135135135,
  "n": 154,
  "p_holm": 1.9978103173793908e-05
 },
 "halluc_hi_B5_vs_B3": {
  "p": 1.2371970198742376e-07,
  "rank_biserial": -0.5949367088607594,
  "n": 154,
  "p_holm": 3.711591059622713e-07
 },
 "halluc_hi_B5_vs_B4": {
  "p": 0.9068274467904143,
  "rank_biserial": -0.0136986301369863,
  "n": 154,
  "p_holm": 0.9068274467904143
 },
 "xcons_B5_vs_B1": {
  "p": 0.4615814398198328,
  "rank_biserial": 0.037037037037037035,
  "n": 67
 },
 "xcons_B5_vs_B2": {
  "p": 0.5810847774688901,
  "rank_biserial": 0.03125,
  "n": 70
 },
 "xcons_B5_vs_B3": {
  "p": 0.6277523288057846,
  "rank_biserial": 0.09375,
  "n": 70
 },
 "xcons_B5_vs_B4": {
  "p": 0.7928390890150759,
  "rank_biserial": 0.0,
  "n": 48
 }
}
```