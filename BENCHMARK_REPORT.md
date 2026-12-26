# VeriRAG Benchmark Report

## 1. Run Metadata

- **Timestamp:** 2026-12-26T16:57:41.985160+00:00
- **Run ID:** `groq_stratified_12`
- **Git SHA:** `9ab33bb557b2`
- **Generator Model:** `openai/gpt-oss-120b`
- **Judge Model:** `qwen/qwen3.8-27b`
- **Corpus Count:** 10
- **Total USD Cost:** $0.000000

## 2. 4-Tier Ablation Summary Table

| Tier | Faithfulness | Relevance | Context Recall | Num. Acc. | Abstention | Rerank Fallback % | p50/p95/p99 ms | Cost ($) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `tier1_dense_only` | 1.000 | 0.556 | 0.667 | 33.3% | 100.0% | 0.0% | 1416.6/9979.7/15833.0 | $0.0000 |
| `tier2_dense_calc` | 1.000 | 0.556 | 0.667 | 44.4% | 100.0% | 0.0% | 11788.9/23062.0/24763.7 | $0.0000 |
| `tier3_hybrid_calc` | 1.000 | 0.778 | 0.833 | 77.8% | 100.0% | 0.0% | 18282.5/46739.9/48160.8 | $0.0000 |
| `tier4_full` | 1.000 | 0.778 | 0.833 | 66.7% | 100.0% | 100.0% | 6107.8/46658.5/48080.1 | $0.0000 |

## 3. Pairwise Significance (McNemar's Test)

| Comparison | Pairs (n) | A-only | B-only | p-value | Significant (p < 0.05) |
| :--- | ---: | ---: | ---: | ---: | :--- |
| `tier2_dense_calc vs tier1_dense_only` | 12 | 1 | 0 | 1.0000 | No |
| `tier3_hybrid_calc vs tier2_dense_calc` | 12 | 3 | 0 | 0.2500 | No |
| `tier4_full vs tier3_hybrid_calc` | 12 | 0 | 1 | 1.0000 | No |
| `tier4_full vs tier1_dense_only` | 12 | 3 | 0 | 0.2500 | No |

## 4. Category Breakdown

| Tier | Category | Count | Num. Acc. / Abstention | Faithfulness | Context Recall |
| :--- | :--- | ---: | ---: | ---: | ---: |
| `tier1_dense_only` | Single-Hop | 3 | 100.0% | 1.000 | 1.000 |
| `tier1_dense_only` | Multi-Step Arithmetic | 3 | 0.0% | 1.000 | 0.667 |
| `tier1_dense_only` | Cross-Company | 3 | 0.0% | 1.000 | 0.333 |
| `tier1_dense_only` | Unanswerable | 3 | 100.0% | N/A | N/A |
| `tier2_dense_calc` | Single-Hop | 3 | 100.0% | 1.000 | 1.000 |
| `tier2_dense_calc` | Multi-Step Arithmetic | 3 | 33.3% | 1.000 | 0.667 |
| `tier2_dense_calc` | Cross-Company | 3 | 0.0% | 1.000 | 0.333 |
| `tier2_dense_calc` | Unanswerable | 3 | 100.0% | N/A | N/A |
| `tier3_hybrid_calc` | Single-Hop | 3 | 100.0% | 1.000 | 1.000 |
| `tier3_hybrid_calc` | Multi-Step Arithmetic | 3 | 66.7% | 1.000 | 0.667 |
| `tier3_hybrid_calc` | Cross-Company | 3 | 66.7% | 1.000 | 0.833 |
| `tier3_hybrid_calc` | Unanswerable | 3 | 100.0% | N/A | N/A |
| `tier4_full` | Single-Hop | 3 | 100.0% | 1.000 | 1.000 |
| `tier4_full` | Multi-Step Arithmetic | 3 | 33.3% | 1.000 | 0.667 |
| `tier4_full` | Cross-Company | 3 | 66.7% | 1.000 | 0.833 |
| `tier4_full` | Unanswerable | 3 | 100.0% | N/A | N/A |

## 5. Failure Taxonomy

| Query ID | Tier | Category | Root-Cause Tag | Rationale |
| :--- | :--- | :--- | :--- | :--- |
| `calc_001` | `tier4_full` | multi_step_arithmetic | `table_parse_error` | The system answer correctly identifies the revenue figures for FY2024 ($60,922 million) and FY2025 ($130,497 million) fr |
| `calc_002` | `tier4_full` | multi_step_arithmetic | `false_abstention` | The system correctly identified that the provided contexts (which contain only exhibit lists and filing dates, not finan |
| `comp_002` | `tier4_full` | cross_company_comparative | `false_abstention` | The system correctly identified that the retrieved contexts do not contain PayPal's FY2025 operating income (only NVIDIA |
| `calc_001` | `tier1_dense_only` | multi_step_arithmetic | `table_parse_error` | The system answer correctly identifies the revenue figures ($60.9B and $130.5B) and the growth percentage (~114%) direct |
| `calc_001` | `tier2_dense_calc` | multi_step_arithmetic | `tool_skip` | The system answer correctly identifies the revenue figures ($60.9B and $130.5B) and the 114% growth rate directly from t |
