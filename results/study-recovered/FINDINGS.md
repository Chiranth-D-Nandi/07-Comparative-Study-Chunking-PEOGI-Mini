# Comparative Analysis of Chunking Strategies and Embedding Models on RAG Retrieval

## Research question

Does a fixed number of chunks lead to different conclusions from an equal retrieved-token allowance?

## Run scope

Completed run: 200 queries, 12 documents, 3 retrieval models. Shared context tokenizer: `cl100k_base`. Dataset kind: `benchmark_proxy`.

Crowdworker answer spans, not exhaustive supporting evidence. No answer generation evaluation.

## Primary comparison

Fixed-64 versus fixed-128, within each model. A positive difference favors fixed-64. Top-3 has no token cap. Budget-prefix uses a 256-token cap and may clip the final ranked chunk.

| Model | Protocol | Recall: 64 | Recall: 128 | Context: 64 | Context: 128 | Recall difference, percentage points (95% cluster CI) |
|---|---|---:|---:|---:|---:|---|
| sentence-transformers/all-MiniLM-L6-v2 | top_k 3 | 0.724 | 0.773 | 213.5 | 421.2 | -4.84 [-11.21, +1.31] |
| sentence-transformers/all-MiniLM-L6-v2 | budget_prefix 256 | 0.738 | 0.674 | 255.9 | 255.9 | +6.44 [+1.33, +11.41] |
| BAAI/bge-small-en-v1.5 | top_k 3 | 0.735 | 0.770 | 215.5 | 424.6 | -3.50 [-8.49, +2.87] |
| BAAI/bge-small-en-v1.5 | budget_prefix 256 | 0.753 | 0.664 | 255.9 | 255.9 | +8.90 [+2.89, +16.08] |
| intfloat/e5-small-v2 | top_k 3 | 0.769 | 0.826 | 215.1 | 426.2 | -5.73 [-9.21, -0.27] |
| intfloat/e5-small-v2 | budget_prefix 256 | 0.779 | 0.729 | 255.9 | 255.9 | +5.01 [-1.52, +12.49] |

**Measured result:** the fixed-64 versus fixed-128 ranking reverses between top-3 and the 256-token cap in 3 of 3 evaluated models. This result concerns this corpus, these models, and the declared selection policies. It shows why a fixed number of chunks and a fixed text allowance can lead to different assessments.


## Change in the chunk-size comparison

The effect below is (64−128 under budget-prefix) minus (64−128 under top-k). Positive values mean controlling the context allowance shifts the relative result toward smaller chunks. Intervals are paired across queries and clustered by source article.

| Model | Change, percentage points | 95% cluster CI | Article clusters |
|---|---:|---|---:|
| sentence-transformers/all-MiniLM-L6-v2 | +11.28 | [+7.48, +14.15] | 12 |
| BAAI/bge-small-en-v1.5 | +12.40 | [+6.63, +17.95] | 12 |
| intfloat/e5-small-v2 | +10.73 | [+5.84, +15.52] | 12 |

## Interpretation

Read both the recall differences and actual context volumes. The comparison under a budget changes the selection rule as well as restricting text volume. Prefix clipping and stopping before a non-fitting whole chunk are therefore reported separately. A shift in relative performance supports sensitivity to the evaluation protocol in this dataset; it does not establish that one chunk size is universally preferable.

## Limitations

- SQuAD answer locations are proxies, not complete supporting evidence. Precision is annotation-relative.
- The corpus is Wikipedia-based and the experiment evaluates retrieval only.
- The source-article sample is small. Bootstrap intervals are exploratory and unadjusted for multiple comparisons.
- Semantic chunking uses a fixed segmentation encoder and a predeclared threshold; other semantic methods may differ.
- Token caps are upper bounds. Different policies can leave different amounts unused.
- Timings use this machine's CPU and exhaustive cosine search, not a production vector database.

## Reproduction and evidence

See [interactive results](report.html), [summary](summary.csv), [query-level metrics](per_query.csv), [within-protocol contrasts](paired_contrasts.csv), [protocol effects](protocol_effects.csv), and [configuration/provenance](manifest.json).

Dataset SHA-256: `3e2ff5d0339e0799560e1453c7672a284c0c5096832b74ab77a523b3763fd6bf`

## Timing caveat for this recovered run

The experiment spans interrupted and recovered execution. Saved indexing times for reused vectors retain their original wall-clock measurements. Treat timing columns as diagnostic measurements, not controlled evidence of relative model or chunker speed. Run the grid uninterrupted before making efficiency claims. Source-trace audits independently validate retrieval quality and context limits.

Observed timing outlier: `intfloat/e5-small-v2` / `fixed-128-overlap16` took 1,953.3 seconds to index, against a 44.6-second median across indexed configurations.
