# Predeclared research protocol

## Problem and contribution

Many retrieval comparisons hold the number of selected chunks constant while varying chunk size. The resulting context volumes differ. This project studies how conclusions about chunking and embedding choice change when the actual retrieved-text allowance is controlled.

The contribution is a reproducible comparison with common evidence identities, a common context tokenizer, explicit final-chunk handling, and auditable query-level outputs.

## Hypotheses (not conclusions)

- H1: A larger-chunk advantage under fixed top-k decreases under equal-budget selection for at least some configurations.
- H2: Chunker rankings depend on the retrieval embedding model even under equal budgets.
- H3: Overlap increases duplicated context use, and its evidence-recall benefit may decrease when that duplicated text consumes a fixed budget.

Null or mixed findings are valid project outcomes. Interpret results within the sampled corpus.

## Primary comparisons

Primary: fixed-64 versus fixed-128, within each model, at top-3 and a 256-token context cap. Record A−B recall differences and confidence intervals for both protocols. A ranking reversal means the estimated difference changes sign. Crossing zero in an exploratory interval is not proof of equivalence.

Secondary: all declared chunkers at top-1/top-5 and budgets 128/512, plus whole-chunk selection. These are sensitivity analyses, not additional independent hypothesis confirmations. The full study config includes seven chunking configurations and three retrieval models.

Use no reranking, hybrid search or generation in the primary experiment. This isolates the selection-budget question. Report token utilization alongside evidence metrics. Budget allocation is based on retrieved text, not total original chunk size after clipping.

## Statistical plan

Compute paired per-query differences and resample source-document clusters using seed 42. Report mean difference and percentile 95% confidence interval from 2,000 bootstrap draws for the study. These are exploratory unadjusted intervals. Preserve query pairing; do not count timing repeats as separate samples. Very small document samples support a pilot only.

## Evaluation boundaries

SQuAD is an answer-location proxy and mostly supports extractive questions. Report this explicitly and do not claim full context sufficiency, multi-hop reasoning or general RAG answer accuracy. For stronger evidence, add a manually verified supporting-passage subset without changing the experiment pipeline.

If configurations fail the model-token-window check, reduce the complete predeclared chunk grid consistently and document the amended config before the final run. Do not selectively keep only successful/high-scoring runs.

## Report outline

1. Problem statement and why top-k can change context volume.
2. Literature context and the scope of the chosen gap.
3. Dataset provenance, sampling, label semantics and limitations.
4. Chunking, embedding prefixes, tokenizers and selection policies.
5. Primary paired results and actual context use.
6. Sensitivity to budget, overlap and final-chunk handling.
7. Efficiency measurements, uncertainty and limitations.
8. Conclusions supported by measured results and future validation.
