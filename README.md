# RAG Budget Lab

**Course:** Prompt Engineering  
**Project:** Comparative Analysis of Chunking Strategies and Embedding Models on RAG Retrieval

## Run from the shared ZIP

1. Extract the ZIP into a folder. Open PowerShell in the extracted folder containing `run.py`. Use Python 3.11 or later.
2. To view the completed study immediately, open `results/study-recovered/report.html` in a browser.
3. To try the demo, run these commands from the extracted folder. The demo runs with Python's standard library.

```powershell
python run.py run --config configs/demo.json --output results/my-demo
Invoke-Item .\results\my-demo\report.html
```

4. To reproduce the full study with the included SQuAD subset and pinned model revisions, create a virtual environment and run:

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements-lock.txt
.\.venv\Scripts\python.exe run.py run --config results/study-recovered/replay-config.json --output results/my-study
.\.venv\Scripts\python.exe tools/summarize_results.py results/my-study
Invoke-Item .\results\my-study\report.html
```

The full study needs internet access for dependency installation and the initial model and tokenizer downloads. Use a fresh output folder on each run, such as `results/my-demo-2` or `results/my-study-2`.

## Research question

Does the relative performance of chunking–embedding combinations change when retrieval is constrained by the same context-token allowance, instead of the same number of chunks?

At top-5, five 128-token chunks can expose approximately twice as much text as five 64-token chunks. This project measures that confound directly. It does not assume equal-budget retrieval will favor any particular method.

## Delivered study

The completed run is in `results/study-recovered`: 200 questions from 12 SQuAD articles, three embedding models, seven chunking configurations, and nine selection settings, producing 37,800 query/protocol observations.

- [Measured findings and confidence intervals](results/study-recovered/FINDINGS.md)
- [Interactive results report](results/study-recovered/report.html)
- [Research protocol](RESEARCH_PROTOCOL.md)

The fixed-64 versus fixed-128 point-estimate ranking reverses between top-3 and a 256-token cap in all three models. The paired change in their recall difference is +10.73 to +12.40 percentage points toward smaller chunks. See the findings for uncertainty and limits: SQuAD supplies answer-location proxies, and this experiment evaluates retrieval rather than generated answers.

The run required recovery after interruptions. Timing columns include a substantial wall-time outlier and should be treated as diagnostics, not controlled evidence that a model or chunker is faster.

## Quick start: no dependencies

From this folder, with Python 3.11 or later:

```powershell
python -m unittest discover -s tests -v
python run.py run --config configs/demo.json --output results/demo
```

Open `results/demo/report.html`. Demo data is hand-authored synthetic text and the TF-IDF baseline is lexical, **not a neural embedding model**. These outputs demonstrate the software and must not be presented as research findings.

## Real embedding experiments

```powershell
python -m venv .venv
.venv/Scripts/python -m pip install -e ".[neural]"
New-Item -ItemType Directory -Force data/raw
Invoke-WebRequest https://rajpurkar.github.io/SQuAD-explorer/dataset/dev-v1.1.json -OutFile data/raw/dev-v1.1.json
.venv/Scripts/python run.py import-squad --source data/raw/dev-v1.1.json --output data/squad-pilot.json --articles 4 --questions 40
.venv/Scripts/python run.py run --config configs/pilot.json --output results/pilot
```

Initial execution downloads public models and the shared tokenization vocabulary. Models stay under `.cache/models`. CPU execution is supported. Dependencies and downloaded model revisions are recorded per run. For byte-for-byte reruns, add the recorded model commit as `revision` to each model spec, including the segmentation model, and retain the dataset hash and dependency lockfile. Timing measurements naturally vary.

The pilot compares MiniLM and BGE-small. To run the larger study with E5-small as well:

```powershell
.venv/Scripts/python run.py import-squad --source data/raw/dev-v1.1.json --output data/squad-study.json --articles 12 --questions 200
.venv/Scripts/python run.py run --config configs/study.json --output results/study
python tools/summarize_results.py results/study
python tools/finalize_provenance.py results/study
.venv/Scripts/python tools/validate_run.py results/study
python tools/package_project.py --results results/study
```

The provided grids are predeclared defaults, not tuned winners. Use a development dataset for any tuning and a different dataset/file for final evaluation. Do not tune on the reported evaluation questions. SQuAD is a **single Wikipedia-based corpus**, so this study cannot establish cross-domain generalization.

`requirements-lock.txt` records the environment used for the delivered run. Install it from the project root with `.venv/Scripts/python -m pip install -r requirements-lock.txt` when reproducing those versions. The handoff ZIP excludes downloaded model weights and regenerable vector indexes to keep it small. Its measured outputs, source chunks, and retrieval traces remain available for inspection.

## Experimental design

1. Keep natural documents, the query set, source labels and exhaustive cosine-search implementation fixed.
2. Segment documents using fixed windows, sentence-boundary packing or semantic breakpoints. Chunk size and overlap use a shared regex source tokenizer (`words` and individual punctuation marks).
3. Semantic segmentation uses a fixed MiniLM encoder, independent of the retrieval encoder. A breakpoint occurs below a configured adjacent-sentence cosine threshold. The chunker prefers the earliest breakpoint after half the target size, and enforces a maximum size. Oversized sentences are split before embedding. The demo substitutes TF-IDF segmentation to remain dependency-free.
4. Retrieve with MiniLM, BGE-small and E5-small using normalized vectors, cosine similarity and documented query/document prefixes. Inputs exceeding a model's actual token window fail explicitly rather than silently truncating.
5. Rank once per query/configuration. Apply the following policies to the same ranking:
   - `top_k`: take k whole chunks, with no context cap.
   - `budget_prefix` (primary): append ranked chunks until the next exceeds B. Include its longest fitting source-aligned prefix, then stop.
   - `budget_whole` (sensitivity): stop before the first chunk that does not fit. No partial chunks and no skipping to lower ranks.
6. Measure actual context token use with the **same `cl100k_base` tokenizer for every model**. Duplicate text and the two-newline separators consume budget. No titles, metadata or generation prompts are serialized. B is an upper bound, not a promise of exactly B tokens. Unused allowance and selection effects are part of the analysis.
7. Compare chunker pairs within each model/protocol/limit using paired per-query evidence-recall differences and source-document-cluster bootstrap intervals. Compare those contrasts across protocols; inspect ranking reversals and effect sizes, not only the highest aggregate score.

Small (64) and larger (128) chunks are intentionally within the narrowest embedding model's input window. Model input tokens, chunk source units, and shared context-budget tokens are different quantities. Do not label all three as interchangeable tokens.

## Metrics

Primary outcomes are unique-source evidence recall, evidence precision and complete-evidence recovery. A source token is relevant when it intersects an annotated evidence span, including labels that begin or end inside a word. Retrieval must contain the whole source token to recover it. Source token identity includes document ID and position. Overlapping chunks cannot count the same evidence twice. An evidence group can contain several jointly required spans; several groups represent alternative complete valid supports. The highest-recall alternative is scored, with overlap as a tie-breaker.

- Evidence recall: recovered relevant source tokens / annotated relevant source tokens.
- Evidence precision: recovered relevant source tokens / unique retrieved source tokens. This is annotation-relative.
- Full evidence: 1 when all tokens in at least one complete evidence group are retrieved.
- Evidence hit: 1 when any annotated evidence token is retrieved.
- Context tokens: shared-tokenizer length of the actual concatenated selected texts, including duplicates.
- Duplicate fraction: 1 − unique retrieved lexical source tokens / total retrieved lexical source tokens.
- Efficiency: chunking and embedding time, model load time, query embedding time, exhaustive search time, selection time, number of indexed chunks, and serialized JSON vector-index size.

Chunk-level nDCG is intentionally not a primary outcome: changing chunk boundaries changes the candidate units and their relevance labels. Source-level evidence coverage provides a common comparison target.

Bootstrap intervals quantify variation over source-document clusters, with paired query differences preserved. They are exploratory, unadjusted for many comparisons, and unreliable with very few clusters. Timing repeats measure execution noise; they do not create additional independent evidence observations. The queries themselves remain fixed.

## Data and label limitations

SQuAD supplies crowdworker questions and answer character offsets. The importer joins the original paragraphs of each article and preserves exact answer offsets. It keeps all paragraphs of the selected articles as distractors, then samples answerable questions deterministically. It does not stitch unrelated articles into artificial documents.

**Answer spans are proxies for answer-location retrieval, not exhaustive supporting evidence.** High span recall does not prove adequate reasoning context, citation faithfulness or correct generated answers. Additional valid support may be unannotated. The provided pipeline supports manually verified, larger supporting spans and multiple required spans. For a stronger final submission, annotate a held-out subset with full supporting passages and report agreement or an adjudication process.

Custom dataset schema:

```json
{
  "name": "Verified evidence corpus",
  "kind": "human_annotated",
  "documents": [{"id": "d1", "text": "The reactor operates at 300 kelvin."}],
  "queries": [{
    "id": "q1",
    "text": "At what temperature does the reactor operate?",
    "type": "factual",
    "evidence": [[{"doc_id": "d1", "start": 0, "end": 34}]]
  }]
}
```

Offsets are Python Unicode character indices with exclusive ends. Optional evidence `text` fields must exactly match the source substring. The loader validates all offsets. For questions requiring several spans, put them in one inner list. Use additional inner lists only for independently sufficient alternatives.

## Outputs

Each run requires a new output directory to prevent accidental replacement:

| File | Purpose |
|---|---|
| `report.html` | Portable comparison table, plot and interpretation notes |
| `summary.csv` | Per-configuration and protocol averages |
| `per_query.csv` | Query-level metrics and measured latency |
| `paired_contrasts.csv` | Within-model chunker comparisons with 95% cluster-bootstrap intervals |
| `protocol_effects.csv` | Paired difference-in-differences: (A−B under budget) − (A−B under top-k), for primary k=3 and B=256 |
| `manifest.json` | Config, dataset hash, versions, timestamps, model revisions, run status |
| `chunks-*.json` | Indexed source text and offsets |
| `index-*.json` | Actual serialized vectors used in retrieval |
| `traces.json` | Selected chunk source offsets, including clipped final spans |

An interrupted run retains `status: running` and partial outputs. Do not report those as completed experiments. Raw text and query traces remain local. There is no hosted service, paid API or generation component.

Recover an interrupted run into a **new** directory:

```powershell
.venv/Scripts/python run.py run --config configs/study.json --output results/study-recovered --resume-from results/study
```

Recovery requires an identical configuration and dataset hash. It reuses saved source chunks and vector indexes for completed configurations, retaining their original chunking/embedding timing measurements. Query retrieval and traces are recomputed. The new manifest records recovery provenance. Keep the original directory until the recovered run passes its audit.

The delivered run includes `replay-config.json` with immutable model snapshot revisions, including the semantic-segmentation model. Use it with `run.py run --config results/study-recovered/replay-config.json --output results/replay` for a fresh run with those checkpoints. Some model wrappers omit commit metadata, so `finalize_provenance.py` fills missing fields only when a sole cached snapshot makes the revision unambiguous. It records that resolution method in the manifest.

## Sources

- Supplied literature-review deck: project title and problem statement on slide 1. The context-volume research gap was selected in the project discussion.
- [Chroma: Evaluating Chunking Strategies for Retrieval](https://www.trychroma.com/research/evaluating-chunking): token-level retrieval evaluation.
- [Qu et al.: Is Semantic Chunking Worth the Computational Cost?](https://aclanthology.org/2025.findings-naacl.114/): semantic vs fixed-size chunking.
- [SQuAD](https://rajpurkar.github.io/SQuAD-explorer/): dataset, answer labels and CC BY-SA 4.0 attribution.
- [Sentence Transformers API](https://www.sbert.net/docs/package_reference/sentence_transformer/model.html).
- [MiniLM model card](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2), [BGE model card](https://huggingface.co/BAAI/bge-small-en-v1.5), [E5 model card](https://huggingface.co/intfloat/e5-small-v2).

The code implements a controlled empirical study. It does not establish that this gap is unstudied across the entire literature, and it does not prewrite a favorable conclusion.
