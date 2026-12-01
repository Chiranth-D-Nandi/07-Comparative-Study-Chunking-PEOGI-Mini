"""Write an evidence-linked project findings note from completed measurements."""
import argparse
import csv
import json
import statistics
from pathlib import Path


def read_csv(path):
    with path.open(encoding="utf-8", newline="") as file:
        return list(csv.DictReader(file))


def summarize(directory):
    manifest = json.loads((directory / "manifest.json").read_text(encoding="utf-8"))
    if manifest["status"] != "complete":
        raise ValueError("Cannot summarize an incomplete run")
    summaries = read_csv(directory / "summary.csv")
    contrasts = read_csv(directory / "paired_contrasts.csv")
    effects = read_csv(directory / "protocol_effects.csv")
    models = list(dict.fromkeys(r["model"] for r in summaries))
    lines = ["# Comparative Analysis of Chunking Strategies and Embedding Models on RAG Retrieval", "",
             "## Research question", "",
             "Does a fixed number of chunks lead to different conclusions from an equal retrieved-token allowance?", "",
             "## Run scope", "",
             f"Completed run: {manifest['queries']} queries, {manifest['documents']} documents, {len(models)} retrieval models. "
             f"Shared context tokenizer: `{manifest['budget_tokenizer']}`. Dataset kind: `{manifest['dataset_kind']}`.", "",
             manifest["label_note"], "",
             "## Primary comparison", "",
             "Fixed-64 versus fixed-128, within each model. A positive difference favors fixed-64. "
             "Top-3 has no token cap. Budget-prefix uses a 256-token cap and may clip the final ranked chunk.", "",
             "| Model | Protocol | Recall: 64 | Recall: 128 | Context: 64 | Context: 128 | Recall difference, percentage points (95% cluster CI) |",
             "|---|---|---:|---:|---:|---:|---|" ]
    primary_differences = []
    for model in models:
        differences = {}
        for policy, limit in (("top_k", 3), ("budget_prefix", 256)):
            lookup = {r["chunker"]: r for r in summaries if r["model"] == model and r["policy"] == policy and int(r["limit"]) == limit}
            if not {"fixed-64", "fixed-128"}.issubset(lookup):
                continue
            a, b = lookup["fixed-64"], lookup["fixed-128"]
            differences[policy] = float(a["evidence_recall"]) - float(b["evidence_recall"])
            contrast = next(r for r in contrasts if r["model"] == model and r["chunker_a"] == "fixed-64" and r["chunker_b"] == "fixed-128" and r["policy"] == policy and int(r["limit"]) == limit)
            lines.append(f"| {model} | {policy} {limit} | {float(a['evidence_recall']):.3f} | {float(b['evidence_recall']):.3f} | {float(a['context_tokens']):.1f} | {float(b['context_tokens']):.1f} | {100*float(contrast['mean_delta']):+.2f} [{100*float(contrast['ci_low']):+.2f}, {100*float(contrast['ci_high']):+.2f}] |")
        if len(differences) == 2:
            primary_differences.append(differences)
    if primary_differences:
        reversals = sum(d["top_k"] * d["budget_prefix"] < 0 for d in primary_differences)
        lines += ["", f"**Measured result:** the fixed-64 versus fixed-128 ranking reverses between top-3 and the 256-token cap in {reversals} of {len(primary_differences)} evaluated models. "
                  "This result concerns this corpus, these models, and the declared selection policies. It shows why a fixed number of chunks and a fixed text allowance can lead to different assessments.", ""]
    lines += ["", "## Change in the chunk-size comparison", "",
              "The effect below is (64−128 under budget-prefix) minus (64−128 under top-k). "
              "Positive values mean controlling the context allowance shifts the relative result toward smaller chunks. "
              "Intervals are paired across queries and clustered by source article.", "",
              "| Model | Change, percentage points | 95% cluster CI | Article clusters |",
              "|---|---:|---|---:|"]
    for row in effects:
        if row["chunker_a"] == "fixed-64" and row["chunker_b"] == "fixed-128":
            lines.append(f"| {row['model']} | {100*float(row['mean_delta']):+.2f} | [{100*float(row['ci_low']):+.2f}, {100*float(row['ci_high']):+.2f}] | {row['clusters']} |")
    lines += ["", "## Interpretation", "",
              "Read both the recall differences and actual context volumes. The comparison under a budget "
              "changes the selection rule as well as restricting text volume. Prefix clipping and stopping before a non-fitting whole chunk "
              "are therefore reported separately. A shift in relative performance supports sensitivity to the evaluation protocol "
              "in this dataset; it does not establish that one chunk size is universally preferable.", "",
              "## Limitations", "",
              "- SQuAD answer locations are proxies, not complete supporting evidence. Precision is annotation-relative.",
              "- The corpus is Wikipedia-based and the experiment evaluates retrieval only.",
              "- The source-article sample is small. Bootstrap intervals are exploratory and unadjusted for multiple comparisons.",
              "- Semantic chunking uses a fixed segmentation encoder and a predeclared threshold; other semantic methods may differ.",
              "- Token caps are upper bounds. Different policies can leave different amounts unused.",
              "- Timings use this machine's CPU and exhaustive cosine search, not a production vector database.", "",
              "## Reproduction and evidence", "",
              "See [interactive results](report.html), [summary](summary.csv), [query-level metrics](per_query.csv), "
              "[within-protocol contrasts](paired_contrasts.csv), [protocol effects](protocol_effects.csv), "
              "and [configuration/provenance](manifest.json).", "",
              f"Dataset SHA-256: `{manifest['dataset_sha256']}`", ""]
    if manifest.get("resumed_from"):
        lines += ["## Timing caveat for this recovered run", "",
                  "The experiment spans interrupted and recovered execution. Saved indexing times for reused vectors retain their original wall-clock measurements. "
                  "Treat timing columns as diagnostic measurements, not controlled evidence of relative model or chunker speed. "
                  "Run the grid uninterrupted before making efficiency claims. Source-trace audits independently validate retrieval quality and context limits.", ""]
        indexing = {(r["model"], r["chunker"]): float(r["embedding_seconds"]) for r in summaries}
        median_seconds = statistics.median(indexing.values())
        for (model, chunker), seconds in indexing.items():
            if seconds > max(600, median_seconds * 10):
                lines += [f"Observed timing outlier: `{model}` / `{chunker}` took {seconds:,.1f} seconds to index, "
                          f"against a {median_seconds:.1f}-second median across indexed configurations.", ""]
    destination = directory / "FINDINGS.md"
    destination.write_text("\n".join(lines), encoding="utf-8")
    report_path = directory / "report.html"
    if report_path.exists():
        report = report_path.read_text(encoding="utf-8")
        if '<h2>Written findings</h2>' not in report:
            report = report.replace('<h2>Interpretation boundaries</h2>',
                                    '<h2>Written findings</h2><p><a href="FINDINGS.md">Read the measured findings and paired confidence intervals</a>.</p><h2>Interpretation boundaries</h2>', 1)
        if manifest.get("resumed_from") and '<strong>Timing caveat:</strong>' not in report:
            report = report.replace('<h2>Reproducible outputs</h2>',
                                    '<p><strong>Timing caveat:</strong> this run spans interrupted and recovered execution. Treat timings as diagnostic measurements and rerun uninterrupted before making relative speed claims. See the written findings for details.</p><h2>Reproducible outputs</h2>', 1)
        report_path.write_text(report, encoding="utf-8")
    return destination


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("directory", type=Path)
    print(summarize(parser.parse_args().directory).resolve())
