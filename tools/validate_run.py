"""Audit completed output completeness and token caps from raw source traces."""
import argparse
import csv
import json
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
os.environ.setdefault("TIKTOKEN_CACHE_DIR", str(ROOT / ".cache/tiktoken"))
from rag_budget.text import Counter
from rag_budget.data import load_dataset
from rag_budget.chunking import Chunk
from rag_budget.metrics import evaluate, token_ids


def validate(directory):
    manifest = json.loads((directory / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["status"] == "complete", "Incomplete run"
    config = manifest["config"]
    data, docs, digest = load_dataset(ROOT / config["dataset"])
    assert digest == manifest["dataset_sha256"], "Dataset changed since run"
    with (directory / "per_query.csv").open(encoding="utf-8", newline="") as file:
        rows = list(csv.DictReader(file))
    expected = len(config["embeddings"]) * len(config["chunkers"]) * (len(config["top_k"]) + 2 * len(config["budgets"])) * len(data["queries"])
    assert len(rows) == expected, (len(rows), expected)
    def key(row):
        return (row["model"], row["chunker"], row["query_id"], row["policy"], int(row["limit"]))
    lookup = {key(r): r for r in rows}
    assert len(lookup) == expected, "Duplicate query/configuration rows"
    counter = Counter(manifest["budget_tokenizer"])
    traces = json.loads((directory / "traces.json").read_text(encoding="utf-8"))
    assert len(traces) == expected, "Missing traces"
    assert len({key(t) for t in traces}) == expected, "Duplicate traces"
    queries = {q["id"]: q for q in data["queries"]}
    positions = token_ids(docs)
    for trace in traces:
        row = lookup[key(trace)]
        texts = [docs[s["doc_id"]][s["start"]:s["end"]] for s in trace["selected"]]
        actual = counter.context(texts)
        assert actual == int(row["context_tokens"]), "Trace/context token mismatch"
        if trace["policy"] != "top_k":
            assert actual <= trace["limit"], "Budget exceeded"
        for metric in ("evidence_recall", "evidence_precision", "evidence_full", "duplicate_fraction"):
            assert 0 <= float(row[metric]) <= 1, f"Invalid metric: {metric}"
        chunks = [Chunk(s["id"], s["doc_id"], s["start"], s["end"], text)
                  for s, text in zip(trace["selected"], texts)]
        recomputed = evaluate(chunks, queries[trace["query_id"]], positions, counter)
        for metric, value in recomputed.items():
            assert abs(value - float(row[metric])) < 1e-10, f"Source-trace metric mismatch: {metric}"
    assert (directory / "report.html").is_file()
    print(f"Verified {expected:,} unique query/protocol observations, recomputed evidence metrics from source traces, and all context caps.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("directory", type=Path)
    validate(parser.parse_args().directory)
