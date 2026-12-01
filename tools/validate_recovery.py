"""Check that recovered retrieval reproduces all previously saved quality metrics."""
import argparse
import csv
from pathlib import Path


def read(path):
    with (path / "per_query.csv").open(encoding="utf-8", newline="") as file:
        return list(csv.DictReader(file))


def validate(original, recovered):
    def key(row):
        return tuple(row[k] for k in ("model", "chunker", "query_id", "policy", "limit"))
    new = {key(row): row for row in read(recovered)}
    old = read(original)
    metrics = ("evidence_recall", "evidence_precision", "evidence_f1", "evidence_full", "evidence_hit",
               "context_tokens", "unique_source_tokens", "duplicate_fraction", "selected_chunks")
    for row in old:
        target = new[key(row)]
        for metric in metrics:
            if abs(float(row[metric]) - float(target[metric])) > 1e-10:
                raise AssertionError(f"Recovered result changed: {key(row)}, {metric}")
    print(f"Recovered run reproduces all {len(old):,} previously saved observations across {len(metrics)} quality/context metrics.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("original", type=Path)
    parser.add_argument("recovered", type=Path)
    args = parser.parse_args()
    validate(args.original, args.recovered)
