"""Evidence scored on unique source-token identities, independent of chunks."""
import random
from bisect import bisect_left, bisect_right
from .text import units


def token_ids(docs):
    return {doc_id: units(text) for doc_id, text in docs.items()}


def covered_tokens(spans, positions, evidence=False):
    result = set()
    for span in spans:
        entries = positions[span["doc_id"]]
        left = (max(0, bisect_right(entries, (span["start"], float("inf"))) - 1)
                if evidence else bisect_left(entries, (span["start"], -1)))
        right = bisect_left(entries, (span["end"], -1))
        for i in range(left, right):
            start, end = entries[i]
            # Partial source tokens cannot count as fully recovered evidence.
            included = (start < span["end"] and end > span["start"]) if evidence else (start >= span["start"] and end <= span["end"])
            if included:
                result.add((span["doc_id"], i))
    return result


def evaluate(selected, query, positions, counter):
    retrieved = covered_tokens([{"doc_id": c.doc_id, "start": c.start, "end": c.end}
                                for c in selected], positions)
    # A label that cuts through a word marks its containing source token relevant.
    # Retrieval still needs the whole token; clipping cannot claim partial words.
    groups = [covered_tokens(g, positions, evidence=True) for g in query["evidence"]]
    if any(not g for g in groups):
        raise ValueError("Evidence must contain at least one complete source token")
    # Each group is a complete alternative evidence set. Never mix alternatives
    # to claim complete recovery of an answer that no single group supports.
    recalls = [len(retrieved & g) / len(g) for g in groups]
    best = max(range(len(groups)), key=lambda i: (recalls[i], len(retrieved & groups[i])))
    relevant = len(retrieved & groups[best])
    recall = recalls[best]
    precision = relevant / len(retrieved) if retrieved else 0.0
    raw_units = sum(len(units(c.text)) for c in selected)
    return {"evidence_recall": recall, "evidence_precision": precision,
            "evidence_f1": 2 * precision * recall / (precision + recall) if precision + recall else 0.0,
            "evidence_hit": float(relevant > 0), "evidence_full": float(recall == 1),
            "context_tokens": counter.context([c.text for c in selected]),
            "unique_source_tokens": len(retrieved), "selected_chunks": len(selected),
            "duplicate_fraction": 1 - len(retrieved) / raw_units if raw_units else 0.0}


def bootstrap_mean_ci(values, seed=42, samples=1000):
    if not values:
        return [0.0, 0.0]
    rng = random.Random(seed)
    n = len(values)
    means = sorted(sum(rng.choices(values, k=n)) / n for _ in range(samples))
    return [means[int(samples * .025)], means[min(samples - 1, int(samples * .975))]]


def paired_cluster_ci(rows_a, rows_b, seed=42, samples=1000):
    """Paired query differences; resample source-document query clusters."""
    b = {r["query_id"]: r for r in rows_b}
    groups = {}
    for row in rows_a:
        other = b[row["query_id"]]
        groups.setdefault(row["cluster"], []).append(row["evidence_recall"] - other["evidence_recall"])
    if not groups:
        return {"mean_delta": 0.0, "ci_low": 0.0, "ci_high": 0.0, "clusters": 0}
    rng = random.Random(seed)
    keys = sorted(groups)
    estimates = []
    for _ in range(samples):
        selected = [v for key in rng.choices(keys, k=len(keys)) for v in groups[key]]
        estimates.append(sum(selected) / len(selected))
    estimates.sort()
    values = [v for group in groups.values() for v in group]
    return {"mean_delta": sum(values) / len(values), "ci_low": estimates[int(samples * .025)],
            "ci_high": estimates[min(samples - 1, int(samples * .975))], "clusters": len(keys)}
