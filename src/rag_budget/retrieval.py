"""Rank once; vary only selection. Budget counts duplicated context too."""
from dataclasses import replace


def rank(chunks, vectors, query_vector, encoder):
    if hasattr(vectors, "shape"):
        scores = vectors @ query_vector
        scored = [(float(score), chunk) for score, chunk in zip(scores, chunks)]
    else:
        scored = [(encoder.similarity(query_vector, vector), chunk)
                  for chunk, vector in zip(chunks, vectors)]
    return sorted(scored, key=lambda pair: (-pair[0], pair[1].id))


def select(ranked, policy, limit, counter):
    if limit <= 0:
        raise ValueError("Retrieval limit must be positive")
    if policy == "top_k":
        return [chunk for _, chunk in ranked[:limit]]
    if policy not in {"budget_prefix", "budget_whole"}:
        raise ValueError(f"Unknown selection policy: {policy}")
    selected, texts = [], []
    for _, chunk in ranked:
        if counter.context(texts + [chunk.text]) <= limit:
            selected.append(chunk)
            texts.append(chunk.text)
        elif policy == "budget_prefix":
            # Preserve rank order: include a source-aligned prefix of the first
            # non-fitting chunk, then stop. Do not skip to lower-ranked chunks.
            prefix, end = counter.prefix(chunk.text, texts, limit)
            if prefix:
                selected.append(replace(chunk, end=chunk.start + end, text=prefix))
            break
        else:
            # Whole-chunk sensitivity preserves the same ranked prefix, but
            # leaves the final non-fitting chunk out instead of clipping it.
            break
    return selected
