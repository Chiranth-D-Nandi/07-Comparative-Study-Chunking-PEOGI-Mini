from dataclasses import dataclass
import re
from .text import units


@dataclass(frozen=True)
class Chunk:
    id: str
    doc_id: str
    start: int
    end: int
    text: str


def chunk_documents(docs, strategy, size, overlap=0, semantic_encoder=None, threshold=0.5):
    """Sizes/overlap are shared lexical source units, not model-specific tokens.

    Sentence/semantic strategies prefer sentence ends but always enforce size.
    Semantic segmentation uses a separate fixed encoder for every retrieval model.
    """
    if strategy not in {"fixed", "sentence", "semantic"}:
        raise ValueError(f"Unknown chunker: {strategy}")
    if size <= 0 or overlap < 0 or overlap >= size:
        raise ValueError("Require size > overlap >= 0")
    chunks = []
    for doc_id, text in docs.items():
        positions = units(text)
        if not positions:
            continue
        boundaries = {len(positions)}
        if strategy != "fixed":
            sentence_ends = {m.end() for m in re.finditer(r"[.!?](?:\s+|$)|\n\s*\n", text)}
            boundaries.update(i + 1 for i, (_, end) in enumerate(positions)
                              if any(end <= b <= (positions[i + 1][0] if i + 1 < len(positions) else len(text))
                                     for b in sentence_ends))
        if strategy == "semantic":
            if semantic_encoder is None:
                raise ValueError("Semantic chunking needs a fixed segmentation encoder")
            # Split oversized sentences before embedding as well as before
            # indexing. Never silently embed only the beginning of a sentence.
            previous = 0
            for boundary in sorted(boundaries):
                boundaries.update(range(previous + size, boundary, size))
                previous = boundary
            ends = sorted(boundaries)
            starts = [0] + ends[:-1]
            sentences = [text[positions[a][0]:positions[b - 1][1]] for a, b in zip(starts, ends)]
            vectors = semantic_encoder.encode_documents(sentences)
            boundaries = {ends[i] for i in range(len(ends) - 1)
                          if semantic_encoder.similarity(vectors[i], vectors[i + 1]) < threshold}
            boundaries.add(len(positions))
        start = 0
        while start < len(positions):
            hard_end = min(start + size, len(positions))
            preferred = [b for b in boundaries if start + overlap < b <= hard_end]
            if strategy == "semantic":
                preferred = [b for b in preferred if b - start >= max(overlap + 1, size // 2)]
                end = min(preferred) if preferred else hard_end
            else:
                end = max(preferred) if preferred else hard_end
            a, b = positions[start][0], positions[end - 1][1]
            chunks.append(Chunk(f"{doc_id}:{a}:{b}", doc_id, a, b, text[a:b]))
            if end == len(positions):
                break
            start = end - overlap
    return chunks
