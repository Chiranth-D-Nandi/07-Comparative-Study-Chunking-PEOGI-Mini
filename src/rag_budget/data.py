"""Validated datasets with stable source-character evidence offsets."""
import hashlib
import json
import random
from pathlib import Path


def load_dataset(path):
    raw = Path(path).read_bytes()
    data = json.loads(raw)
    docs = {d["id"]: d["text"] for d in data["documents"]}
    if not docs or len(docs) != len(data["documents"]):
        raise ValueError("Documents must be nonempty with unique IDs")
    ids = set()
    for q in data["queries"]:
        if q["id"] in ids or not q["text"].strip() or not q["evidence"]:
            raise ValueError("Queries need unique IDs, text, and evidence")
        ids.add(q["id"])
        for group in q["evidence"]:
            if not group:
                raise ValueError("Each alternative evidence group must contain a span")
            for span in group:
                text = docs[span["doc_id"]]
                if not 0 <= span["start"] < span["end"] <= len(text):
                    raise ValueError(f"Invalid evidence offset: {q['id']}")
                if "text" in span and text[span["start"]:span["end"]] != span["text"]:
                    raise ValueError(f"Evidence text does not match offsets: {q['id']}")
    if not ids:
        raise ValueError("Dataset has no queries")
    return data, docs, hashlib.sha256(raw).hexdigest()


def import_squad(source, destination, articles=8, questions=200, seed=42):
    """Keep whole natural articles and all their paragraphs as distractors.

    SQuAD answer spans are answer-location proxies, not exhaustive evidence labels.
    Multiple answer annotations become alternative acceptable evidence groups.
    """
    raw = json.loads(Path(source).read_text(encoding="utf-8"))
    rng = random.Random(seed)
    items = list(raw["data"])
    rng.shuffle(items)
    documents, candidates = [], []
    for article_index, article in enumerate(items[:articles]):
        parts, offset = [], 0
        doc_id = f"article-{article_index}"
        for para in article["paragraphs"]:
            context = para["context"]
            parts.append(context)
            for qa in para["qas"]:
                groups, seen = [], set()
                for ans in qa.get("answers", []):
                    start = ans["answer_start"]
                    if context[start:start + len(ans["text"]) ] != ans["text"]:
                        raise ValueError(f"SQuAD answer-offset mismatch: {qa['id']}")
                    key = (start, ans["text"])
                    if key not in seen:
                        groups.append([{"doc_id": doc_id, "start": offset + start,
                                        "end": offset + start + len(ans["text"]), "text": ans["text"]}])
                        seen.add(key)
                if groups:
                    candidates.append({"id": qa["id"], "text": qa["question"],
                                       "type": "answer_span_proxy", "evidence": groups})
            offset += len(context) + 2
        documents.append({"id": doc_id, "title": article["title"], "text": "\n\n".join(parts)})
    rng.shuffle(candidates)
    dataset = {"name": "SQuAD article retrieval subset", "kind": "benchmark_proxy",
               "label_note": "Crowdworker answer spans, not exhaustive supporting evidence. No answer generation evaluation.",
               "source": "https://rajpurkar.github.io/SQuAD-explorer/", "license": "CC BY-SA 4.0",
               "sampling_seed": seed, "documents": documents, "queries": candidates[:questions]}
    Path(destination).parent.mkdir(parents=True, exist_ok=True)
    Path(destination).write_text(json.dumps(dataset, indent=2, ensure_ascii=False), encoding="utf-8")
    load_dataset(destination)
    return len(documents), len(dataset["queries"])
