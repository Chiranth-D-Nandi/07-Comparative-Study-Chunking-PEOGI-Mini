import csv
from dataclasses import asdict
import hashlib
import importlib.metadata
import itertools
import json
import os
from pathlib import Path
import platform
import statistics
import time
from .chunking import Chunk, chunk_documents
from .data import load_dataset
from .embeddings import make_encoder
from .metrics import evaluate, token_ids, paired_cluster_ci
from .retrieval import rank, select
from .text import Counter


def write_csv(path, rows):
    if not rows:
        return
    with Path(path).open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def run(config, base_dir, output, resume_from=None):
    base_dir, output = Path(base_dir), Path(output)
    output.mkdir(parents=True, exist_ok=True)
    if any(output.iterdir()):
        raise ValueError("Output directory is not empty. Choose a new run directory to preserve provenance.")
    dataset_path = base_dir / config["dataset"]
    data, docs, dataset_hash = load_dataset(dataset_path)
    queries, positions = data["queries"], token_ids(docs)
    previous_summaries = []
    resume_from = Path(resume_from) if resume_from else None
    if resume_from:
        previous = json.loads((resume_from / "manifest.json").read_text(encoding="utf-8"))
        if previous["config"] != config or previous["dataset_sha256"] != dataset_hash:
            raise ValueError("Resume requires exactly the same configuration and dataset")
        if (resume_from / "summary.csv").exists():
            with (resume_from / "summary.csv").open(encoding="utf-8", newline="") as file:
                previous_summaries = list(csv.DictReader(file))
    os.environ.setdefault("TIKTOKEN_CACHE_DIR", str(base_dir / ".cache" / "tiktoken"))
    os.environ.setdefault("HF_HOME", str(base_dir / ".cache" / "huggingface"))
    os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
    os.environ.setdefault("HF_HUB_DOWNLOAD_TIMEOUT", "60")
    counter = Counter(config.get("budget_tokenizer", "lexical"))
    seed = config.get("seed", 42)
    if config.get("timing_repeats", 3) < 1:
        raise ValueError("timing_repeats must be positive")
    if len(set(config["top_k"])) != len(config["top_k"]) or len(set(config["budgets"])) != len(config["budgets"]):
        raise ValueError("Duplicate retrieval limits")
    config_ids = set()
    for c in config["chunkers"]:
        if c["id"] in config_ids:
            raise ValueError("Duplicate chunker IDs")
        config_ids.add(c["id"])
    names = [e["name"] for e in config["embeddings"]]
    if len(names) != len(set(names)):
        raise ValueError("Duplicate embedding model names")
    versions = {}
    for package in ("sentence-transformers", "transformers", "torch", "tiktoken", "numpy"):
        try:
            versions[package] = importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError:
            pass
    manifest = {"status": "running", "config": config, "dataset_sha256": dataset_hash,
                "dataset_name": data.get("name"), "dataset_kind": data.get("kind", "custom"),
                "label_note": data.get("label_note", "User-provided source evidence spans"),
                "python": platform.python_version(), "platform": platform.platform(),
                "packages": versions, "documents": len(docs), "queries": len(queries),
                "started_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                "budget_tokenizer": counter.name, "chunk_size_unit": "lexical source tokens",
                "context_serialization": "Source text joined with two newlines; no titles, prompts or generation",
                "timing_note": "CPU wall time; exact search; no generation; model load separate. Repeated retrieval only.",
                "model_revisions": {}}
    source_files = sorted(Path(__file__).parent.glob("*.py"))
    manifest["source_sha256"] = hashlib.sha256(b"".join(p.name.encode() + p.read_bytes() for p in source_files)).hexdigest()
    if resume_from:
        manifest["resumed_from"] = str(resume_from.resolve())
        manifest["previous_source_sha256"] = previous.get("source_sha256")
        manifest["resume_note"] = "Cached source chunks and completed vector indexes reused. Retrieval and traces recomputed. Cached chunking/embedding times retain their original measurements; query/search times measured again."
    manifest_path = output / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    segmentation_encoder = None
    cached_chunks = resume_from and all((resume_from / f"chunks-{c['id']}.json").exists() for c in config["chunkers"])
    if not cached_chunks and any(c["strategy"] == "semantic" for c in config["chunkers"]):
        segmentation_encoder = make_encoder(config.get("segmentation_embedding", {"name": "tfidf"}), docs,
                                             str(base_dir / ".cache" / "models"))
    chunk_sets = []
    for c in config["chunkers"]:
        start = time.perf_counter()
        if cached_chunks:
            chunks = [Chunk(**x) for x in json.loads((resume_from / f"chunks-{c['id']}.json").read_text(encoding="utf-8"))]
            for chunk in chunks:
                if docs[chunk.doc_id][chunk.start:chunk.end] != chunk.text:
                    raise ValueError("Cached chunk source mismatch")
        else:
            chunks = chunk_documents(docs, c["strategy"], c["size"], c.get("overlap", 0),
                                     segmentation_encoder, c.get("threshold", .5))
        if not chunks:
            raise ValueError("No indexable chunks")
        old = next((r for r in previous_summaries if r["chunker"] == c["id"]), None)
        chunk_seconds = float(old["chunking_seconds"]) if cached_chunks and old else time.perf_counter() - start
        chunk_sets.append((c, chunks, chunk_seconds))
        (output / f"chunks-{c['id']}.json").write_text(json.dumps([asdict(x) for x in chunks]), encoding="utf-8")
    rows, summaries, traces = [], [], []
    protocols = [("top_k", k) for k in config["top_k"]]
    protocols += [(p, b) for p in ("budget_prefix", "budget_whole") for b in config["budgets"]]
    for spec in config["embeddings"]:
        print(f"Loading embedding: {spec['name']}", flush=True)
        start = time.perf_counter()
        encoder = make_encoder(spec, docs, str(base_dir / ".cache" / "models"))
        model_load_seconds = time.perf_counter() - start
        if hasattr(encoder, "model"):
            revision = getattr(encoder.model[0].auto_model.config, "_commit_hash", None)
            manifest["model_revisions"][spec["name"]] = revision
            encoder.model.encode(["warm up"], normalize_embeddings=True, show_progress_bar=False, prompt="")
        for c, chunks, chunk_seconds in chunk_sets:
            print(f"  {c['id']}: {len(chunks)} chunks", flush=True)
            # Save the actual index representation for size measurement and audit.
            index_name = hashlib.sha256((spec["name"] + c["id"]).encode()).hexdigest()[:12]
            index_path = output / f"index-{index_name}.json"
            old = next((r for r in previous_summaries if r["model"] == spec["name"] and r["chunker"] == c["id"]), None)
            old_index = resume_from / index_path.name if resume_from else None
            if old and old_index.exists():
                cached_vectors = json.loads(old_index.read_text(encoding="utf-8"))
                if hasattr(encoder, "model"):
                    import numpy as np
                    vectors = np.asarray(cached_vectors, dtype=np.float32)
                else:
                    vectors = cached_vectors
                if len(vectors) != len(chunks):
                    raise ValueError("Cached vector/chunk count mismatch")
                embedding_seconds = float(old["embedding_seconds"])
                print("    reusing completed vector index", flush=True)
            else:
                start = time.perf_counter()
                vectors = encoder.encode_documents([x.text for x in chunks])
                embedding_seconds = time.perf_counter() - start
            serial_vectors = vectors.tolist() if hasattr(vectors, "tolist") else vectors
            index_path.write_text(json.dumps(serial_vectors, separators=(",", ":")), encoding="utf-8")
            group_rows = []
            for query_number, query in enumerate(queries, 1):
                if query_number % 50 == 0:
                    print(f"    query {query_number}/{len(queries)}", flush=True)
                rankings, timings, qtimings = None, [], []
                for _ in range(config.get("timing_repeats", 3)):
                    start = time.perf_counter()
                    qvector = encoder.encode_queries([query["text"]])[0]
                    encoded = time.perf_counter()
                    rankings = rank(chunks, vectors, qvector, encoder)
                    finished = time.perf_counter()
                    qtimings.append((encoded - start) * 1000)
                    timings.append((finished - encoded) * 1000)
                for policy, limit in protocols:
                    start = time.perf_counter()
                    selected = select(rankings, policy, limit, counter)
                    selection_ms = (time.perf_counter() - start) * 1000
                    metrics = evaluate(selected, query, positions, counter)
                    if policy != "top_k" and metrics["context_tokens"] > limit:
                        raise AssertionError("Context budget exceeded")
                    row = {"model": spec["name"], "chunker": c["id"], "policy": policy, "limit": limit,
                           "query_id": query["id"], "query_type": query.get("type", "unspecified"),
                           "cluster": query["evidence"][0][0]["doc_id"], **metrics,
                           "budget_utilization": metrics["context_tokens"] / limit if policy != "top_k" else None,
                           "query_embedding_ms": statistics.median(qtimings),
                           "search_ms": statistics.median(timings), "selection_ms": selection_ms}
                    rows.append(row)
                    group_rows.append(row)
                    if config.get("save_traces", True):
                        traces.append({"model": spec["name"], "chunker": c["id"], "query_id": query["id"],
                                       "policy": policy, "limit": limit,
                                       "selected": [{"id": x.id, "doc_id": x.doc_id, "start": x.start,
                                                     "end": x.end} for x in selected]})
            for policy, limit in protocols:
                subset = [r for r in group_rows if r["policy"] == policy and r["limit"] == limit]
                summary = {"model": spec["name"], "chunker": c["id"], "policy": policy, "limit": limit,
                           "queries": len(subset), "index_chunks": len(chunks),
                           "model_load_seconds": model_load_seconds, "chunking_seconds": chunk_seconds,
                           "embedding_seconds": embedding_seconds, "serialized_index_bytes": index_path.stat().st_size}
                for metric in list(metrics) + ["query_embedding_ms", "search_ms", "selection_ms"]:
                    summary[metric] = statistics.mean(r[metric] for r in subset)
                summaries.append(summary)
            write_csv(output / "per_query.csv", rows)
            write_csv(output / "summary.csv", summaries)
    contrasts = []
    # Matched contrasts within a protocol: changes in these differences across
    # top-k and budget protocols are the core research result.
    for spec in config["embeddings"]:
        for a, b in itertools.combinations(config["chunkers"], 2):
            for policy, limit in protocols:
                ra = [r for r in rows if r["model"] == spec["name"] and r["chunker"] == a["id"]
                      and r["policy"] == policy and r["limit"] == limit]
                rb = [r for r in rows if r["model"] == spec["name"] and r["chunker"] == b["id"]
                      and r["policy"] == policy and r["limit"] == limit]
                contrasts.append({"model": spec["name"], "chunker_a": a["id"], "chunker_b": b["id"],
                                  "policy": policy, "limit": limit,
                                  **paired_cluster_ci(ra, rb, seed, config.get("bootstrap_samples", 1000))})
    write_csv(output / "paired_contrasts.csv", contrasts)
    interactions = []
    primary_k = config.get("primary_top_k", 3)
    primary_budget = config.get("primary_budget", 256)
    if primary_k in config["top_k"] and primary_budget in config["budgets"]:
        lookup = {(r["model"], r["chunker"], r["policy"], r["limit"], r["query_id"]): r for r in rows}
        for spec in config["embeddings"]:
            for a, b in itertools.combinations(config["chunkers"], 2):
                changes = []
                for q in queries:
                    def get(c, p, limit):
                        return lookup[(spec["name"], c, p, limit, q["id"])]
                    ba, bb = get(a["id"], "budget_prefix", primary_budget), get(b["id"], "budget_prefix", primary_budget)
                    ta, tb = get(a["id"], "top_k", primary_k), get(b["id"], "top_k", primary_k)
                    changes.append({"query_id": q["id"], "cluster": ba["cluster"],
                                    "evidence_recall": (ba["evidence_recall"] - bb["evidence_recall"])
                                                       - (ta["evidence_recall"] - tb["evidence_recall"])})
                zeros = [{**r, "evidence_recall": 0.0} for r in changes]
                interactions.append({"model": spec["name"], "chunker_a": a["id"], "chunker_b": b["id"],
                                     "top_k": primary_k, "budget": primary_budget,
                                     "definition": "(A-B under budget_prefix) - (A-B under top_k)",
                                     **paired_cluster_ci(changes, zeros, seed, config.get("bootstrap_samples", 1000))})
    write_csv(output / "protocol_effects.csv", interactions)
    (output / "traces.json").write_text(json.dumps(traces), encoding="utf-8")
    manifest["status"] = "complete"
    manifest["finished_utc"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    from .report import build_report
    build_report(output)
    return output
