"""Dependency-free lexical baseline and optional real neural embeddings."""
from collections import Counter
import math
import re


class Tfidf:
    name = "tfidf"

    def fit(self, documents):
        # Fit once on source documents, never queries or chunk-dependent corpora.
        df = Counter()
        for text in documents:
            df.update(set(self.words(text)))
        self.idf = {w: math.log((1 + len(documents)) / (1 + n)) + 1 for w, n in df.items()}

    @staticmethod
    def words(text):
        return re.findall(r"\w+", text.lower())

    def encode_documents(self, texts):
        result = []
        for text in texts:
            counts = Counter(self.words(text))
            vector = {w: (1 + math.log(n)) * self.idf[w] for w, n in counts.items() if w in self.idf}
            norm = math.sqrt(sum(v * v for v in vector.values())) or 1
            result.append({w: v / norm for w, v in vector.items()})
        return result

    encode_queries = encode_documents

    @staticmethod
    def similarity(a, b):
        return sum(v * b.get(w, 0) for w, v in a.items())


class Neural:
    def __init__(self, spec, cache_folder=None):
        import torch
        torch.set_num_threads(spec.get("cpu_threads", 4))
        from sentence_transformers import SentenceTransformer
        self.name = spec["name"]
        self.query_prefix = spec.get("query_prefix", "")
        self.document_prefix = spec.get("document_prefix", "")
        self.model = SentenceTransformer(self.name, device=spec.get("device", "cpu"),
                                         cache_folder=cache_folder, revision=spec.get("revision"),
                                         trust_remote_code=False)
        self.batch_size = spec.get("batch_size", 32)
        self.truncated = 0
        self.max_observed_tokens = 0

    def _encode(self, texts, prefix):
        texts = [prefix + t for t in texts]
        lengths = [len(self.model.tokenizer(t, truncation=False, add_special_tokens=True)["input_ids"])
                   for t in texts]
        self.truncated += sum(n > self.model.max_seq_length for n in lengths)
        self.max_observed_tokens = max([self.max_observed_tokens] + lengths)
        if self.truncated:
            raise ValueError(f"{self.name}: model input exceeds {self.model.max_seq_length} tokens; "
                             "reduce chunk size. Silent truncation would invalidate the comparison.")
        return self.model.encode(texts, batch_size=self.batch_size, normalize_embeddings=True,
                                 convert_to_numpy=True, show_progress_bar=False, prompt="")

    def encode_documents(self, texts):
        return self._encode(texts, self.document_prefix)

    def encode_queries(self, texts):
        return self._encode(texts, self.query_prefix)

    @staticmethod
    def similarity(a, b):
        return float(a @ b)


def make_encoder(spec, docs, cache_folder=None):
    if spec["name"] == "tfidf":
        encoder = Tfidf()
        encoder.fit(list(docs.values()))
        return encoder
    return Neural(spec, cache_folder)
