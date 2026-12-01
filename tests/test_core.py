import json
from pathlib import Path
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from rag_budget.chunking import Chunk, chunk_documents
from rag_budget.data import import_squad, load_dataset
from rag_budget.embeddings import Tfidf
from rag_budget.metrics import evaluate, token_ids, paired_cluster_ci, covered_tokens
from rag_budget.retrieval import select
from rag_budget.text import Counter, units
from rag_budget.experiment import run


class RetrievalTests(unittest.TestCase):
    def test_budget_clips_without_skipping_high_rank(self):
        a = Chunk("a", "d", 0, 13, "one two three")
        b = Chunk("b", "d", 14, 22, "four six")
        result = select([(1, a), (.5, b)], "budget_prefix", 2, Counter())
        self.assertEqual([c.text for c in result], ["one two"])
        self.assertEqual(result[0].end, 7)

    def test_whole_chunk_can_underfill(self):
        ranked = [(1, Chunk("a", "d", 0, 13, "one two three")),
                  (.5, Chunk("b", "d", 14, 18, "four"))]
        self.assertEqual(select(ranked, "budget_whole", 2, Counter()), [])

    def test_large_chunks_have_no_advantage_from_duplicate_evidence(self):
        text = "alpha beta gamma delta"
        docs = {"d": text}
        query = {"evidence": [[{"doc_id": "d", "start": 6, "end": 10}]]}
        chunk = Chunk("a", "d", 0, len(text), text)
        metrics = evaluate([chunk, chunk], query, token_ids(docs), Counter())
        self.assertEqual(metrics["evidence_recall"], 1)
        self.assertEqual(metrics["context_tokens"], 8)
        self.assertEqual(metrics["evidence_precision"], .25)
        self.assertEqual(metrics["duplicate_fraction"], .5)

    def test_partial_chunk_does_not_recover_removed_evidence(self):
        text = "alpha beta gamma delta"
        query = {"evidence": [[{"doc_id": "d", "start": 11, "end": 16}]]}
        selected = select([(1, Chunk("a", "d", 0, len(text), text))], "budget_prefix", 2, Counter())
        self.assertEqual(evaluate(selected, query, token_ids({"d": text}), Counter())["evidence_recall"], 0)

    def test_alternative_groups_cannot_be_mixed(self):
        text = "a b c d"
        query = {"evidence": [[{"doc_id": "d", "start": 0, "end": 3}],
                               [{"doc_id": "d", "start": 4, "end": 7}]]}
        chunks = [Chunk("a", "d", 0, 1, "a"), Chunk("b", "d", 4, 5, "c")]
        m = evaluate(chunks, query, token_ids({"d": text}), Counter())
        self.assertEqual(m["evidence_recall"], .5)
        self.assertEqual(m["evidence_full"], 0)

    def test_evidence_cutting_word_uses_containing_source_token(self):
        text = "year 1900"
        query = {"evidence": [[{"doc_id": "d", "start": 5, "end": 7}]]}
        chunk = Chunk("a", "d", 0, len(text), text)
        self.assertEqual(evaluate([chunk], query, token_ids({"d": text}), Counter())["evidence_recall"], 1)

    def test_all_budget_values_enforced(self):
        text = "Unicode café — evidence, repeated. " * 5
        chunks = chunk_documents({"d": text}, "fixed", 10, 3)
        for budget in range(1, 60):
            for policy in ("budget_prefix", "budget_whole"):
                selected = select([(1, c) for c in chunks], policy, budget, Counter())
                self.assertLessEqual(Counter().context([c.text for c in selected]), budget)


class ChunkTests(unittest.TestCase):
    def test_source_lookup_matches_naive_for_all_character_spans(self):
        text = "alpha café, beta."
        positions = token_ids({"d": text})
        for a in range(len(text)):
            for b in range(a + 1, len(text) + 1):
                for evidence in (True, False):
                    expected = {("d", i) for i, (s, e) in enumerate(positions["d"])
                                if ((s < b and e > a) if evidence else (s >= a and e <= b))}
                    self.assertEqual(covered_tokens([{"doc_id": "d", "start": a, "end": b}], positions, evidence), expected)

    def test_all_chunkers_cover_source_and_preserve_offsets(self):
        text = "Alpha beta gamma.\n\nDelta epsilon! " * 8
        encoder = Tfidf()
        encoder.fit([text])
        for strategy in ("fixed", "sentence", "semantic"):
            for overlap in (0, 2):
                chunks = chunk_documents({"d": text}, strategy, 8, overlap, encoder)
                covered = set()
                for chunk in chunks:
                    self.assertEqual(text[chunk.start:chunk.end], chunk.text)
                    self.assertLessEqual(len(units(chunk.text)), 8)
                    covered.update(i for i, (a, b) in enumerate(units(text)) if a >= chunk.start and b <= chunk.end)
                self.assertEqual(covered, set(range(len(units(text)))))

    def test_invalid_overlap(self):
        with self.assertRaises(ValueError):
            chunk_documents({"d": "a b"}, "fixed", 2, 2)

    def test_paired_cluster_interval(self):
        a = [{"query_id": str(i), "cluster": str(i // 2), "evidence_recall": .8} for i in range(8)]
        b = [{**r, "evidence_recall": .3} for r in a]
        result = paired_cluster_ci(a, b, samples=100)
        self.assertAlmostEqual(result["mean_delta"], .5)
        self.assertAlmostEqual(result["ci_low"], .5)
        self.assertEqual(result["clusters"], 4)


class DataTests(unittest.TestCase):
    def test_squad_article_offsets_and_alternatives(self):
        raw = {"data": [{"title": "test", "paragraphs": [
            {"context": "First paragraph.", "qas": []},
            {"context": "A blue sky.", "qas": [{"id": "q", "question": "What color?", "answers": [
                {"answer_start": 2, "text": "blue"}, {"answer_start": 2, "text": "blue"}]}]}]}]}
        with tempfile.TemporaryDirectory() as temp:
            source, target = Path(temp) / "squad.json", Path(temp) / "out.json"
            source.write_text(json.dumps(raw), encoding="utf-8")
            import_squad(source, target, 1, 1)
            data, docs, _ = load_dataset(target)
            span = data["queries"][0]["evidence"][0][0]
            self.assertEqual(docs[span["doc_id"]][span["start"]:span["end"]], "blue")
            self.assertEqual(len(data["queries"][0]["evidence"]), 1)

    def test_end_to_end_demo_exports(self):
        root = Path(__file__).resolve().parents[1]
        config = json.loads((root / "configs/demo.json").read_text(encoding="utf-8"))
        config["bootstrap_samples"] = 50
        with tempfile.TemporaryDirectory() as temp:
            out = run(config, root, Path(temp) / "run")
            self.assertIn("Demonstration run", (out / "report.html").read_text(encoding="utf-8"))
            manifest = json.loads((out / "manifest.json").read_text(encoding="utf-8"))
            self.assertEqual(manifest["status"], "complete")
            self.assertTrue((out / "paired_contrasts.csv").exists())
            resumed = run(config, root, Path(temp) / "resumed", out)
            import csv
            def quality_rows(path):
                with (path / "per_query.csv").open(encoding="utf-8", newline="") as f:
                    return [(r["query_id"], r["chunker"], r["policy"], r["limit"], r["evidence_recall"], r["context_tokens"]) for r in csv.DictReader(f)]
            self.assertEqual(quality_rows(out), quality_rows(resumed))
            with self.assertRaises(ValueError):
                run(config, root, out)


if __name__ == "__main__":
    unittest.main()
