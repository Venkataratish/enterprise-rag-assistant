import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parents[1] / "src"))

from rag_assistant.core import (  # noqa: E402
    TfidfIndex,
    answer_question,
    chunk_text,
    evaluate_recall_at_k,
    load_documents,
)


class RagAssistantTests(unittest.TestCase):
    def setUp(self) -> None:
        self.root = Path(__file__).parents[1]
        self.index = TfidfIndex(load_documents(self.root / "data" / "sample"))

    def test_chunking_uses_overlap(self) -> None:
        chunks = chunk_text("doc.md", "one two three four five", max_words=3, overlap=1)
        self.assertEqual([chunk.text for chunk in chunks], ["one two three", "three four five"])

    def test_retrieval_finds_password_source(self) -> None:
        results = self.index.search("locked account password reset", top_k=2)
        self.assertTrue(results)
        self.assertEqual(results[0].chunk.source, "it-support.md")

    def test_answer_includes_citation(self) -> None:
        answer = answer_question(self.index, "How do I request paid time off?")
        self.assertFalse(answer.abstained)
        self.assertTrue(answer.citations)

    def test_answer_abstains_for_unknown_topic(self) -> None:
        answer = answer_question(self.index, "What is the stock price tomorrow?")
        self.assertTrue(answer.abstained)

    def test_recall_evaluation(self) -> None:
        result = evaluate_recall_at_k(
            self.index, self.root / "data" / "eval.jsonl", top_k=2
        )
        self.assertEqual(result["questions"], 4)
        self.assertEqual(result["recall_at_k"], 1.0)


if __name__ == "__main__":
    unittest.main()
