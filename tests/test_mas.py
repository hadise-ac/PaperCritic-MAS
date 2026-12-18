from __future__ import annotations

import os
import sys
import tempfile
import unittest
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from src.graph import PAPER_CRITIC_GRAPH, route_after_critic
from src.tools import index_paper_text


class TestMAS(unittest.TestCase):
    def test_routing(self):
        self.assertEqual(route_after_critic({"critic_decision": "REVISE_RESEARCH", "iteration": 1, "max_iterations": 2}), "researcher")
        self.assertEqual(route_after_critic({"critic_decision": "REVISE_RESEARCH", "iteration": 2, "max_iterations": 2}), "defender")

    def test_loop_on_weak_paper(self):
        with tempfile.TemporaryDirectory() as td:
            os.environ["SQLITE_DB_PATH"] = os.path.join(td, "t.db")
            txt = "Title: Weak Paper\nAbstract: 99.8% accuracy on 45 images with no baseline comparison."
            doc_id, chunks = index_paper_text(txt, use_vectorstore=False)
            res = PAPER_CRITIC_GRAPH.invoke({
                "raw_text": txt, "doc_id": doc_id, "source_name": "weak",
                "chunk_count": chunks, "llm_provider": "mock", "llm_model": "mock-v2",
                "language": "fa", "iteration": 0, "max_iterations": 2,
                "related_papers": [], "critique_history": [], "events": [],
            })
            self.assertEqual(res["iteration"], 2)
            self.assertTrue(os.path.exists(res["saved_file_path"]))


if __name__ == "__main__":
    unittest.main()
