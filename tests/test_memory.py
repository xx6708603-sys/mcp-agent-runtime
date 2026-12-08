import unittest

from mcp_agent_runtime import LongTermMemory, ShortTermMemory


class ShortTermMemoryTest(unittest.TestCase):
    def test_no_compression_below_threshold(self):
        mem = ShortTermMemory(max_messages=10, keep_recent=3)
        for i in range(5):
            mem.add("user", f"m{i}")
        self.assertEqual(len(mem), 5)
        self.assertEqual(mem.compressions, 0)

    def test_compression_keeps_recent_and_adds_summary(self):
        mem = ShortTermMemory(max_messages=5, keep_recent=2)
        for i in range(6):
            mem.add("user", f"message-{i}")
        self.assertEqual(mem.compressions, 1)
        self.assertEqual(len(mem), 3)  # summary + 2 recent
        self.assertEqual(mem.messages[0]["role"], "summary")
        self.assertEqual([m["content"] for m in mem.messages[1:]],
                         ["message-4", "message-5"])

    def test_custom_summarizer_is_used(self):
        mem = ShortTermMemory(max_messages=3, keep_recent=1,
                              summarizer=lambda msgs: f"SUM[{len(msgs)}]")
        for i in range(4):
            mem.add("user", f"m{i}")
        self.assertEqual(mem.messages[0]["content"], "SUM[3]")

    def test_to_dict_round_trip(self):
        mem = ShortTermMemory(max_messages=5, keep_recent=2)
        for i in range(6):
            mem.add("user", f"m{i}")
        restored = ShortTermMemory.from_dict(mem.to_dict())
        self.assertEqual(restored.messages, mem.messages)
        self.assertEqual(restored.compressions, mem.compressions)


class LongTermMemoryTest(unittest.TestCase):
    def make_memory(self) -> LongTermMemory:
        mem = LongTermMemory()
        mem.store("python", "Python is a programming language for automation scripts")
        mem.store("cooking", "Cooking rice requires water and patience")
        mem.store("python-web", "Python web frameworks build programming APIs")
        return mem

    def test_similarity_ranking(self):
        hits = self.make_memory().retrieve("python programming", top_k=3)
        self.assertEqual(hits[0]["key"], "python")
        self.assertNotIn("cooking", [h["key"] for h in hits])
        self.assertGreater(hits[0]["score"], hits[-1]["score"])

    def test_top_k_limits_results(self):
        hits = self.make_memory().retrieve("python", top_k=1)
        self.assertEqual(len(hits), 1)

    def test_unrelated_query_returns_nothing(self):
        self.assertEqual(self.make_memory().retrieve("zzzqqq"), [])

    def test_get_and_delete(self):
        mem = self.make_memory()
        self.assertIn("rice", mem.get("cooking")["value"])
        self.assertTrue(mem.delete("cooking"))
        self.assertIsNone(mem.get("cooking"))

    def test_to_dict_round_trip_preserves_ranking(self):
        mem = self.make_memory()
        restored = LongTermMemory.from_dict(mem.to_dict())
        self.assertEqual([h["key"] for h in restored.retrieve("python programming")],
                         [h["key"] for h in mem.retrieve("python programming")])


if __name__ == "__main__":
    unittest.main()
