import unittest

from ragstudio.chunker import chunk_text


class ChunkerTests(unittest.TestCase):
    def test_line_ranges_and_overlap(self) -> None:
        text = "\n".join(f"Line {i}: sample technical documentation content here." for i in range(1, 21))
        chunks = chunk_text(text, max_chars=220, overlap_lines=2)
        self.assertGreaterEqual(len(chunks), 3)
        self.assertEqual(chunks[0].start_line, 1)
        self.assertLessEqual(chunks[1].start_line, chunks[0].end_line)

    def test_empty_input(self) -> None:
        self.assertEqual(chunk_text("   \n\n  "), [])


if __name__ == "__main__":
    unittest.main()
