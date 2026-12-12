import unittest

from ragstudio.chunker import chunk_text


class ChunkerTests(unittest.TestCase):
    def test_line_ranges_overlap_and_sections(self) -> None:
        text = "# Intro\n" + "\n".join(f"Line {i}: sample technical documentation content here." for i in range(1, 16))
        text += "\n## Deployment\nDeploy on localhost port 8765."
        chunks = chunk_text(text, max_chars=240, overlap_lines=2)
        self.assertGreaterEqual(len(chunks), 3)
        self.assertEqual(chunks[0].start_line, 1)
        self.assertEqual(chunks[0].section, "Intro")
        self.assertEqual(chunks[-1].section, "Deployment")

    def test_empty_input(self) -> None:
        self.assertEqual(chunk_text("   \n\n  "), [])


if __name__ == "__main__":
    unittest.main()
