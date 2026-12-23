import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from python.gen.generate import generate, generate_reduction


class GeneratorTests(unittest.TestCase):
    def test_seeded_generators_are_reproducible(self):
        for family in ("feasible", "random", "cycle"):
            first = generate(family, 6, 0.4, 1, 5, 19)
            second = generate(family, 6, 0.4, 1, 5, 19)
            self.assertEqual(first, second)

    def test_reduction_generator_writes_dat_and_opb(self):
        with tempfile.TemporaryDirectory() as directory:
            instance = Path(directory) / "nested" / "clique.dat"
            generate_reduction(instance, "k-clique", 4, 0.5, 3, True, None)
            self.assertIn("param : E : c I :=", instance.read_text(encoding="utf-8"))
            self.assertTrue(instance.with_suffix(".opb").is_file())


if __name__ == "__main__":
    unittest.main()
