import tempfile
import unittest
from pathlib import Path

from peak import DIRECTIONS, PAGES, SIZES, read_samples


class Samples(unittest.TestCase):
    def test_sweep(self):
        lines = [
            f"{d},{m << 20},{p},{i},1000,2\n"
            for d in DIRECTIONS for p in PAGES for m in SIZES for i in range(5)
        ]
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "samples"
            path.write_text("device initialization\n" + "".join(lines))
            self.assertEqual(len(read_samples(path, 2)), 60)
            with self.assertRaises(ValueError):
                read_samples(path, 4)
            for invalid in (lines[:-1], lines + lines[:1], [lines[0].replace("1000,", "0,")] + lines[1:]):
                path.write_text("".join(invalid))
                with self.assertRaises(ValueError):
                    read_samples(path, 2)


if __name__ == "__main__":
    unittest.main()
