from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from soku_ppo.checkpoint_paths import require_checkpoint_file


class CheckpointPathTests(unittest.TestCase):
    def test_existing_file_keeps_exact_target(self):
        with tempfile.TemporaryDirectory(prefix="soku-checkpoint-path-") as directory:
            path = Path(directory) / "last.pt"
            path.touch()
            self.assertEqual(require_checkpoint_file(path), path)

    def test_missing_t_suggests_existing_file_but_does_not_switch(self):
        with tempfile.TemporaryDirectory(prefix="soku-checkpoint-path-") as directory:
            correct = Path(directory) / "last.pt"
            correct.touch()
            with self.assertRaises(FileNotFoundError) as caught:
                require_checkpoint_file(correct.with_suffix(".p"))
            self.assertIn("少了 t", str(caught.exception))
            self.assertIn(correct.as_posix(), str(caught.exception))

    def test_existing_nonstandard_extension_is_not_rewritten(self):
        with tempfile.TemporaryDirectory(prefix="soku-checkpoint-path-") as directory:
            path = Path(directory) / "custom.p"
            path.touch()
            self.assertEqual(require_checkpoint_file(path), path)

    def test_missing_file_and_directory_are_clear_errors(self):
        with tempfile.TemporaryDirectory(prefix="soku-checkpoint-path-") as directory:
            missing = Path(directory) / "missing.pt"
            with self.assertRaises(FileNotFoundError):
                require_checkpoint_file(missing)
            self.assertFalse(missing.exists())
            with self.assertRaises(IsADirectoryError):
                require_checkpoint_file(directory)


if __name__ == "__main__":
    unittest.main()
