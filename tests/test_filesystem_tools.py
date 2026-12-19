from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from agent.tools.filesystem import (
    edit_file,
    list_dir,
    read_file,
    search_files,
    write_file,
)


class FileSystemToolTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temp = tempfile.TemporaryDirectory()
        self.workspace = Path(self.temp.name)
        (self.workspace / "hello.txt").write_text("hello", encoding="utf-8")
        (self.workspace / ".env").write_text(
            "EXAMPLE=not-a-real-secret",
            encoding="utf-8",
        )

    def tearDown(self) -> None:
        self.temp.cleanup()

    def test_read_file_inside_workspace(self) -> None:
        self.assertEqual(read_file(self.workspace, "hello.txt"), "hello")

    def test_secret_file_is_blocked_by_default(self) -> None:
        with self.assertRaises(PermissionError):
            read_file(self.workspace, ".env")

    def test_secret_file_requires_explicit_config_allowance(self) -> None:
        self.assertEqual(
            read_file(self.workspace, ".env", allow_secrets=True),
            "EXAMPLE=not-a-real-secret",
        )

    def test_list_dir_hides_secret_files(self) -> None:
        result = list_dir(self.workspace, ".")
        self.assertIn("hello.txt", result)
        self.assertNotIn(".env", result)

    def test_parent_traversal_is_rejected(self) -> None:
        with self.assertRaises(PermissionError):
            read_file(self.workspace, "../outside.txt")

    def test_symlink_escape_is_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as outside_temp:
            outside = Path(outside_temp) / "outside.txt"
            outside.write_text("outside", encoding="utf-8")
            link = self.workspace / "escape.txt"

            try:
                link.symlink_to(outside)
            except (OSError, NotImplementedError):
                self.skipTest(
                    "Creating symlinks is unavailable in this Windows setup."
                )

            with self.assertRaises(PermissionError):
                read_file(self.workspace, "escape.txt")

    def test_write_file_creates_nested_file_and_blocks_secrets(self) -> None:
        msg = write_file(self.workspace, "sub/new.txt", "alpha\nbeta\n")
        self.assertIn("Wrote", msg)
        self.assertEqual(read_file(self.workspace, "sub/new.txt"), "alpha\nbeta\n")

        with self.assertRaises(PermissionError):
            write_file(self.workspace, ".env", "SECRET=1")

    def test_edit_file_replaces_unique_snippet_and_rejects_ambiguous(self) -> None:
        write_file(self.workspace, "code.py", "x = 1\ny = 2\n")
        msg = edit_file(self.workspace, "code.py", "y = 2", "y = 42")
        self.assertIn("1 replacement", msg)
        self.assertEqual(read_file(self.workspace, "code.py"), "x = 1\ny = 42\n")

        write_file(self.workspace, "dup.py", "val = 1\nval = 1\n")
        with self.assertRaises(ValueError):
            edit_file(self.workspace, "dup.py", "val = 1", "val = 2")

        with self.assertRaises(ValueError):
            edit_file(self.workspace, "code.py", "missing", "new")

    def test_search_files_finds_matches_and_skips_secrets(self) -> None:
        write_file(self.workspace, "src/app.py", "def greet():\n    return 'hello'\n")
        result = search_files(self.workspace, "hello")
        self.assertIn("hello.txt:1: hello", result)
        self.assertIn("src/app.py:2: return 'hello'", result)

        secret_search = search_files(self.workspace, "not-a-real-secret")
        self.assertIn("No matches found", secret_search)

    def test_read_file_supports_line_ranges(self) -> None:
        write_file(self.workspace, "lines.txt", "L1\nL2\nL3\nL4\nL5\n")
        part = read_file(self.workspace, "lines.txt", start_line=2, end_line=4)
        self.assertIn("[Lines 2-4 of 5]", part)
        self.assertIn("L2\nL3\nL4", part)
        self.assertNotIn("L1", part)
        self.assertNotIn("L5", part)

        with self.assertRaises(ValueError):
            read_file(self.workspace, "lines.txt", start_line=4, end_line=2)


if __name__ == "__main__":
    unittest.main()
