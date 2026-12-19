from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path

from agent.tools.shell import run_command


class ShellToolTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temp = tempfile.TemporaryDirectory()
        self.workspace = Path(self.temp.name)

    def tearDown(self) -> None:
        self.temp.cleanup()

    def test_run_command_executes_in_workspace_with_exit_code(self) -> None:
        cmd = f'"{sys.executable}" -c "import os; print(os.getcwd())"'
        result = run_command(self.workspace, cmd, confirm=False)
        self.assertIn("Exit code: 0", result)
        self.assertIn(str(self.workspace.resolve()), result)

    def test_run_command_requires_confirmation_when_enabled(self) -> None:
        with self.assertRaises(PermissionError):
            run_command(
                self.workspace,
                "echo hi",
                confirm=True,
                confirm_fn=lambda _cmd: False,
            )

        result = run_command(
            self.workspace,
            "echo approved",
            confirm=True,
            confirm_fn=lambda _cmd: True,
        )
        self.assertIn("approved", result)

    def test_run_command_blocks_destructive_patterns(self) -> None:
        with self.assertRaises(PermissionError):
            run_command(self.workspace, "rm -rf /", confirm=False)

    def test_run_command_enforces_timeout(self) -> None:
        cmd = f'"{sys.executable}" -c "import time; time.sleep(5)"'
        with self.assertRaises(TimeoutError):
            run_command(self.workspace, cmd, timeout=1, confirm=False)


if __name__ == "__main__":
    unittest.main()
