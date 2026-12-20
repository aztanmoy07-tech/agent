from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from agent.tools.office import (
    append_spreadsheet_rows,
    append_word_doc,
    create_presentation,
    read_document,
    read_spreadsheet,
    write_spreadsheet,
    write_word_doc,
)


class OfficeToolsTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temp = tempfile.TemporaryDirectory()
        self.workspace = Path(self.temp.name)

    def tearDown(self) -> None:
        self.temp.cleanup()

    def test_excel_write_append_and_read(self) -> None:
        msg = write_spreadsheet(
            self.workspace,
            "reports/budget.xlsx",
            headers=["Item", "Cost"],
            rows=[["Hosting", 100], ["Domain", 15]],
            sheet_name="Budget",
        )
        self.assertIn("Budget", msg)

        append_msg = append_spreadsheet_rows(
            self.workspace,
            "reports/budget.xlsx",
            rows=[["Total", "=SUM(B2:B3)"]],
            sheet_name="Budget",
        )
        self.assertIn("Appended 1 row", append_msg)

        out = read_spreadsheet(self.workspace, "reports/budget.xlsx")
        self.assertIn("Item | Cost", out)
        self.assertIn("Hosting | 100", out)
        self.assertIn("=SUM(B2:B3)", out)

    def test_csv_write_append_and_read(self) -> None:
        write_spreadsheet(
            self.workspace,
            "data.csv",
            headers=["Name", "Score"],
            rows=[["Alice", 95]],
        )
        append_spreadsheet_rows(self.workspace, "data.csv", rows=[["Bob", 88]])
        out = read_spreadsheet(self.workspace, "data.csv")
        self.assertIn("Alice | 95", out)
        self.assertIn("Bob | 88", out)

    def test_word_write_append_and_read(self) -> None:
        write_word_doc(
            self.workspace,
            "docs/summary.docx",
            title="Project Summary",
            paragraphs=["First paragraph."],
            bullets=["Point A", "Point B"],
        )
        append_word_doc(
            self.workspace,
            "docs/summary.docx",
            heading="Next Steps",
            paragraphs=["Ship milestone."],
        )
        out = read_document(self.workspace, "docs/summary.docx")
        self.assertIn("Project Summary", out)
        self.assertIn("First paragraph.", out)
        self.assertIn("Point A", out)
        self.assertIn("Next Steps", out)
        self.assertIn("Ship milestone.", out)

    def test_presentation_create_and_read(self) -> None:
        msg = create_presentation(
            self.workspace,
            "slides/deck.pptx",
            title="Universal AI Agent",
            subtitle="Local GPU Edition",
            slides=[
                {"title": "Capabilities", "bullets": ["Coding", "Spreadsheets", "Docs"]},
            ],
        )
        self.assertIn("2 total slide(s)", msg)
        out = read_document(self.workspace, "slides/deck.pptx")
        self.assertIn("Universal AI Agent", out)
        self.assertIn("Capabilities", out)
        self.assertIn("Spreadsheets", out)

    def test_office_tools_block_traversal_and_secrets(self) -> None:
        with self.assertRaises(PermissionError):
            write_spreadsheet(self.workspace, "../escape.xlsx", ["A"], [[1]])
        with self.assertRaises(PermissionError):
            write_word_doc(self.workspace, "secret.docx", "T", ["hidden"])


if __name__ == "__main__":
    unittest.main()
