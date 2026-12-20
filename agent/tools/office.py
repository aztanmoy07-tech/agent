from __future__ import annotations

import csv
from pathlib import Path
from typing import Any

from agent.safety import ensure_not_sensitive, resolve_in_workspace


MAX_OFFICE_CHARS = 12_000
MAX_SPREADSHEET_ROWS = 100


def _truncate(text: str, limit: int = MAX_OFFICE_CHARS) -> str:
    if len(text) > limit:
        return text[:limit] + "\n\n[Output truncated by agent.]"
    return text


def _format_table(rows: list[list[Any]]) -> str:
    return "\n".join(" | ".join("" if cell is None else str(cell) for cell in row) for row in rows)


def read_spreadsheet(
    workspace: Path,
    path: str,
    sheet_name: str | None = None,
    max_rows: int = 50,
    allow_secrets: bool = False,
) -> str:
    """Read rows from an Excel (.xlsx) or CSV (.csv) spreadsheet inside the workspace."""
    target = resolve_in_workspace(workspace, path)
    ensure_not_sensitive(target, allow_secrets)
    if not target.is_file():
        raise FileNotFoundError("The requested spreadsheet file was not found.")

    row_limit = max(1, min(int(max_rows), MAX_SPREADSHEET_ROWS))
    suffix = target.suffix.casefold()

    if suffix == ".csv":
        rows: list[list[str]] = []
        with target.open("r", encoding="utf-8", errors="replace", newline="") as handle:
            reader = csv.reader(handle)
            for idx, row in enumerate(reader):
                if idx >= row_limit:
                    break
                rows.append(row)
        if not rows:
            return f"CSV file '{path}' is empty."
        return _truncate(f"CSV: {path} (showing up to {row_limit} rows)\n" + _format_table(rows))

    if suffix in {".xlsx", ".xlsm"}:
        from openpyxl import load_workbook

        wb = load_workbook(filename=str(target), data_only=False, read_only=True)
        try:
            sheet_names = list(wb.sheetnames)
            selected = sheet_name or sheet_names[0]
            if selected not in sheet_names:
                raise ValueError(f"Sheet '{selected}' not found. Available: {', '.join(sheet_names)}")
            ws = wb[selected]
            rows = []
            for idx, row in enumerate(ws.iter_rows(values_only=True)):
                if idx >= row_limit:
                    break
                rows.append(list(row))
        finally:
            wb.close()

        header = f"Workbook: {path} | Sheets: {', '.join(sheet_names)} | Active: {selected}"
        if not rows:
            return header + "\n[Empty sheet]"
        return _truncate(header + "\n" + _format_table(rows))

    raise ValueError("Unsupported spreadsheet format. Use .xlsx, .xlsm, or .csv.")


def write_spreadsheet(
    workspace: Path,
    path: str,
    headers: list[Any],
    rows: list[list[Any]],
    sheet_name: str = "Sheet1",
    allow_secrets: bool = False,
) -> str:
    """Create or overwrite an Excel (.xlsx) or CSV (.csv) spreadsheet."""
    target = resolve_in_workspace(workspace, path)
    ensure_not_sensitive(target, allow_secrets)
    if target.exists() and target.is_dir():
        raise IsADirectoryError("The requested path is a directory.")

    suffix = target.suffix.casefold()
    target.parent.mkdir(parents=True, exist_ok=True)

    if suffix == ".csv":
        with target.open("w", encoding="utf-8", newline="") as handle:
            writer = csv.writer(handle)
            if headers:
                writer.writerow(headers)
            for row in rows:
                writer.writerow(row)
        return f"Wrote CSV spreadsheet '{path}' ({len(rows)} data row(s))."

    if suffix == ".xlsx":
        from openpyxl import Workbook
        from openpyxl.styles import Font

        wb = Workbook()
        ws = wb.active
        ws.title = (sheet_name or "Sheet1")[:31]
        if headers:
            ws.append(list(headers))
            for col_idx in range(1, len(headers) + 1):
                ws.cell(row=1, column=col_idx).font = Font(bold=True)
        for row in rows:
            ws.append(list(row))
        wb.save(str(target))
        return f"Wrote Excel spreadsheet '{path}' (sheet '{ws.title}', {len(rows)} data row(s))."

    raise ValueError("Unsupported spreadsheet format for writing. Use .xlsx or .csv.")


def append_spreadsheet_rows(
    workspace: Path,
    path: str,
    rows: list[list[Any]],
    sheet_name: str | None = None,
    allow_secrets: bool = False,
) -> str:
    """Append rows to an existing Excel (.xlsx) or CSV (.csv) spreadsheet."""
    target = resolve_in_workspace(workspace, path)
    ensure_not_sensitive(target, allow_secrets)
    if not target.is_file():
        raise FileNotFoundError("The requested spreadsheet file was not found.")

    suffix = target.suffix.casefold()
    if suffix == ".csv":
        with target.open("a", encoding="utf-8", newline="") as handle:
            writer = csv.writer(handle)
            for row in rows:
                writer.writerow(row)
        return f"Appended {len(rows)} row(s) to CSV '{path}'."

    if suffix == ".xlsx":
        from openpyxl import load_workbook

        wb = load_workbook(filename=str(target))
        selected = sheet_name or wb.sheetnames[0]
        if selected not in wb.sheetnames:
            wb.close()
            raise ValueError(f"Sheet '{selected}' not found. Available: {', '.join(wb.sheetnames)}")
        ws = wb[selected]
        for row in rows:
            ws.append(list(row))
        wb.save(str(target))
        wb.close()
        return f"Appended {len(rows)} row(s) to '{path}' (sheet '{selected}')."

    raise ValueError("Unsupported spreadsheet format. Use .xlsx or .csv.")


def read_document(
    workspace: Path,
    path: str,
    allow_secrets: bool = False,
) -> str:
    """Extract text from a Word (.docx), PDF (.pdf), or PowerPoint (.pptx) document."""
    target = resolve_in_workspace(workspace, path)
    ensure_not_sensitive(target, allow_secrets)
    if not target.is_file():
        raise FileNotFoundError("The requested document file was not found.")

    suffix = target.suffix.casefold()

    if suffix == ".docx":
        from docx import Document

        doc = Document(str(target))
        parts: list[str] = []
        for para in doc.paragraphs:
            if para.text.strip():
                parts.append(para.text)
        for t_idx, table in enumerate(doc.tables, start=1):
            parts.append(f"\n[Table {t_idx}]")
            for row in table.rows:
                parts.append(" | ".join(cell.text.strip() for cell in row.cells))
        if not parts:
            return f"Word document '{path}' is empty."
        return _truncate(f"Word Document: {path}\n\n" + "\n".join(parts))

    if suffix == ".pdf":
        from pypdf import PdfReader

        reader = PdfReader(str(target))
        parts = [f"PDF: {path} ({len(reader.pages)} page(s))"]
        for idx, page in enumerate(reader.pages, start=1):
            text = (page.extract_text() or "").strip()
            if text:
                parts.append(f"\n--- Page {idx} ---\n{text}")
        if len(parts) == 1:
            parts.append("[No extractable text found in PDF]")
        return _truncate("\n".join(parts))

    if suffix == ".pptx":
        from pptx import Presentation

        prs = Presentation(str(target))
        parts = [f"Presentation: {path} ({len(prs.slides)} slide(s))"]
        for idx, slide in enumerate(prs.slides, start=1):
            slide_texts: list[str] = []
            for shape in slide.shapes:
                if shape.has_text_frame:
                    txt = shape.text_frame.text.strip()
                    if txt:
                        slide_texts.append(txt)
            parts.append(f"\n--- Slide {idx} ---\n" + ("\n".join(slide_texts) or "[Empty slide]"))
        return _truncate("\n".join(parts))

    raise ValueError("Unsupported document format. Use .docx, .pdf, or .pptx.")


def write_word_doc(
    workspace: Path,
    path: str,
    title: str,
    paragraphs: list[str],
    bullets: list[str] | None = None,
    allow_secrets: bool = False,
) -> str:
    """Create or overwrite a Word (.docx) document inside the workspace."""
    from docx import Document

    target = resolve_in_workspace(workspace, path)
    ensure_not_sensitive(target, allow_secrets)
    if target.suffix.casefold() != ".docx":
        raise ValueError("Word document path must end with .docx.")
    if target.exists() and target.is_dir():
        raise IsADirectoryError("The requested path is a directory.")

    doc = Document()
    if title.strip():
        doc.add_heading(title.strip(), level=1)
    for para in paragraphs:
        doc.add_paragraph(str(para))
    for item in bullets or []:
        doc.add_paragraph(str(item), style="List Bullet")

    target.parent.mkdir(parents=True, exist_ok=True)
    doc.save(str(target))
    return (
        f"Wrote Word document '{path}' "
        f"({len(paragraphs)} paragraph(s), {len(bullets or [])} bullet(s))."
    )


def append_word_doc(
    workspace: Path,
    path: str,
    paragraphs: list[str],
    heading: str | None = None,
    allow_secrets: bool = False,
) -> str:
    """Append a heading and/or paragraphs to an existing Word (.docx) document."""
    from docx import Document

    target = resolve_in_workspace(workspace, path)
    ensure_not_sensitive(target, allow_secrets)
    if not target.is_file():
        raise FileNotFoundError("The requested Word document was not found.")
    if target.suffix.casefold() != ".docx":
        raise ValueError("Word document path must end with .docx.")

    doc = Document(str(target))
    if heading and heading.strip():
        doc.add_heading(heading.strip(), level=2)
    for para in paragraphs:
        doc.add_paragraph(str(para))
    doc.save(str(target))
    return f"Appended {len(paragraphs)} paragraph(s) to '{path}'."


def create_presentation(
    workspace: Path,
    path: str,
    title: str,
    slides: list[dict[str, Any]],
    subtitle: str = "",
    allow_secrets: bool = False,
) -> str:
    """Create a PowerPoint (.pptx) presentation inside the workspace."""
    from pptx import Presentation

    target = resolve_in_workspace(workspace, path)
    ensure_not_sensitive(target, allow_secrets)
    if target.suffix.casefold() != ".pptx":
        raise ValueError("Presentation path must end with .pptx.")
    if target.exists() and target.is_dir():
        raise IsADirectoryError("The requested path is a directory.")

    prs = Presentation()
    title_slide = prs.slides.add_slide(prs.slide_layouts[0])
    title_slide.shapes.title.text = title
    if subtitle:
        title_slide.placeholders[1].text = subtitle

    for slide_spec in slides:
        s_title = str(slide_spec.get("title", "Slide"))
        bullets = slide_spec.get("bullets") or []
        slide = prs.slides.add_slide(prs.slide_layouts[1])
        slide.shapes.title.text = s_title
        tf = slide.placeholders[1].text_frame
        tf.clear()
        for idx, bullet in enumerate(bullets):
            p = tf.paragraphs[0] if idx == 0 else tf.add_paragraph()
            p.text = str(bullet)

    target.parent.mkdir(parents=True, exist_ok=True)
    prs.save(str(target))
    return f"Created presentation '{path}' ({len(prs.slides)} total slide(s))."
