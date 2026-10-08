"""
Table Structure Recognition (TSR) and Complex Cell Merging Engine.
Preserves rowspan and colspan hierarchies for RAG-ready HTML and Markdown representation.
"""

from typing import List, Optional
from pydantic import BaseModel, Field


class TableCell(BaseModel):
    content: str
    row: int
    col: int
    row_span: int = 1
    col_span: int = 1
    is_header: bool = False


class StructuredTable(BaseModel):
    num_rows: int
    num_cols: int
    cells: List[TableCell]
    caption: Optional[str] = None


def render_table_to_html(table: StructuredTable) -> str:
    """
    Render StructuredTable into compliant HTML <table> markup
    preserving rowspan and colspan attributes accurately.
    """
    grid = [[None for _ in range(table.num_cols)] for _ in range(table.num_rows)]

    # Place cells on grid
    for cell in table.cells:
        grid[cell.row][cell.col] = cell

    lines = ["<table>"]
    if table.caption:
        lines.append(f"  <caption>{table.caption}</caption>")

    # Keep track of covered slots due to previous spans
    covered = [[False for _ in range(table.num_cols)] for _ in range(table.num_rows)]

    for r in range(table.num_rows):
        lines.append("  <tr>")
        for c in range(table.num_cols):
            if covered[r][c]:
                continue

            cell = grid[r][c]
            if cell is not None:
                tag = "th" if cell.is_header else "td"
                attrs = []
                if cell.row_span > 1:
                    attrs.append(f'rowspan="{cell.row_span}"')
                if cell.col_span > 1:
                    attrs.append(f'colspan="{cell.col_span}"')

                attr_str = " " + " ".join(attrs) if attrs else ""
                lines.append(f"    <{tag}{attr_str}>{cell.content}</{tag}>")

                # Mark covered slots
                for dr in range(cell.row_span):
                    for dc in range(cell.col_span):
                        if r + dr < table.num_rows and c + dc < table.num_cols:
                            covered[r + dr][c + dc] = True
            else:
                lines.append("    <td></td>")
        lines.append("  </tr>")

    lines.append("</table>")
    return "\n".join(lines)


def render_table_to_markdown(table: StructuredTable) -> str:
    """
    Render table into GitHub-flavored Markdown.
    Propagates merged cells into covered matrix positions so column alignment is strictly preserved.
    """
    # Create filled 2D matrix
    matrix = [["" for _ in range(table.num_cols)] for _ in range(table.num_rows)]

    for cell in table.cells:
        for dr in range(cell.row_span):
            for dc in range(cell.col_span):
                r = cell.row + dr
                c = cell.col + dc
                if r < table.num_rows and c < table.num_cols:
                    if dr == 0 and dc == 0:
                        matrix[r][c] = cell.content
                    else:
                        # Propagate content or mark merged continuity
                        matrix[r][c] = f"↳ {cell.content}"

    if not matrix:
        return ""

    lines = []
    # Header row
    lines.append("| " + " | ".join(matrix[0]) + " |")
    # Delimiter row
    lines.append("| " + " | ".join(["---"] * table.num_cols) + " |")

    # Body rows
    for r in range(1, table.num_rows):
        lines.append("| " + " | ".join(matrix[r]) + " |")

    return "\n".join(lines)
