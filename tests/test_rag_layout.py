"""
Unit tests for Table Structure Recognition (TSR) and Multi-column Reading Order.
"""

from src.rag_engine.table_recovery import (
    TableCell,
    StructuredTable,
    render_table_to_html,
    render_table_to_markdown
)
from src.core.layout import (
    LayoutBlock,
    BlockType,
    recover_reading_order,
    serialize_blocks_to_markdown
)


def test_table_html_and_markdown_with_merged_cells():
    # 3x3 table with a 2-row merged cell and a 2-col merged cell
    # Row 0: [Header (colspan=2)] [Right Header]
    # Row 1: [Item A (rowspan=2)] [Val 1] [Val 2]
    # Row 2:                     [Val 3] [Val 4]
    cells = [
        TableCell(content="통합 부서", row=0, col=0, col_span=2, is_header=True),
        TableCell(content="비고", row=0, col=2, is_header=True),
        TableCell(content="영업1팀", row=1, col=0, row_span=2),
        TableCell(content="상반기", row=1, col=1),
        TableCell(content="1,000만", row=1, col=2),
        TableCell(content="하반기", row=2, col=1),
        TableCell(content="1,500만", row=2, col=2),
    ]
    table = StructuredTable(num_rows=3, num_cols=3, cells=cells, caption="매출 현황")

    html = render_table_to_html(table)
    assert 'colspan="2"' in html
    assert 'rowspan="2"' in html
    assert "<caption>매출 현황</caption>" in html
    assert '<th colspan="2">통합 부서</th>' in html

    md = render_table_to_markdown(table)
    assert "| 통합 부서 |" in md
    assert "↳ 영업1팀" in md  # merged cell propagation


def test_multi_column_reading_order():
    # Simulate a 2-column paper (width 1000)
    # Header: (100, 50, 900, 100) -> Title
    # Left Col Top: (100, 150, 480, 250) -> Left para 1
    # Right Col Top: (520, 150, 900, 250) -> Right para 1
    # Left Col Bottom: (100, 280, 480, 400) -> Left para 2
    # Right Col Bottom: (520, 280, 900, 400) -> Right para 2
    #
    # Naive reading by y0 would interleave left and right:
    # Title -> Left1 -> Right1 -> Left2 -> Right2 (Wrong!)
    #
    # Recovered logical reading:
    # Title -> Left1 -> Left2 -> Right1 -> Right2 (Correct!)

    blocks = [
        LayoutBlock(block_id="b1", text="딥러닝 논문 제목", bbox=(100, 50, 900, 100), block_type=BlockType.TITLE),
        LayoutBlock(block_id="b2", text="우측 첫 단락", bbox=(520, 150, 900, 250), block_type=BlockType.PARAGRAPH),
        LayoutBlock(block_id="b3", text="좌측 첫 단락", bbox=(100, 150, 480, 250), block_type=BlockType.PARAGRAPH),
        LayoutBlock(block_id="b4", text="우측 두번째 단락", bbox=(520, 280, 900, 400), block_type=BlockType.PARAGRAPH),
        LayoutBlock(block_id="b5", text="좌측 두번째 단락", bbox=(100, 280, 480, 400), block_type=BlockType.PARAGRAPH),
    ]

    ordered = recover_reading_order(blocks, page_width=1000.0)
    ordered_ids = [b.block_id for b in ordered]

    # Verification: Title -> Left1 -> Left2 -> Right1 -> Right2
    assert ordered_ids == ["b1", "b3", "b5", "b2", "b4"]

    md = serialize_blocks_to_markdown(blocks)
    assert md.index("좌측 첫 단락") < md.index("좌측 두번째 단락")
    assert md.index("좌측 두번째 단락") < md.index("우측 첫 단락")
