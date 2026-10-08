"""
Document Layout Analysis (DLA) and Multi-column Reading Order Recovery.
Ensures correct logical reading flow (Top-Down within column, Left-to-Right columns)
instead of naive horizontal scanning.
"""

from typing import List, Tuple
from enum import Enum
from pydantic import BaseModel, Field


class BlockType(str, Enum):
    TITLE = "title"
    HEADING = "heading"
    PARAGRAPH = "paragraph"
    TABLE = "table"
    FIGURE = "figure"
    HEADER = "header"
    FOOTER = "footer"


class LayoutBlock(BaseModel):
    block_id: str
    text: str
    bbox: Tuple[float, float, float, float] = Field(
        description="(x0, y0, x1, y1) bounding box in points/pixels"
    )
    block_type: BlockType = BlockType.PARAGRAPH
    column_index: int = 0
    reading_order_idx: int = 0


def segment_columns(blocks: List[LayoutBlock], page_width: float = 1000.0) -> List[LayoutBlock]:
    """
    Cluster blocks into columns based on x-coordinates and horizontal span.
    Full-width blocks (titles, spanning tables) span both columns.
    """
    mid_point = page_width / 2.0
    for b in blocks:
        x0, y0, x1, y1 = b.bbox
        width = x1 - x0

        # Full-width block check (spans more than 70% of page)
        if width > (page_width * 0.70):
            b.column_index = -1  # Spanning banner
        elif x1 <= mid_point + (page_width * 0.05):
            b.column_index = 0   # Left column
        else:
            b.column_index = 1   # Right column

    return blocks


def recover_reading_order(
    blocks: List[LayoutBlock],
    page_width: float = 1000.0
) -> List[LayoutBlock]:
    """
    Reconstruct true human reading order:
    1. Filter out headers/footers
    2. Partition into vertical regions demarcated by full-width spanning blocks (banners)
    3. Within each region between banners: read Column 0 (top-to-bottom) then Column 1 (top-to-bottom)
    """
    content_blocks = [
        b for b in blocks
        if b.block_type not in (BlockType.HEADER, BlockType.FOOTER)
    ]

    segment_columns(content_blocks, page_width)

    # Sort banners by y0
    banners = sorted(
        [b for b in content_blocks if b.column_index == -1],
        key=lambda b: b.bbox[1]
    )
    column_blocks = [b for b in content_blocks if b.column_index != -1]

    # Create vertical bands:
    # A band is defined by consecutive banner y0 positions
    result: List[LayoutBlock] = []

    # If there are banners, segment by banners
    current_y = -float("inf")
    for banner in banners:
        banner_y0 = banner.bbox[1]
        banner_y1 = banner.bbox[3]

        # Blocks strictly above this banner
        region_blocks = [
            b for b in column_blocks
            if current_y <= b.bbox[1] < banner_y0
        ]
        # Sort region: col 0 first (by y0), then col 1 (by y0)
        col0 = sorted([b for b in region_blocks if b.column_index == 0], key=lambda b: b.bbox[1])
        col1 = sorted([b for b in region_blocks if b.column_index == 1], key=lambda b: b.bbox[1])
        result.extend(col0)
        result.extend(col1)

        # Append banner
        result.append(banner)
        current_y = banner_y1

    # Remaining blocks below the last banner
    remaining = [b for b in column_blocks if b.bbox[1] >= current_y]
    col0 = sorted([b for b in remaining if b.column_index == 0], key=lambda b: b.bbox[1])
    col1 = sorted([b for b in remaining if b.column_index == 1], key=lambda b: b.bbox[1])
    result.extend(col0)
    result.extend(col1)

    for idx, b in enumerate(result):
        b.reading_order_idx = idx

    return result


def serialize_blocks_to_markdown(blocks: List[LayoutBlock]) -> str:
    """
    Convert ordered LayoutBlocks into clean formatted Markdown string.
    """
    ordered = recover_reading_order(blocks)
    md_lines = []

    for b in ordered:
        if b.block_type == BlockType.TITLE:
            md_lines.append(f"# {b.text.strip()}\n")
        elif b.block_type == BlockType.HEADING:
            md_lines.append(f"## {b.text.strip()}\n")
        elif b.block_type == BlockType.PARAGRAPH:
            md_lines.append(f"{b.text.strip()}\n")
        elif b.block_type == BlockType.TABLE:
            md_lines.append(f"{b.text.strip()}\n")
        elif b.block_type == BlockType.FIGURE:
            md_lines.append(f"> [Figure: {b.text.strip()}]\n")

    return "\n".join(md_lines)
