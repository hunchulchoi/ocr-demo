"""
Hierarchical Semantic Chunker with Breadcrumb Path Injection for RAG.
Maintains H1 > H2 > H3 heading context and injects ancestry metadata into chunks.
Distinctly separates paragraphs, tables, and figures into typed chunks.
"""

from typing import List, Optional, Dict, Any
import uuid
from pydantic import BaseModel, Field

from src.core.layout import LayoutBlock, BlockType


class StructuredChunk(BaseModel):
    chunk_id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    doc_id: str = "default_doc"
    page_number: int = 1
    breadcrumb: List[str] = Field(default_factory=list, description="Ancestor section path")
    content_type: str = Field(description="text | table | figure")
    raw_content: str
    enriched_text: str = Field(description="Text with injected breadcrumbs for dense embedding")
    metadata: Dict[str, Any] = Field(default_factory=dict)


class HierarchicalSemanticChunker:
    """
    Parses structured layout blocks or markdown headings to generate
    context-aware semantic chunks with lineage breadcrumbs.
    """

    def __init__(self, max_chars_per_chunk: int = 800):
        self.max_chars = max_chars_per_chunk

    def chunk_layout_blocks(
        self,
        blocks: List[LayoutBlock],
        doc_id: str = "doc_1",
        page_number: int = 1
    ) -> List[StructuredChunk]:
        """
        Generate chunks from ordered LayoutBlocks while preserving hierarchical breadcrumb paths.
        """
        chunks: List[StructuredChunk] = []
        current_breadcrumb: List[str] = []

        for b in blocks:
            # Update heading breadcrumbs
            if b.block_type == BlockType.TITLE:
                current_breadcrumb = [b.text.strip()]
                continue
            elif b.block_type == BlockType.HEADING:
                if len(current_breadcrumb) > 1:
                    current_breadcrumb = [current_breadcrumb[0], b.text.strip()]
                else:
                    current_breadcrumb.append(b.text.strip())
                continue

            if b.block_type == BlockType.TABLE:
                c_type = "table"
            elif b.block_type == BlockType.FIGURE:
                c_type = "figure"
            else:
                c_type = "text"

            breadcrumb_str = " > ".join(current_breadcrumb) if current_breadcrumb else "General"
            enriched_text = f"[{breadcrumb_str}] {b.text.strip()}"

            chunk = StructuredChunk(
                doc_id=doc_id,
                page_number=page_number,
                breadcrumb=list(current_breadcrumb),
                content_type=c_type,
                raw_content=b.text.strip(),
                enriched_text=enriched_text,
                metadata={"block_id": b.block_id, "bbox": list(b.bbox)}
            )
            chunks.append(chunk)

        return chunks

    def chunk_markdown(
        self,
        markdown_text: str,
        doc_id: str = "doc_1",
        page_number: int = 1
    ) -> List[StructuredChunk]:
        """
        Chunk pure Markdown while maintaining H1, H2, H3 hierarchy,
        cleanly separating tables and text paragraphs.
        """
        chunks: List[StructuredChunk] = []
        lines = markdown_text.splitlines()

        h1, h2, h3 = "", "", ""
        current_text_block: List[str] = []
        current_table_block: List[str] = []

        def flush_chunk(block: List[str], c_type: str):
            if not block:
                return
            text = "\n".join(block).strip()
            if not text:
                return

            bc = [h for h in [h1, h2, h3] if h]
            bc_str = " > ".join(bc) if bc else "General"
            enriched = f"[{bc_str}]\n{text}"

            chunks.append(StructuredChunk(
                doc_id=doc_id,
                page_number=page_number,
                breadcrumb=bc,
                content_type=c_type,
                raw_content=text,
                enriched_text=enriched
            ))

        def flush_all():
            nonlocal current_text_block, current_table_block
            flush_chunk(current_text_block, "text")
            current_text_block = []
            flush_chunk(current_table_block, "table")
            current_table_block = []

        for line in lines:
            stripped = line.strip()
            if not stripped:
                # Flush text block on double newline, but keep table accumulating if inside table
                if current_text_block:
                    flush_chunk(current_text_block, "text")
                    current_text_block = []
                continue

            if stripped.startswith("# "):
                flush_all()
                h1 = stripped[2:].strip()
                h2, h3 = "", ""
            elif stripped.startswith("## "):
                flush_all()
                h2 = stripped[3:].strip()
                h3 = ""
            elif stripped.startswith("### "):
                flush_all()
                h3 = stripped[4:].strip()
            elif stripped.startswith("|") or "<table>" in stripped or "<tr>" in stripped:
                # Table line
                if current_text_block:
                    flush_chunk(current_text_block, "text")
                    current_text_block = []
                current_table_block.append(stripped)
            else:
                # Normal paragraph line
                if current_table_block:
                    flush_chunk(current_table_block, "table")
                    current_table_block = []
                current_text_block.append(stripped)

        flush_all()
        return chunks
