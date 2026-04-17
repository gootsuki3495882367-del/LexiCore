"""
LexiCore File Manager — Document Intelligence Pipeline
========================================================
Extracts text from uploaded PDF / DOCX case files and prepares them
for cross-referencing against the legal corpus via DeepConsult Agent.

Supported formats:
  - PDF  (via PyMuPDF / fitz)
  - DOCX (via python-docx)
  - TXT  (plain text)
"""

import io
import logging
from dataclasses import dataclass, field
from typing import Optional

logger = logging.getLogger("LexiCore.FileManager")


@dataclass
class ParsedDocument:
    """Represents a parsed legal document."""
    filename: str
    file_type: str
    page_count: int
    total_chars: int
    text: str
    sections: list[str] = field(default_factory=list)
    error: Optional[str] = None


def extract_text_from_pdf(file_bytes: bytes, filename: str) -> ParsedDocument:
    """
    Extract text from a PDF file using PyMuPDF (fitz).
    Processes page by page to preserve structure and page numbers.
    """
    try:
        import fitz  # PyMuPDF
    except ImportError:
        return ParsedDocument(
            filename=filename, file_type="pdf", page_count=0,
            total_chars=0, text="",
            error="PyMuPDF (fitz) is not installed. Run: pip install pymupdf"
        )

    try:
        doc = fitz.open(stream=file_bytes, filetype="pdf")
        pages_text = []
        sections = []

        for page_num in range(len(doc)):
            page = doc[page_num]
            text = page.get_text("text")
            if text.strip():
                section_header = f"\n{'='*60}\n📄 第 {page_num + 1} 页 / Page {page_num + 1}\n{'='*60}\n"
                pages_text.append(section_header + text)
                sections.append(f"Page {page_num + 1}")

        full_text = "\n".join(pages_text)
        doc.close()

        logger.info(f"PDF parsed: {filename} — {len(doc)} pages, {len(full_text)} chars")

        return ParsedDocument(
            filename=filename,
            file_type="pdf",
            page_count=len(sections),
            total_chars=len(full_text),
            text=full_text,
            sections=sections,
        )

    except Exception as e:
        logger.error(f"PDF parsing failed for {filename}: {e}")
        return ParsedDocument(
            filename=filename, file_type="pdf", page_count=0,
            total_chars=0, text="", error=str(e)
        )


def extract_text_from_docx(file_bytes: bytes, filename: str) -> ParsedDocument:
    """
    Extract text from a DOCX file using python-docx.
    """
    try:
        from docx import Document
    except ImportError:
        return ParsedDocument(
            filename=filename, file_type="docx", page_count=0,
            total_chars=0, text="",
            error="python-docx is not installed. Run: pip install python-docx"
        )

    try:
        doc = Document(io.BytesIO(file_bytes))
        paragraphs = []
        for para in doc.paragraphs:
            if para.text.strip():
                paragraphs.append(para.text)

        full_text = "\n".join(paragraphs)
        logger.info(f"DOCX parsed: {filename} — {len(paragraphs)} paragraphs, {len(full_text)} chars")

        return ParsedDocument(
            filename=filename,
            file_type="docx",
            page_count=1,  # DOCX doesn't have strict page concepts
            total_chars=len(full_text),
            text=full_text,
            sections=[f"Paragraph {i+1}" for i in range(min(len(paragraphs), 10))],
        )

    except Exception as e:
        logger.error(f"DOCX parsing failed for {filename}: {e}")
        return ParsedDocument(
            filename=filename, file_type="docx", page_count=0,
            total_chars=0, text="", error=str(e)
        )


def extract_text_from_txt(file_bytes: bytes, filename: str) -> ParsedDocument:
    """Extract text from a plain text file."""
    try:
        text = file_bytes.decode("utf-8")
    except UnicodeDecodeError:
        text = file_bytes.decode("gbk", errors="replace")

    return ParsedDocument(
        filename=filename,
        file_type="txt",
        page_count=1,
        total_chars=len(text),
        text=text,
        sections=["Full Document"],
    )


# ---------------------------------------------------------------------------
# Unified entry point
# ---------------------------------------------------------------------------

SUPPORTED_EXTENSIONS = {".pdf", ".docx", ".doc", ".txt"}

def parse_uploaded_file(file_bytes: bytes, filename: str) -> ParsedDocument:
    """
    Router: Determine file type from extension and dispatch to the
    appropriate parser.
    """
    ext = "." + filename.rsplit(".", 1)[-1].lower() if "." in filename else ""

    if ext == ".pdf":
        return extract_text_from_pdf(file_bytes, filename)
    elif ext in (".docx", ".doc"):
        return extract_text_from_docx(file_bytes, filename)
    elif ext == ".txt":
        return extract_text_from_txt(file_bytes, filename)
    else:
        return ParsedDocument(
            filename=filename, file_type=ext, page_count=0,
            total_chars=0, text="",
            error=f"Unsupported file type: {ext}. Supported: {SUPPORTED_EXTENSIONS}"
        )
