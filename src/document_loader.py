
from pathlib import Path

from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter

from src.config import CHUNK_SIZE, CHUNK_OVERLAP


def load_and_split_pdf(pdf_path: str | Path):
    """
    Load a PDF and split its text into smaller chunks.
    Each chunk retains its source filename and page number.
    """

    pdf_path = Path(pdf_path)

    # Validate file
    if not pdf_path.exists():
        raise FileNotFoundError(f"PDF not found: {pdf_path}")

    if pdf_path.suffix.lower() != ".pdf":
        raise ValueError("Only PDF files are supported.")

    # Load PDF pages
    loader = PyPDFLoader(str(pdf_path))
    pages = loader.load()

    if not pages:
        raise ValueError("The PDF contains no readable pages.")

    # Remove pages without readable text
    pages = [
        page for page in pages
        if page.page_content and page.page_content.strip()
    ]

    if not pages:
        raise ValueError(
            "No readable text found. The PDF may be scanned or image-based."
        )

    # Preserve source information
    for page in pages:
        page.metadata["source"] = pdf_path.name

    # Split pages into chunks
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
        separators=["\n\n", "\n", " ", ""]
    )

    chunks = splitter.split_documents(pages)

    if not chunks:
        raise ValueError("No text chunks could be created.")

    return chunks
