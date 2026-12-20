
from src.config import SAMPLE_DOCS_DIR
from src.document_loader import load_and_split_pdf
from src.embeddings import EmbeddingEngine
from src.vector_store import VectorStore


def build_vector_store():

    pdf_files = list(SAMPLE_DOCS_DIR.glob("*.pdf"))

    if not pdf_files:
        raise FileNotFoundError(
            f"No PDF files found in {SAMPLE_DOCS_DIR}"
        )

    print(f"\nFound {len(pdf_files)} PDF documents.")

    all_chunks = []

    # Load and split each PDF
    for pdf_path in pdf_files:

        print(f"\nProcessing: {pdf_path.name}")

        chunks = load_and_split_pdf(pdf_path)

        print(f"Generated {len(chunks)} chunks.")

        all_chunks.extend(chunks)

    if not all_chunks:
        raise ValueError("No document chunks were generated.")

    # Generate embeddings
    print("\nGenerating document embeddings...")

    embedding_engine = EmbeddingEngine()

    embeddings = embedding_engine.encode_documents(
        [chunk.page_content for chunk in all_chunks]
    )

    # Initialize FAISS
    vector_store = VectorStore(embedding_engine.dimension)

    # Add precomputed embeddings and document metadata
    vector_store.index.add(embeddings)

    vector_store.documents = [
        {
            "text": chunk.page_content,
            "metadata": chunk.metadata
        }
        for chunk in all_chunks
    ]

    # Save index and metadata
    vector_store.save()

    print("\nINDEXING COMPLETED SUCCESSFULLY")
    print("Total PDFs:", len(pdf_files))
    print("Total chunks:", len(all_chunks))
    print("FAISS vectors:", vector_store.index.ntotal)

    return vector_store


if __name__ == "__main__":
    build_vector_store()
