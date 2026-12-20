
import json
from pathlib import Path

import faiss
import numpy as np

from src.config import VECTOR_STORE_DIR


class VectorStore:

    def __init__(self, dimension: int):
        self.dimension = dimension
        self.index = faiss.IndexFlatIP(dimension)
        self.documents = []

    def add_documents(self, chunks):
        if not chunks:
            raise ValueError("No document chunks provided.")

        texts = [chunk.page_content for chunk in chunks]

        from src.embeddings import EmbeddingEngine

        if not hasattr(self, "embedding_engine"):
            self.embedding_engine = EmbeddingEngine()

        embeddings = self.embedding_engine.encode_documents(texts)

        if embeddings.shape[1] != self.dimension:
            raise ValueError("Embedding dimension mismatch.")

        self.index.add(embeddings)

        self.documents.extend([
            {
                "text": chunk.page_content,
                "metadata": chunk.metadata
            }
            for chunk in chunks
        ])

    def search(self, query: str, top_k: int = 3):
        if self.index.ntotal == 0:
            return []

        if top_k <= 0:
            raise ValueError("top_k must be greater than zero.")

        from src.embeddings import EmbeddingEngine

        if not hasattr(self, "embedding_engine"):
            self.embedding_engine = EmbeddingEngine()

        query_embedding = self.embedding_engine.encode_query(query)

        k = min(top_k, self.index.ntotal)

        scores, indices = self.index.search(query_embedding, k)

        results = []

        for score, idx in zip(scores[0], indices[0]):
            if idx == -1:
                continue

            results.append({
                "text": self.documents[idx]["text"],
                "metadata": self.documents[idx]["metadata"],
                "score": float(score)
            })

        return results

    def save(self, folder: Path = VECTOR_STORE_DIR):
        folder.mkdir(parents=True, exist_ok=True)

        faiss.write_index(
            self.index,
            str(folder / "document_index.faiss")
        )

        with open(folder / "documents.json", "w", encoding="utf-8") as file:
            json.dump(self.documents, file, ensure_ascii=False, indent=2)

    def load(self, folder: Path = VECTOR_STORE_DIR):
        index_path = folder / "document_index.faiss"
        documents_path = folder / "documents.json"

        if not index_path.exists() or not documents_path.exists():
            raise FileNotFoundError("Saved vector store not found.")

        self.index = faiss.read_index(str(index_path))

        with open(documents_path, "r", encoding="utf-8") as file:
            self.documents = json.load(file)

        if self.index.d != self.dimension:
            raise ValueError("Saved index dimension mismatch.")

        if self.index.ntotal != len(self.documents):
            raise ValueError("Index and document metadata are inconsistent.")
