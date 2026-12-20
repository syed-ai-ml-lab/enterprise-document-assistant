
import numpy as np
from sentence_transformers import SentenceTransformer

from src.config import EMBEDDING_MODEL_NAME


class EmbeddingEngine:

    def __init__(self):
        print(f"Loading embedding model: {EMBEDDING_MODEL_NAME}")

        self.model = SentenceTransformer(EMBEDDING_MODEL_NAME)

        # Get the embedding vector dimensions
        self.dimension = self.model.get_embedding_dimension()

        print(f"Embedding model loaded. Dimensions: {self.dimension}")

    def encode_documents(self, texts: list[str]) -> np.ndarray:
        if not texts:
            raise ValueError("Cannot generate embeddings for empty text.")

        embeddings = self.model.encode(
            texts,
            convert_to_numpy=True,
            normalize_embeddings=True,
            show_progress_bar=True
        )

        return np.asarray(embeddings, dtype=np.float32)

    def encode_query(self, query: str) -> np.ndarray:
        if not query or not query.strip():
            raise ValueError("Query cannot be empty.")

        embedding = self.model.encode(
            [query],
            convert_to_numpy=True,
            normalize_embeddings=True
        )

        return np.asarray(embedding, dtype=np.float32)
