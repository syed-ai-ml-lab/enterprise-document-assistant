import os
from dotenv import load_dotenv
from pathlib import Path

SIMILARITY_THRESHOLD = 0.35
# Root directory of the project
BASE_DIR = Path(__file__).resolve().parent.parent

load_dotenv(BASE_DIR / ".env")

GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")
GEMINI_MODEL = os.getenv("GEMINI_MODEL", "gemini-2.5-flash")

# Main directories
DATA_DIR = BASE_DIR / "data"
SAMPLE_DOCS_DIR = DATA_DIR / "sample_documents"
UPLOADS_DIR = DATA_DIR / "uploads"
VECTOR_STORE_DIR = Path("C:/enterprise_document_vector_store")

# Create required directories if they do not exist
for directory in [
    SAMPLE_DOCS_DIR,
    UPLOADS_DIR,
    VECTOR_STORE_DIR,
]:
    directory.mkdir(parents=True, exist_ok=True)

# Application settings
CHUNK_SIZE = 500
CHUNK_OVERLAP = 100
TOP_K = 3

# Embedding model
EMBEDDING_MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"
