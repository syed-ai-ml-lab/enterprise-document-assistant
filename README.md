# Enterprise Intelligent Document Assistant

An AI-powered document question-answering system built
using Retrieval-Augmented Generation (RAG).

Upload PDF documents, ask questions in natural language,
and receive answers grounded in the uploaded content,
with source document and page references.

## Features

- Upload multiple PDF documents
- Extract text from PDF files
- Split documents into overlapping text chunks
- Generate semantic embeddings using Sentence Transformers
- Store and search embeddings using FAISS
- Generate answers using Google Gemini
- Display source document and page references
- Refuse questions when retrieved evidence is insufficient
- Maintain chat history during the Streamlit session
- Persist the vector index locally

## Architecture

PDF Documents
      |
      v
PDF Text Extraction
      |
      v
Text Chunking
      |
      v
Sentence Transformer Embeddings
      |
      v
FAISS Vector Database
      |
      v
User Question
      |
      v
Semantic Retrieval
      |
      v
Retrieved Document Context
      |
      v
Google Gemini
      |
      v
Grounded Answer + Source References

## Technology Stack

| Component | Technology |
|---|---|
| Programming Language | Python |
| User Interface | Streamlit |
| PDF Processing | PyPDF / LangChain |
| Text Splitting | RecursiveCharacterTextSplitter |
| Embedding Model | all-MiniLM-L6-v2 |
| Vector Database | FAISS |
| LLM | Google Gemini |
| Environment Management | python-dotenv |

## Project Structure

enterprise-document-assistant/
|
|-- app.py
|-- requirements.txt
|-- README.md
|-- PROJECT_NOTES.md
|-- .env.example
|-- .gitignore
|
|-- src/
|   |-- config.py
|   |-- document_loader.py
|   |-- embeddings.py
|   |-- vector_store.py
|   |-- rag_pipeline.py
|   |-- index_documents.py
|
|-- data/
|   |-- sample_documents/
|   |-- uploads/
|   |-- vector_store/
|
|-- tests/

## Getting Started

### 1. Clone the repository

    git clone https://github.com/syed-ai-ml-lab/enterprise-document-assistant.git

    cd enterprise-document-assistant
### 2. Create a virtual environment

    python -m venv myvenv

Activate it on Windows PowerShell:

    .\myvenv\Scripts\Activate.ps1

### 3. Install dependencies

    python -m pip install -r requirements.txt

### 4. Configure Gemini API

Copy `.env.example` and rename the copy to `.env`.

Add your Gemini API key:

    GEMINI_API_KEY=your_actual_api_key
    GEMINI_MODEL=gemini-2.5-flash

Keep your `.env` file private.

### 5. Add sample documents

Place the demonstration PDF files inside:

    data/sample_documents/

### 6. Build the vector index

    python -m src.index_documents

This extracts, chunks, embeds, and indexes the sample PDFs.

### 7. Launch the application

    streamlit run app.py

Open the local Streamlit URL displayed in your terminal.

## Configuration

Current initial configuration:

- Chunk size: 500
- Chunk overlap: 100
- Embedding dimensions: 384
- Retrieval top-k: 5
- Similarity threshold: 0.35

These settings may be adjusted following retrieval evaluation.

## Important Notes

- The Gemini API key must be configured locally.
- Do not commit `.env` or private uploaded documents.
- The vector index is stored locally and must be built
  again when setting up a fresh environment.
- The current vector-store configuration uses a local
  Windows storage directory in `src/config.py`.
- The sample Nexora Technologies policies are fictional
  demonstration documents.

## Future Improvements

- Document deletion and re-indexing
- Improved document management
- Automated testing and retrieval evaluation
- Better upload validation and error handling
- Logging and monitoring
- Production deployment

## Application Screenshot

![Enterprise Document Assistant](enterprise-document-assistant.png)

## Author

Syed Razviuddin

GitHub: https://github.com/syed-ai-ml-lab