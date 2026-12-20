# Enterprise Document Assistant – Project Notes

## Project Overview

An AI-powered document question-answering application
that allows users to upload PDF documents and ask questions
using natural language.

The application uses Retrieval-Augmented Generation (RAG)
to retrieve relevant document content and generate
evidence-grounded answers using Google's Gemini API.

## Technology Stack

- Python
- Streamlit
- LangChain Community
- LangChain Text Splitters
- Sentence Transformers
- FAISS
- PyPDF
- Google Gemini API
- python-dotenv
- Pytest

## Architecture

1. PDF document ingestion
2. Text extraction using PyPDFLoader
3. Text chunking using RecursiveCharacterTextSplitter
4. Embedding generation using all-MiniLM-L6-v2
5. Vector indexing and similarity search using FAISS
6. Relevant context retrieval
7. Context-based answer generation using Gemini
8. Source document and page references in the UI

## Current Configuration

- Chunk size: 500 characters
- Chunk overlap: 100 characters
- Embedding dimensions: 384
- Retrieval top-k: 5
- Initial similarity threshold: 0.35
- Gemini model: gemini-2.5-flash

The similarity threshold is an initial heuristic and
requires evaluation using a larger question set.

## Sample Dataset

Three fictional Nexora Technologies policy documents:

- employee_handbook.pdf
- expense_reimbursement_policy.pdf
- leave_policy.pdf
- expense_reimbursement_policy.pdf

The sample documents are for demonstration purposes.

## Implemented Components

- PDF loading and validation
- Text extraction and chunking
- Sentence Transformer embeddings
- FAISS vector store
- Persistent vector index and metadata
- Semantic retrieval
- Gemini-powered answer generation
- Retrieval-based insufficient-evidence responses
- Streamlit chat interface
- PDF upload interface
- Source document and page references
- Session-based chat history

## Important Implementation Notes

- The Gemini API key is stored in the local .env file.
- API keys must never be committed to GitHub.
- FAISS index files are stored locally.
- Uploaded documents should not be committed to GitHub.
- Retrieved document text is treated as untrusted evidence.

## Pending Improvements

- Document removal and re-indexing
- Better duplicate-document handling
- Improved upload validation and error handling
- Automated unit and integration tests
- Retrieval evaluation dataset
- Similarity threshold calibration
- Improved application interface
- Logging and production configuration
- README and architecture documentation
- Deployment