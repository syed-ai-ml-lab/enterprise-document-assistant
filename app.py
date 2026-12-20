
import uuid
from pathlib import Path

import streamlit as st

from src.config import (
    UPLOADS_DIR,
    VECTOR_STORE_DIR,
)
from src.document_loader import load_and_split_pdf
from src.vector_store import VectorStore
from src.rag_pipeline import RAGPipeline


# --------------------------------------------------
# PAGE CONFIGURATION
# --------------------------------------------------

st.set_page_config(
    page_title="Enterprise Document Assistant",
    page_icon="📚",
    layout="wide"
)


# --------------------------------------------------
# APPLICATION STYLING
# --------------------------------------------------

st.title("📚 Enterprise Document Assistant")

st.caption(
    "An AI-powered document assistant for searching "
    "and understanding business documents."
)

st.divider()


# --------------------------------------------------
# LOAD VECTOR STORE
# --------------------------------------------------

@st.cache_resource
def get_vector_store():

    store = VectorStore(384)

    try:
        store.load()
        print("Existing vector store loaded.")

    except FileNotFoundError:
        print("No existing vector store found. Starting empty.")

    return store


# --------------------------------------------------
# LOAD RAG PIPELINE
# --------------------------------------------------

@st.cache_resource
def get_rag_pipeline():

    store = get_vector_store()

    return RAGPipeline(store)


# --------------------------------------------------
# APPLICATION STATE
# --------------------------------------------------

if "messages" not in st.session_state:
    st.session_state.messages = []


vector_store = get_vector_store()


# --------------------------------------------------
# SIDEBAR
# --------------------------------------------------

with st.sidebar:

    st.header("Document Management")

    st.write(
        "Upload PDF documents to add them to your "
        "searchable knowledge base."
    )

    uploaded_files = st.file_uploader(
        "Choose PDF documents",
        type=["pdf"],
        accept_multiple_files=True
    )

    if st.button("Process Documents", use_container_width=True):

        if not uploaded_files:

            st.warning("Please select at least one PDF.")

        else:

            successful_files = 0

            existing_sources = {
                item["metadata"].get("source")
                for item in vector_store.documents
            }

            for uploaded_file in uploaded_files:

                original_name = Path(uploaded_file.name).name

                if original_name in existing_sources:

                    st.info(
                        f"{original_name} is already indexed."
                    )
                    continue

                unique_name = (
                    f"{uuid.uuid4().hex[:8]}_{original_name}"
                )

                file_path = UPLOADS_DIR / unique_name

                try:

                    file_path.write_bytes(
                        uploaded_file.getvalue()
                    )

                    chunks = load_and_split_pdf(file_path)

                    vector_store.add_documents(chunks)

                    vector_store.save()

                    successful_files += 1

                    existing_sources.add(unique_name)

                    st.success(
                        f"Processed: {original_name}"
                    )

                except Exception as error:

                    st.error(
                        f"Could not process {original_name}: {error}"
                    )

            if successful_files > 0:

                st.success(
                    f"Successfully indexed {successful_files} document(s)."
                )

                st.rerun()

    st.divider()

    st.subheader("Knowledge Base")

    st.metric(
        "Indexed document chunks",
        len(vector_store.documents)
    )

    indexed_documents = sorted({
        item["metadata"].get("source", "Unknown")
        for item in vector_store.documents
    })

    st.write("**Available documents**")

    if indexed_documents:

        for document in indexed_documents:
            st.write(f"📄 {document}")

    else:

        st.info("No documents indexed yet.")

    st.divider()

    if st.button("Clear Chat", use_container_width=True):

        st.session_state.messages = []
        st.rerun()


# --------------------------------------------------
# CHAT INTERFACE
# --------------------------------------------------

st.subheader("Ask Your Documents")

st.write(
    "Ask questions about company policies, employee "
    "guidelines, expenses, leave and other uploaded documents."
)


# Display previous messages

for message in st.session_state.messages:

    with st.chat_message(message["role"]):

        st.markdown(message["content"])

        if message.get("sources"):

            with st.expander("View sources"):

                for source in message["sources"]:

                    page = source["page"]

                    if isinstance(page, int):
                        page = page + 1

                    st.write(
                        f"📄 **{source['source']}** — Page {page}"
                    )


# User question input

question = st.chat_input(
    "Ask a question about your documents..."
)


if question:

    if not vector_store.documents:

        st.warning(
            "Please upload and process documents before asking questions."
        )

    else:

        # Display user message

        st.session_state.messages.append({
            "role": "user",
            "content": question
        })

        with st.chat_message("user"):
            st.markdown(question)

        # Generate assistant response

        with st.chat_message("assistant"):

            with st.spinner("Searching documents and generating answer..."):

                try:

                    rag_pipeline = get_rag_pipeline()

                    result = rag_pipeline.answer_question(question)

                    answer = result["answer"]
                    sources = result["sources"]

                    st.markdown(answer)

                    if sources:

                        with st.expander("View sources"):

                            for source in sources:

                                page = source["page"]

                                if isinstance(page, int):
                                    page = page + 1

                                st.write(
                                    f"📄 **{source['source']}** — Page {page}"
                                )

                    st.session_state.messages.append({
                        "role": "assistant",
                        "content": answer,
                        "sources": sources
                    })

                except Exception as error:

                    error_message = (
                        "Something went wrong while generating the answer. "
                        "Please check your Gemini API configuration and try again."
                    )

                    st.error(error_message)

                    print(f"Application error: {error}")

                    st.session_state.messages.append({
                        "role": "assistant",
                        "content": error_message,
                        "sources": []
                    })
