# ============================================================
# utils.py
#
# Purpose: Utility/helper functions used across the project.
# Keeps app.py and rag_pipeline.py clean by extracting
# reusable logic: file saving, text formatting, validation.
# ============================================================

import os
import re
import tempfile
from pathlib import Path
from typing import List, Optional

import streamlit as st


# ============================================================
# FILE HELPERS
# ============================================================

def save_uploaded_file(uploaded_file) -> Optional[str]:
    """
    Saves a Streamlit UploadedFile object to a temporary file
    on disk so LangChain loaders (which need a real path) can
    read it.

    Args:
        uploaded_file: Streamlit UploadedFile object

    Returns:
        str: Absolute path to the saved temp file, or None on error
    """
    try:
        # Create a named temp file with the correct suffix
        suffix = Path(uploaded_file.name).suffix  # e.g., ".pdf"
        with tempfile.NamedTemporaryFile(
            delete=False, suffix=suffix
        ) as tmp:
            tmp.write(uploaded_file.getvalue())
            tmp_path = tmp.name

        return tmp_path

    except Exception as e:
        st.error(f"❌ Failed to save uploaded file: {e}")
        return None


def cleanup_temp_file(file_path: str) -> None:
    """
    Removes a temporary file from disk.
    Called after the vector store is built so the temp file
    doesn't accumulate across sessions.

    Args:
        file_path: Path to the temp file to delete
    """
    try:
        if file_path and os.path.exists(file_path):
            os.unlink(file_path)
    except Exception:
        pass  # Non-critical; silently ignore


# ============================================================
# TEXT / FORMATTING HELPERS
# ============================================================

def format_chat_history(messages: List[dict]) -> str:
    """
    Converts the Streamlit session_state messages list into a
    formatted string suitable for inclusion in the LLM prompt.

    Args:
        messages: List of {"role": "user"|"assistant", "content": "..."} dicts

    Returns:
        str: Multi-line formatted conversation history,
             or "No previous conversation." if empty
    """
    if not messages:
        return "No previous conversation."

    lines = []
    for msg in messages:
        role = "Human" if msg["role"] == "user" else "Assistant"
        content = msg["content"].strip()
        lines.append(f"{role}: {content}")

    return "\n".join(lines)


def format_source_documents(source_docs: list) -> List[dict]:
    """
    Converts LangChain Document objects (the retrieved chunks)
    into clean dictionaries for display in the Streamlit UI.

    Each dict contains:
      - page    : PDF page number (1-based)
      - source  : Original filename
      - content : First 400 characters of the chunk text

    Args:
        source_docs: List of LangChain Document objects

    Returns:
        List[dict]: Formatted source citation records
    """
    formatted = []
    seen_content = set()  # Deduplicate near-identical chunks

    for doc in source_docs:
        # Extract metadata — keys depend on the loader used
        metadata = doc.metadata or {}
        page_num = metadata.get("page", "N/A")
        source_file = metadata.get("source", "Unknown")

        # Get a short preview of the chunk
        content_preview = doc.page_content.strip()[:400]
        if content_preview in seen_content:
            continue
        seen_content.add(content_preview)

        # Page numbers from PyPDFLoader are 0-based; display 1-based
        if isinstance(page_num, int):
            page_num = page_num + 1

        formatted.append(
            {
                "page": page_num,
                "source": Path(source_file).name,  # Just filename, not full path
                "content": content_preview,
            }
        )

    return formatted


def clean_llm_response(response: str) -> str:
    """
    Post-processes the raw LLM text output:
      - Strips leading/trailing whitespace
      - Removes repeated blank lines (max 2 in a row)

    Args:
        response: Raw text from the LLM

    Returns:
        str: Cleaned response string
    """
    if not response:
        return "Not found in document"

    # Collapse 3+ consecutive newlines into 2
    response = re.sub(r"\n{3,}", "\n\n", response)
    return response.strip()


# ============================================================
# VALIDATION HELPERS
# ============================================================

def validate_api_key(api_key: str) -> bool:
    """
    Basic sanity-check for a Google API key.
    Does NOT make an actual API call — only checks format.

    Args:
        api_key: The API key string to validate

    Returns:
        bool: True if the key looks plausible, False otherwise
    """
    if not api_key:
        return False
    # Google API keys are typically 39 characters
    api_key = api_key.strip()
    return len(api_key) > 20


def validate_uploaded_file(uploaded_file) -> tuple[bool, str]:
    """
    Validates the file uploaded by the user:
      - Must be a PDF
      - Must be under 50 MB

    Args:
        uploaded_file: Streamlit UploadedFile object

    Returns:
        tuple: (is_valid: bool, error_message: str)
               error_message is empty string when valid
    """
    if uploaded_file is None:
        return False, "No file uploaded."

    # Check extension
    file_name = uploaded_file.name.lower()
    if not file_name.endswith(".pdf"):
        return False, f"Only PDF files are supported. Got: {uploaded_file.name}"

    # Check size (50 MB limit)
    max_size_mb = 50
    file_size_mb = len(uploaded_file.getvalue()) / (1024 * 1024)
    if file_size_mb > max_size_mb:
        return (
            False,
            f"File is too large ({file_size_mb:.1f} MB). Maximum allowed: {max_size_mb} MB.",
        )

    return True, ""


# ============================================================
# STREAMLIT UI HELPERS
# ============================================================

def display_sources_expander(source_docs: list) -> None:
    """
    Renders an expandable section in Streamlit that shows
    the document chunks that were retrieved and used to
    generate the answer (source citations).

    Args:
        source_docs: List of LangChain Document objects
    """
    if not source_docs:
        return

    formatted = format_source_documents(source_docs)
    if not formatted:
        return

    with st.expander(f"📄 View {len(formatted)} source chunk(s) used", expanded=False):
        for i, src in enumerate(formatted, 1):
            st.markdown(
                f"**Chunk {i}** — Page {src['page']} | `{src['source']}`"
            )
            st.caption(src["content"] + ("..." if len(src["content"]) == 400 else ""))
            if i < len(formatted):
                st.divider()


def get_file_stats(file_path: str, num_chunks: int, num_pages: int) -> dict:
    """
    Builds a stats dictionary shown in the UI after processing.

    Args:
        file_path  : Path to the processed PDF
        num_chunks : Number of text chunks created
        num_pages  : Number of pages in the PDF

    Returns:
        dict: Stats for display
    """
    file_size_mb = os.path.getsize(file_path) / (1024 * 1024)
    return {
        "pages": num_pages,
        "chunks": num_chunks,
        "size_mb": round(file_size_mb, 2),
    }
