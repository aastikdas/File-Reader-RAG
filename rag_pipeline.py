# ============================================================
# rag_pipeline.py
#
# Purpose: Core RAG (Retrieval-Augmented Generation) pipeline.
# This file handles every step:
#   1. Load PDF
#   2. Split into chunks
#   3. Embed chunks → FAISS vector store
#   4. Build retriever
#   5. Run query through LLM with strict prompt
#
# All configuration is loaded from .env via python-dotenv.
# ============================================================

import os
from typing import Optional

from dotenv import load_dotenv

# LangChain document loading & splitting
from langchain_community.document_loaders import PyPDFLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter

# Local embeddings (no API key needed)
from langchain_huggingface import HuggingFaceEmbeddings

# FAISS vector store
from langchain_community.vectorstores import FAISS

# Google Gemini LLM
from langchain_google_genai import ChatGoogleGenerativeAI

# LangChain chain & memory
from langchain.chains import ConversationalRetrievalChain
from langchain.memory import ConversationBufferWindowMemory

# Our custom prompts
from prompt_template import get_rag_prompt, get_condense_question_prompt

# Load environment variables from .env file
load_dotenv()


# ============================================================
# CONFIGURATION — loaded from .env with sensible defaults
# ============================================================

EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL", "sentence-transformers/all-MiniLM-L6-v2")
GEMINI_MODEL    = os.getenv("GEMINI_MODEL", "gemini-1.5-flash")
TOP_K           = int(os.getenv("TOP_K", "5"))
CHUNK_SIZE      = int(os.getenv("CHUNK_SIZE", "1000"))
CHUNK_OVERLAP   = int(os.getenv("CHUNK_OVERLAP", "200"))
GOOGLE_API_KEY  = os.getenv("GOOGLE_API_KEY", "")


# ============================================================
# STEP 1 & 2: LOAD AND SPLIT PDF
# ============================================================

def load_and_split_pdf(pdf_path: str) -> tuple[list, int]:
    """
    Loads a PDF from disk and splits it into overlapping chunks
    suitable for embedding.

    Args:
        pdf_path: Absolute path to the PDF file

    Returns:
        tuple:
          - chunks (list[Document]): Split document chunks
          - num_pages (int)        : Total pages in the PDF

    Raises:
        FileNotFoundError: If the PDF path doesn't exist
        ValueError: If the PDF is empty or unreadable
    """
    if not os.path.exists(pdf_path):
        raise FileNotFoundError(f"PDF not found at: {pdf_path}")

    # ----- Load PDF with PyPDFLoader -----
    # PyPDFLoader reads each page as a separate Document object.
    # It handles multi-page PDFs, images (skipped), and metadata.
    loader = PyPDFLoader(pdf_path)
    pages = loader.load()

    if not pages:
        raise ValueError("PDF appears to be empty or could not be read.")

    num_pages = len(pages)

    # ----- Split into overlapping chunks -----
    # RecursiveCharacterTextSplitter tries to split on:
    #   "\n\n" → paragraphs  (preferred split point)
    #   "\n"   → lines
    #   " "    → words
    #   ""     → characters  (last resort)
    # Overlap preserves context across chunk boundaries.
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
        length_function=len,
        separators=["\n\n", "\n", " ", ""],
    )
    chunks = splitter.split_documents(pages)

    if not chunks:
        raise ValueError("No text could be extracted from the PDF.")

    return chunks, num_pages


# ============================================================
# STEP 3: CREATE EMBEDDINGS + FAISS VECTOR STORE
# ============================================================

def build_vector_store(chunks: list) -> FAISS:
    """
    Converts document chunks into vector embeddings using a
    local HuggingFace sentence-transformer model and stores
    them in a FAISS index for fast similarity search.

    The embedding model runs locally — no API key required.
    First run downloads the model (~90 MB) to ~/.cache/huggingface.

    Args:
        chunks: List of LangChain Document objects (from split step)

    Returns:
        FAISS: In-memory FAISS vector store ready for retrieval

    Raises:
        ValueError: If chunks list is empty
    """
    if not chunks:
        raise ValueError("Cannot build vector store: chunks list is empty.")

    # ----- Initialize the local embedding model -----
    # model_kwargs: run on CPU (change to "cuda" if GPU available)
    # encode_kwargs: normalize vectors → cosine similarity
    embeddings = HuggingFaceEmbeddings(
        model_name=EMBEDDING_MODEL,
        model_kwargs={"device": "cpu"},
        encode_kwargs={"normalize_embeddings": True},
    )

    # ----- Build FAISS index from document chunks -----
    # FAISS.from_documents() embeds each chunk and adds it
    # to an in-memory flat L2 index (IndexFlatL2 by default).
    vector_store = FAISS.from_documents(
        documents=chunks,
        embedding=embeddings,
    )

    return vector_store


# ============================================================
# STEP 4: CREATE RETRIEVER
# ============================================================

def build_retriever(vector_store: FAISS):
    """
    Wraps the FAISS vector store in a LangChain retriever.

    Uses MMR (Maximal Marginal Relevance) search to balance
    between relevance and diversity in returned chunks,
    reducing redundant results.

    Args:
        vector_store: FAISS vector store

    Returns:
        VectorStoreRetriever: Configured retriever
    """
    retriever = vector_store.as_retriever(
        search_type="mmr",         # MMR reduces duplicate chunks
        search_kwargs={
            "k": TOP_K,            # Return top-k chunks
            "fetch_k": TOP_K * 3,  # Fetch more candidates for MMR to rerank
            "lambda_mult": 0.5,    # 0=max diversity, 1=max relevance
        },
    )
    return retriever


# ============================================================
# STEP 5: BUILD THE FULL RAG CHAIN
# ============================================================

def build_rag_chain(retriever) -> ConversationalRetrievalChain:
    """
    Assembles the complete RAG chain:
      retriever → LLM → answer

    Uses ConversationalRetrievalChain which:
      1. Rephrases follow-up questions using chat history
         (so "What about its side effects?" becomes a
          standalone question)
      2. Retrieves relevant chunks
      3. Passes chunks + question to the LLM with our
         strict grounding prompt

    Args:
        retriever: LangChain retriever (from build_retriever)

    Returns:
        ConversationalRetrievalChain: Ready-to-invoke chain

    Raises:
        ValueError: If GOOGLE_API_KEY is not set
    """
    if not GOOGLE_API_KEY:
        raise ValueError(
            "GOOGLE_API_KEY is not set. "
            "Please add it to your .env file.\n"
            "Get a free key at: https://aistudio.google.com/app/apikey"
        )

    # ----- Initialize Gemini LLM -----
    # temperature=0 → deterministic, grounded answers (no creativity)
    llm = ChatGoogleGenerativeAI(
        model=GEMINI_MODEL,
        google_api_key=GOOGLE_API_KEY,
        temperature=0,              # Deterministic — crucial for factual RAG
        max_output_tokens=1024,
        convert_system_message_to_human=True,  # Required for Gemini
    )

    # ----- Conversation Memory -----
    # Keeps the last 5 exchanges (10 messages) in memory.
    # Older messages are dropped to stay within context limits.
    memory = ConversationBufferWindowMemory(
        k=5,                             # Remember last 5 exchanges
        memory_key="chat_history",
        output_key="answer",
        return_messages=True,
    )

    # ----- Assemble the chain -----
    rag_chain = ConversationalRetrievalChain.from_llm(
        llm=llm,
        retriever=retriever,
        memory=memory,
        return_source_documents=True,    # Include retrieved chunks in result
        combine_docs_chain_kwargs={
            "prompt": get_rag_prompt(),  # Our strict grounding prompt
        },
        condense_question_prompt=get_condense_question_prompt(),
        verbose=False,                   # Set True to debug chain steps
    )

    return rag_chain


# ============================================================
# MAIN PIPELINE ENTRYPOINT
# ============================================================

def process_pdf(pdf_path: str) -> tuple:
    """
    Runs the complete document processing pipeline:
      PDF → chunks → embeddings → FAISS → retriever → chain

    Call this once per uploaded document. The returned chain
    is stateful (holds memory) so reuse it for the full session.

    Args:
        pdf_path: Absolute path to the uploaded PDF file

    Returns:
        tuple:
          - rag_chain   : ConversationalRetrievalChain (ready to query)
          - num_pages   : Total pages in PDF
          - num_chunks  : Number of text chunks created

    Raises:
        Exception: Propagates any error from sub-steps with context
    """
    # Step 1 & 2: Load and split
    chunks, num_pages = load_and_split_pdf(pdf_path)
    num_chunks = len(chunks)

    # Step 3: Embed + store in FAISS
    vector_store = build_vector_store(chunks)

    # Step 4: Build retriever
    retriever = build_retriever(vector_store)

    # Step 5: Build RAG chain
    rag_chain = build_rag_chain(retriever)

    return rag_chain, num_pages, num_chunks


def query_document(rag_chain: ConversationalRetrievalChain, question: str) -> dict:
    """
    Queries the RAG chain with a user question and returns
    the answer along with source document chunks.

    The chain automatically:
      - Rephrases follow-up questions using memory
      - Retrieves relevant chunks from FAISS
      - Generates a grounded answer using Gemini

    Args:
        rag_chain : The built ConversationalRetrievalChain
        question  : User's question string

    Returns:
        dict with keys:
          - "answer"           : LLM-generated answer string
          - "source_documents" : List of retrieved Document objects

    Raises:
        Exception: On LLM or retrieval errors
    """
    if not question or not question.strip():
        return {
            "answer": "Please enter a valid question.",
            "source_documents": [],
        }

    result = rag_chain.invoke({"question": question.strip()})

    return {
        "answer": result.get("answer", "Not found in document"),
        "source_documents": result.get("source_documents", []),
    }
