# ============================================================
# app.py
#
# Purpose: Streamlit UI for the RAG Chatbot.
# Run with: streamlit run app.py
#
# Features:
#   - PDF upload (single or multiple files)
#   - Processing button with progress feedback
#   - Chat interface with history
#   - Source citations (expandable per answer)
#   - Error handling with user-friendly messages
#   - Session state management
# ============================================================

import os
import time

import streamlit as st
from dotenv import load_dotenv

from rag_pipeline import process_pdf, query_document
from utils import (
    save_uploaded_file,
    cleanup_temp_file,
    clean_llm_response,
    display_sources_expander,
    validate_api_key,
    validate_uploaded_file,
)

# Load .env file for local development
load_dotenv()


# ============================================================
# PAGE CONFIGURATION — must be first Streamlit call
# ============================================================

st.set_page_config(
    page_title="DocChat — RAG Chatbot",
    page_icon="📚",
    layout="wide",
    initial_sidebar_state="expanded",
)


# ============================================================
# CUSTOM CSS — clean, professional look
# ============================================================

st.markdown(
    """
    <style>
        /* Main background */
        .stApp { background-color: #0f1117; }

        /* Chat message bubbles */
        .user-bubble {
            background: #1e3a5f;
            border-radius: 18px 18px 4px 18px;
            padding: 12px 16px;
            margin: 6px 0;
            color: #e8f4fd;
            font-size: 15px;
            max-width: 85%;
            margin-left: auto;
        }
        .assistant-bubble {
            background: #1a1d26;
            border: 1px solid #2d3748;
            border-radius: 18px 18px 18px 4px;
            padding: 12px 16px;
            margin: 6px 0;
            color: #e2e8f0;
            font-size: 15px;
            max-width: 92%;
        }

        /* Sidebar styling */
        [data-testid="stSidebar"] {
            background-color: #0d1017;
            border-right: 1px solid #1e2433;
        }

        /* Input box */
        .stTextInput > div > div > input {
            background-color: #1a1d26;
            color: #e2e8f0;
            border: 1px solid #2d3748;
            border-radius: 8px;
        }

        /* Status badges */
        .status-badge {
            display: inline-block;
            padding: 2px 10px;
            border-radius: 12px;
            font-size: 12px;
            font-weight: 600;
        }
        .badge-ready { background: #1a3326; color: #4ade80; border: 1px solid #166534; }
        .badge-waiting { background: #1e2433; color: #94a3b8; border: 1px solid #2d3748; }

        /* Metric cards */
        [data-testid="metric-container"] {
            background: #1a1d26;
            border: 1px solid #2d3748;
            border-radius: 8px;
            padding: 12px;
        }

        /* Dividers */
        hr { border-color: #2d3748; }

        /* Button overrides */
        .stButton > button {
            border-radius: 8px;
            font-weight: 600;
        }
    </style>
    """,
    unsafe_allow_html=True,
)


# ============================================================
# SESSION STATE INITIALIZATION
# ============================================================

def init_session_state():
    """
    Initialises all keys in st.session_state on first load.
    Subsequent runs skip already-set keys.
    """
    defaults = {
        "rag_chain": None,           # Active RAG chain (built after PDF processing)
        "messages": [],              # Chat history: list of {"role", "content", "sources"}
        "pdf_processed": False,      # Whether a PDF has been processed
        "num_pages": 0,
        "num_chunks": 0,
        "current_pdf_name": "",      # Track which PDF is loaded
        "processing": False,         # Guard against double-clicks
    }
    for key, value in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = value


init_session_state()


# ============================================================
# SIDEBAR — Upload & Configuration
# ============================================================

with st.sidebar:
    # App logo / title
    st.markdown(
        """
        <div style='text-align:center; padding: 16px 0 8px 0;'>
            <span style='font-size:40px;'>📚</span>
            <h2 style='color:#e2e8f0; margin:8px 0 2px 0;'>DocChat</h2>
            <p style='color:#64748b; font-size:13px; margin:0;'>
                RAG Chatbot · Answers from your document
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )
    st.divider()

    # ---- Status indicator ----
    if st.session_state.pdf_processed:
        st.markdown(
            f"<span class='status-badge badge-ready'>✓ Ready — {st.session_state.current_pdf_name}</span>",
            unsafe_allow_html=True,
        )
    else:
        st.markdown(
            "<span class='status-badge badge-waiting'>○ No document loaded</span>",
            unsafe_allow_html=True,
        )

    st.markdown("<br>", unsafe_allow_html=True)

    # ---- API Key input ----
    st.markdown("### 🔑 Google Gemini API Key")
    api_key_input = st.text_input(
        "API Key",
        value=os.getenv("GOOGLE_API_KEY", ""),
        type="password",
        placeholder="AIza...",
        help="Get a free key at https://aistudio.google.com/app/apikey",
        label_visibility="collapsed",
    )
    if api_key_input:
        os.environ["GOOGLE_API_KEY"] = api_key_input.strip()

    st.caption("🔒 Your key stays local — never sent to our servers.")
    st.divider()

    # ---- PDF Upload ----
    st.markdown("### 📄 Upload PDF(s)")
    uploaded_files = st.file_uploader(
        "Choose PDF file(s)",
        type=["pdf"],
        accept_multiple_files=True,   # Multiple PDF support
        label_visibility="collapsed",
        help="Upload one or more PDF files. Max 50 MB each.",
    )

    # ---- Process Button ----
    process_clicked = st.button(
        "⚡ Process Document(s)",
        use_container_width=True,
        disabled=not uploaded_files or not api_key_input,
        type="primary",
    )

    # ---- Document Stats (after processing) ----
    if st.session_state.pdf_processed:
        st.divider()
        st.markdown("### 📊 Document Stats")
        col1, col2 = st.columns(2)
        col1.metric("Pages", st.session_state.num_pages)
        col2.metric("Chunks", st.session_state.num_chunks)

    # ---- Reset button ----
    if st.session_state.pdf_processed:
        st.divider()
        if st.button("🔄 Load New Document", use_container_width=True):
            # Clear all state so the user starts fresh
            for key in ["rag_chain", "messages", "pdf_processed",
                        "num_pages", "num_chunks", "current_pdf_name"]:
                st.session_state[key] = (
                    None if key in ["rag_chain"] else
                    [] if key == "messages" else
                    False if key == "pdf_processed" else
                    0 if key in ["num_pages", "num_chunks"] else
                    ""
                )
            st.rerun()

    # ---- Settings / tips ----
    st.divider()
    with st.expander("⚙️ Tips & Settings"):
        st.markdown(
            """
            **For best results:**
            - Ask specific questions referencing content in your PDF.
            - Follow-up questions use conversation memory.
            - Answers include source page citations.
            - If unsure, ask: _"What topics does this document cover?"_

            **"Not found in document"** means:
            The answer isn't in the PDF — the bot won't guess.
            """
        )


# ============================================================
# MAIN CONTENT AREA
# ============================================================

st.markdown(
    """
    <h1 style='color:#e2e8f0; font-size:28px; margin-bottom:4px;'>
        📚 DocChat — RAG Document Assistant
    </h1>
    <p style='color:#64748b; font-size:14px; margin-top:0;'>
        Upload a PDF · Ask questions · Get answers grounded in your document
    </p>
    """,
    unsafe_allow_html=True,
)
st.divider()


# ============================================================
# PDF PROCESSING LOGIC
# ============================================================

if process_clicked and uploaded_files:
    # Validate API key first
    if not validate_api_key(api_key_input):
        st.error("❌ Please enter a valid Google Gemini API key in the sidebar.")
        st.stop()

    # Validate all files
    all_valid = True
    for f in uploaded_files:
        valid, err_msg = validate_uploaded_file(f)
        if not valid:
            st.error(f"❌ {f.name}: {err_msg}")
            all_valid = False

    if all_valid:
        # Reset state for new document set
        st.session_state.messages = []
        st.session_state.pdf_processed = False
        st.session_state.rag_chain = None

        # Build display name (single or multiple)
        if len(uploaded_files) == 1:
            display_name = uploaded_files[0].name
        else:
            display_name = f"{len(uploaded_files)} PDFs"

        # Processing status box
        status_box = st.empty()
        progress_bar = st.progress(0)

        temp_paths = []  # Track temp files to clean up

        try:
            with st.spinner(""):
                all_chunks = []
                total_pages = 0

                for idx, uploaded_file in enumerate(uploaded_files):
                    # Step 1: Save to temp file
                    status_box.info(
                        f"📂 [{idx+1}/{len(uploaded_files)}] Saving **{uploaded_file.name}**..."
                    )
                    progress_bar.progress(
                        int(10 + (idx / len(uploaded_files)) * 30)
                    )

                    tmp_path = save_uploaded_file(uploaded_file)
                    if not tmp_path:
                        st.error(f"❌ Could not save {uploaded_file.name}. Skipping.")
                        continue
                    temp_paths.append(tmp_path)

                    # Step 2: Load & split this PDF
                    status_box.info(
                        f"✂️ [{idx+1}/{len(uploaded_files)}] Splitting **{uploaded_file.name}** into chunks..."
                    )
                    progress_bar.progress(
                        int(40 + (idx / len(uploaded_files)) * 20)
                    )

                    from rag_pipeline import load_and_split_pdf
                    chunks, num_pages = load_and_split_pdf(tmp_path)
                    all_chunks.extend(chunks)
                    total_pages += num_pages

                # Step 3: Build single vector store from all chunks
                status_box.info(
                    "🧮 Creating embeddings with sentence-transformers (runs locally)..."
                )
                progress_bar.progress(65)

                from rag_pipeline import build_vector_store, build_retriever, build_rag_chain
                vector_store = build_vector_store(all_chunks)

                # Step 4: Retriever
                status_box.info("🔍 Configuring retriever...")
                progress_bar.progress(80)
                retriever = build_retriever(vector_store)

                # Step 5: RAG chain
                status_box.info("🤖 Connecting to Google Gemini...")
                progress_bar.progress(90)
                rag_chain = build_rag_chain(retriever)

                progress_bar.progress(100)
                time.sleep(0.3)

            # ---- Success ----
            st.session_state.rag_chain = rag_chain
            st.session_state.num_pages = total_pages
            st.session_state.num_chunks = len(all_chunks)
            st.session_state.pdf_processed = True
            st.session_state.current_pdf_name = display_name

            status_box.success(
                f"✅ **{display_name}** processed successfully! "
                f"({total_pages} pages · {len(all_chunks)} chunks) "
                f"Start asking questions below."
            )
            progress_bar.empty()
            time.sleep(1.5)
            st.rerun()

        except ValueError as e:
            status_box.error(f"❌ Configuration error: {e}")
            progress_bar.empty()

        except Exception as e:
            status_box.error(f"❌ Processing failed: {e}")
            progress_bar.empty()
            st.exception(e)  # Show full traceback in dev mode

        finally:
            # Always clean up temp files
            for p in temp_paths:
                cleanup_temp_file(p)


# ============================================================
# WELCOME SCREEN — shown before any PDF is loaded
# ============================================================

if not st.session_state.pdf_processed:
    st.markdown(
        """
        <div style='text-align:center; padding:60px 20px;'>
            <div style='font-size:72px;'>📄</div>
            <h2 style='color:#94a3b8; margin:16px 0 8px 0;'>No document loaded yet</h2>
            <p style='color:#475569; max-width:480px; margin:0 auto; font-size:15px;'>
                Upload a PDF in the left panel and click
                <strong style='color:#60a5fa;'>⚡ Process Document(s)</strong>
                to begin. The chatbot will only answer from your document.
            </p>
            <br><br>
            <div style='display:flex; gap:24px; justify-content:center; flex-wrap:wrap;'>
                <div style='background:#1a1d26; border:1px solid #2d3748; border-radius:12px;
                            padding:20px; max-width:200px;'>
                    <div style='font-size:28px;'>🔍</div>
                    <h4 style='color:#e2e8f0; margin:8px 0 4px 0;'>Grounded Answers</h4>
                    <p style='color:#64748b; font-size:13px; margin:0;'>
                        Only answers from your PDF. No hallucinations.
                    </p>
                </div>
                <div style='background:#1a1d26; border:1px solid #2d3748; border-radius:12px;
                            padding:20px; max-width:200px;'>
                    <div style='font-size:28px;'>📌</div>
                    <h4 style='color:#e2e8f0; margin:8px 0 4px 0;'>Source Citations</h4>
                    <p style='color:#64748b; font-size:13px; margin:0;'>
                        See exactly which page each answer came from.
                    </p>
                </div>
                <div style='background:#1a1d26; border:1px solid #2d3748; border-radius:12px;
                            padding:20px; max-width:200px;'>
                    <div style='font-size:28px;'>💬</div>
                    <h4 style='color:#e2e8f0; margin:8px 0 4px 0;'>Conversation Memory</h4>
                    <p style='color:#64748b; font-size:13px; margin:0;'>
                        Ask follow-up questions naturally.
                    </p>
                </div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )
    st.stop()


# ============================================================
# CHAT INTERFACE — shown after PDF is processed
# ============================================================

# ---- Render existing chat history ----
chat_container = st.container()

with chat_container:
    if not st.session_state.messages:
        st.markdown(
            f"""
            <div style='text-align:center; padding:32px 0;'>
                <p style='color:#64748b; font-size:15px;'>
                    ✅ <strong style='color:#4ade80;'>{st.session_state.current_pdf_name}</strong>
                    is ready. Ask any question below.
                </p>
            </div>
            """,
            unsafe_allow_html=True,
        )

    for message in st.session_state.messages:
        role = message["role"]
        content = message["content"]
        sources = message.get("sources", [])

        if role == "user":
            with st.chat_message("user", avatar="🙋"):
                st.markdown(content)
        else:
            with st.chat_message("assistant", avatar="🤖"):
                st.markdown(content)
                # Show source citations if available
                if sources:
                    display_sources_expander(sources)


# ---- Chat input ----
user_question = st.chat_input(
    placeholder="Ask a question about your document...",
    disabled=not st.session_state.pdf_processed,
)


# ============================================================
# HANDLE NEW USER QUESTION
# ============================================================

if user_question and st.session_state.rag_chain:
    # Add user message to history
    st.session_state.messages.append(
        {"role": "user", "content": user_question, "sources": []}
    )

    # Display user message immediately
    with st.chat_message("user", avatar="🙋"):
        st.markdown(user_question)

    # Generate answer with loading indicator
    with st.chat_message("assistant", avatar="🤖"):
        with st.spinner("🔍 Searching document and generating answer..."):
            try:
                result = query_document(st.session_state.rag_chain, user_question)
                answer = clean_llm_response(result["answer"])
                source_docs = result["source_documents"]

            except Exception as e:
                answer = f"❌ An error occurred while generating the answer: {str(e)}"
                source_docs = []

        st.markdown(answer)

        # Show sources if answer was found
        if source_docs and "Not found in document" not in answer:
            display_sources_expander(source_docs)

    # Persist assistant message to session history
    st.session_state.messages.append(
        {
            "role": "assistant",
            "content": answer,
            "sources": source_docs,
        }
    )


# ============================================================
# FOOTER
# ============================================================

st.divider()
st.markdown(
    """
    <div style='text-align:center; color:#374151; font-size:12px; padding:8px 0;'>
        DocChat · Built with LangChain · FAISS · HuggingFace · Google Gemini · Streamlit
    </div>
    """,
    unsafe_allow_html=True,
)
