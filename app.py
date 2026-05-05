"""
app.py — Smart Document Q&A Chatbot
=====================================
A Streamlit-based web application for document Q&A powered by
OpenAI LLM and FAISS vector search.

Run with: streamlit run app.py
"""

import streamlit as st
import time
import pandas as pd
from dotenv import load_dotenv

# Import project modules
from src.data_loader import load_document
from src.preprocessing import clean_text, chunk_text, get_document_stats
from src.embeddings import create_vector_store
from src.retriever import get_relevant_chunks, format_context
from src.llm_handler import get_llm, generate_answer

# Load environment variables
load_dotenv()


# ============================================================================
# PAGE CONFIGURATION
# ============================================================================

st.set_page_config(
    page_title="Smart Document Q&A Chatbot",
    page_icon="📄",
    layout="wide",
    initial_sidebar_state="expanded",
)


# ============================================================================
# CUSTOM CSS — Premium Dark Theme
# ============================================================================

st.markdown("""
<style>
    /* ---- Import Google Font ---- */
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&display=swap');

    /* ---- Global ---- */
    .stApp {
        font-family: 'Inter', sans-serif;
    }

    /* ---- Hero Header ---- */
    .hero-header {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        padding: 2rem 2.5rem;
        border-radius: 16px;
        margin-bottom: 2rem;
        text-align: center;
        box-shadow: 0 10px 40px rgba(102, 126, 234, 0.3);
    }
    .hero-header h1 {
        color: white;
        font-size: 2.2rem;
        font-weight: 700;
        margin: 0;
        letter-spacing: -0.5px;
    }
    .hero-header p {
        color: rgba(255, 255, 255, 0.85);
        font-size: 1.05rem;
        margin-top: 0.5rem;
        font-weight: 300;
    }

    /* ---- Stat Cards ---- */
    .stat-card {
        background: linear-gradient(135deg, rgba(102, 126, 234, 0.1), rgba(118, 75, 162, 0.1));
        border: 1px solid rgba(102, 126, 234, 0.2);
        border-radius: 12px;
        padding: 1rem 1.2rem;
        text-align: center;
        transition: transform 0.2s ease, box-shadow 0.2s ease;
    }
    .stat-card:hover {
        transform: translateY(-2px);
        box-shadow: 0 6px 20px rgba(102, 126, 234, 0.15);
    }
    .stat-card .stat-value {
        font-size: 1.8rem;
        font-weight: 700;
        color: #667eea;
    }
    .stat-card .stat-label {
        font-size: 0.8rem;
        font-weight: 500;
        text-transform: uppercase;
        letter-spacing: 0.5px;
        opacity: 0.7;
        margin-top: 0.2rem;
    }

    /* ---- Chat Bubbles ---- */
    .user-msg {
        background: linear-gradient(135deg, #667eea, #764ba2);
        color: white;
        padding: 1rem 1.3rem;
        border-radius: 18px 18px 4px 18px;
        margin: 0.5rem 0;
        max-width: 85%;
        margin-left: auto;
        font-size: 0.95rem;
        line-height: 1.5;
        box-shadow: 0 4px 15px rgba(102, 126, 234, 0.25);
    }
    .bot-msg {
        background: rgba(102, 126, 234, 0.08);
        border: 1px solid rgba(102, 126, 234, 0.15);
        padding: 1rem 1.3rem;
        border-radius: 18px 18px 18px 4px;
        margin: 0.5rem 0;
        max-width: 85%;
        font-size: 0.95rem;
        line-height: 1.6;
    }

    /* ---- Source Chunk Cards ---- */
    .source-card {
        background: rgba(102, 126, 234, 0.05);
        border-left: 3px solid #667eea;
        padding: 0.8rem 1rem;
        border-radius: 0 8px 8px 0;
        margin: 0.4rem 0;
        font-size: 0.85rem;
        line-height: 1.5;
    }
    .source-label {
        font-weight: 600;
        color: #667eea;
        font-size: 0.75rem;
        text-transform: uppercase;
        letter-spacing: 0.5px;
        margin-bottom: 0.3rem;
    }

    /* ---- Sidebar Styling ---- */
    section[data-testid="stSidebar"] {
        border-right: 1px solid rgba(102, 126, 234, 0.15);
    }
    section[data-testid="stSidebar"] .stMarkdown h3 {
        color: #667eea;
    }

    /* ---- Footer ---- */
    .footer {
        text-align: center;
        padding: 1.5rem;
        opacity: 0.5;
        font-size: 0.8rem;
        margin-top: 3rem;
    }

    /* ---- Hide default Streamlit elements ---- */
    #MainMenu {visibility: hidden;}
    footer {visibility: hidden;}
</style>
""", unsafe_allow_html=True)


# ============================================================================
# SESSION STATE INITIALIZATION
# ============================================================================

def init_session_state():
    """Initialize all session state variables."""
    defaults = {
        "vector_store": None,
        "chunks": [],
        "chat_history": [],
        "document_stats": None,
        "document_name": None,
        "doc_processed": False,
    }
    for key, value in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = value

init_session_state()


# ============================================================================
# SIDEBAR
# ============================================================================

with st.sidebar:
    st.markdown("### ⚙️ Configuration")
    st.markdown("---")

    # API Key Input
    api_key_input = st.text_input(
        "🔑 OpenAI API Key",
        type="password",
        placeholder="sk-...",
        help="Enter your OpenAI API key. It will NOT be stored or logged.",
    )

    st.markdown("---")

    # File Upload
    st.markdown("### 📁 Upload Document")
    uploaded_file = st.file_uploader(
        "Choose a PDF or TXT file",
        type=["pdf", "txt"],
        help="Upload a document to ask questions about its content.",
    )

    st.markdown("---")

    # Retrieval Settings
    st.markdown("### 🔧 Retrieval Settings")
    top_k = st.slider(
        "Top-K Chunks",
        min_value=1,
        max_value=10,
        value=5,
        help="Number of relevant text chunks to retrieve. Higher values provide more context but may include less relevant information.",
    )

    # Prompt Style
    use_structured = st.toggle(
        "📊 Structured Analysis Mode",
        value=False,
        help="Enable structured responses with Answer, Evidence, and Confidence rating.",
    )

    # Show Sources
    show_sources = st.toggle(
        "📑 Show Source Chunks",
        value=True,
        help="Display the retrieved document chunks below each answer.",
    )

    st.markdown("---")

    # Clear Chat
    if st.button("🗑️ Clear Chat History", use_container_width=True):
        st.session_state.chat_history = []
        st.rerun()

    # Reset Document
    if st.button("📄 Reset Document", use_container_width=True):
        st.session_state.vector_store = None
        st.session_state.chunks = []
        st.session_state.document_stats = None
        st.session_state.document_name = None
        st.session_state.doc_processed = False
        st.session_state.chat_history = []
        st.rerun()


# ============================================================================
# HERO HEADER
# ============================================================================

st.markdown("""
<div class="hero-header">
    <h1>📄 Smart Document Q&A Chatbot</h1>
    <p>Upload a document and ask questions — get accurate, context-aware answers powered by AI</p>
</div>
""", unsafe_allow_html=True)


# ============================================================================
# DOCUMENT PROCESSING
# ============================================================================

def process_document(file, api_key: str = None):
    """Process the uploaded document: extract → clean → chunk → embed."""
    progress = st.progress(0, text="📖 Loading document...")

    try:
        # Step 1: Load document
        raw_text = load_document(file)
        progress.progress(25, text="🧹 Cleaning text...")

        # Step 2: Clean text
        cleaned_text = clean_text(raw_text)
        progress.progress(40, text="✂️ Chunking text...")

        # Step 3: Chunk text
        chunks = chunk_text(cleaned_text, chunk_size=1000, chunk_overlap=200)
        progress.progress(60, text="🧮 Generating embeddings...")

        # Step 4: Get document stats
        stats = get_document_stats(cleaned_text, chunks)

        # Step 5: Create vector store
        vector_store = create_vector_store(chunks, api_key=api_key)
        progress.progress(100, text="✅ Document processed successfully!")

        time.sleep(0.5)
        progress.empty()

        return vector_store, chunks, stats

    except Exception as e:
        progress.empty()
        raise e


# Handle file upload
if uploaded_file is not None:
    # Check if this is a new file or the same one
    if st.session_state.document_name != uploaded_file.name:
        api_key = api_key_input if api_key_input else None

        try:
            with st.spinner("Processing document..."):
                vector_store, chunks, stats = process_document(
                    uploaded_file, api_key=api_key
                )

            # Store in session state
            st.session_state.vector_store = vector_store
            st.session_state.chunks = chunks
            st.session_state.document_stats = stats
            st.session_state.document_name = uploaded_file.name
            st.session_state.doc_processed = True
            st.session_state.chat_history = []  # Reset chat for new document

            st.success(f"✅ **{uploaded_file.name}** processed successfully!")

        except Exception as e:
            st.error(f"❌ Error processing document: {str(e)}")
            st.session_state.doc_processed = False


# ============================================================================
# DOCUMENT STATS
# ============================================================================

if st.session_state.doc_processed and st.session_state.document_stats:
    stats = st.session_state.document_stats

    col1, col2, col3, col4 = st.columns(4)

    with col1:
        st.markdown(f"""
        <div class="stat-card">
            <div class="stat-value">{stats['total_words']:,}</div>
            <div class="stat-label">Words</div>
        </div>
        """, unsafe_allow_html=True)

    with col2:
        st.markdown(f"""
        <div class="stat-card">
            <div class="stat-value">{stats['total_chunks']}</div>
            <div class="stat-label">Chunks</div>
        </div>
        """, unsafe_allow_html=True)

    with col3:
        st.markdown(f"""
        <div class="stat-card">
            <div class="stat-value">{stats['avg_chunk_size']}</div>
            <div class="stat-label">Avg Chunk Size</div>
        </div>
        """, unsafe_allow_html=True)

    with col4:
        st.markdown(f"""
        <div class="stat-card">
            <div class="stat-value">📄</div>
            <div class="stat-label">{st.session_state.document_name}</div>
        </div>
        """, unsafe_allow_html=True)

    st.markdown("<br>", unsafe_allow_html=True)


# ============================================================================
# CHAT HISTORY DISPLAY
# ============================================================================

if st.session_state.chat_history:
    for entry in st.session_state.chat_history:
        # User message
        st.markdown(
            f'<div class="user-msg">🧑 {entry["question"]}</div>',
            unsafe_allow_html=True,
        )

        # Bot response
        st.markdown(
            f'<div class="bot-msg">🤖 {entry["answer"]}</div>',
            unsafe_allow_html=True,
        )

        # Source chunks (if enabled and available)
        if show_sources and entry.get("sources"):
            with st.expander(f"📑 View Source Chunks ({len(entry['sources'])} retrieved)", expanded=False):
                for i, (chunk_text_content, score) in enumerate(entry["sources"], 1):
                    st.markdown(
                        f'<div class="source-card">'
                        f'<div class="source-label">Source {i} — Relevance Score: {score}</div>'
                        f'{chunk_text_content}'
                        f'</div>',
                        unsafe_allow_html=True,
                    )

    st.markdown("---")


# ============================================================================
# QUESTION INPUT & ANSWER GENERATION
# ============================================================================

if st.session_state.doc_processed:
    question = st.chat_input(
        "💬 Ask a question about your document...",
    )

    if question:
        api_key = api_key_input if api_key_input else None

        with st.spinner("🔍 Searching document and generating answer..."):
            try:
                # Step 1: Retrieve relevant chunks
                chunks_with_scores = get_relevant_chunks(
                    st.session_state.vector_store, question, k=top_k
                )
                chunk_texts = [text for text, score in chunks_with_scores]
                context = format_context(chunk_texts)

                # Step 2: Generate answer
                llm = get_llm(api_key=api_key)
                answer = generate_answer(
                    llm, context, question, use_structured=use_structured
                )

                # Step 3: Store in chat history
                st.session_state.chat_history.append({
                    "question": question,
                    "answer": answer,
                    "sources": chunks_with_scores,
                    "top_k": top_k,
                })

                # Rerun to display the new chat entry
                st.rerun()

            except Exception as e:
                st.error(f"❌ Error: {str(e)}")

else:
    # Show instructions when no document is loaded
    st.markdown("---")

    col_left, col_center, col_right = st.columns([1, 2, 1])
    with col_center:
        st.markdown("""
        <div style="text-align: center; padding: 3rem 1rem; opacity: 0.7;">
            <p style="font-size: 3rem; margin-bottom: 1rem;">📤</p>
            <h3>Upload a Document to Get Started</h3>
            <p>Upload a PDF or TXT file using the sidebar, then ask questions about its content.</p>
            <br>
            <p style="font-size: 0.85rem;">
                <strong>Supported formats:</strong> PDF (.pdf), Text (.txt)<br>
                <strong>Tip:</strong> Make sure to enter your OpenAI API key in the sidebar.
            </p>
        </div>
        """, unsafe_allow_html=True)


# ============================================================================
# SAMPLE QUERIES SECTION
# ============================================================================

if st.session_state.doc_processed and not st.session_state.chat_history:
    st.markdown("---")
    st.markdown("### 💡 Try These Sample Questions")

    sample_cols = st.columns(3)
    sample_queries = [
        "What is the main topic of this document?",
        "Summarize the key points discussed.",
        "What conclusions does the document draw?",
    ]

    for i, (col, query) in enumerate(zip(sample_cols, sample_queries)):
        with col:
            st.info(f"*\"{query}\"*")


# ============================================================================
# CHAT HISTORY TABLE (Enhancement)
# ============================================================================

if st.session_state.chat_history:
    with st.expander("📊 Chat History Summary", expanded=False):
        history_data = []
        for i, entry in enumerate(st.session_state.chat_history, 1):
            history_data.append({
                "#": i,
                "Question": entry["question"][:80] + ("..." if len(entry["question"]) > 80 else ""),
                "Answer Preview": entry["answer"][:100] + ("..." if len(entry["answer"]) > 100 else ""),
                "Chunks Retrieved": entry.get("top_k", top_k),
            })

        df = pd.DataFrame(history_data)
        st.dataframe(df, use_container_width=True, hide_index=True)


# ============================================================================
# FOOTER
# ============================================================================

st.markdown("""
<div class="footer">
    Built with ❤️ using Streamlit • LangChain • OpenAI • FAISS<br>
    Smart Document Q&A Chatbot — Your intelligent document assistant
</div>
""", unsafe_allow_html=True)
