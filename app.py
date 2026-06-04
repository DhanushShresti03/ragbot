"""
Upwork API Technical Support AI Bot
====================================
A RAG (Retrieval-Augmented Generation) system that answers developer
questions about the Upwork API using documentation as the knowledge base.

Architecture:
  1. Ingest PDF documentation → extract raw text
  2. Chunk text (500 chars, 50-char overlap) → LangChain Documents
  3. Embed chunks with a local sentence-transformer model → FAISS index
  4. At query time: embed the question, retrieve top-3 chunks, build prompt
  5. Send prompt to DeepInfra-hosted Meta-Llama via OpenAI-compatible API
  6. Render answer + source snippets + latency in Streamlit
"""

import os
import time
import textwrap

import streamlit as st
from dotenv import load_dotenv

# LangChain document loaders and splitters
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter

# Local embedding model (runs entirely on CPU — no API key needed)
from langchain_huggingface import HuggingFaceEmbeddings

# FAISS vector store wrapper
from langchain_community.vectorstores import FAISS

# OpenAI-compatible client — DeepInfra exposes the same interface
from openai import OpenAI

# ─────────────────────────────────────────────
# 0.  Load environment variables from .env
# ─────────────────────────────────────────────
load_dotenv()  # reads .env file in the current directory (if present)

DEEPINFRA_API_KEY = os.getenv("DEEPINFRA_API_KEY")
DEEPINFRA_BASE_URL = os.getenv(
    "DEEPINFRA_BASE_URL", "https://api.deepinfra.com/v1/openai"
)
LLM_MODEL = os.getenv(
    "LLM_MODEL", "meta-llama/Meta-Llama-3.1-8B-Instruct-Turbo"
)
PDF_PATH = os.getenv("PDF_PATH", "API_Documentation_Partial.pdf")
EMBEDDING_MODEL = os.getenv(
    "EMBEDDING_MODEL", "sentence-transformers/all-MiniLM-L6-v2"
)

# Chunking hyper-parameters (from assignment spec)
CHUNK_SIZE = 2000      # characters per chunk
CHUNK_OVERLAP = 200     # overlap between consecutive chunks
TOP_K = 5              # number of chunks to retrieve per query


# ─────────────────────────────────────────────
# A1 · Data Ingestion
# ─────────────────────────────────────────────
def load_pdf(path: str):
    """
    Load every page of the PDF as a LangChain Document.
    PyPDFLoader uses pypdf under the hood; each page becomes
    one Document with metadata={'source': path, 'page': N}.
    """
    loader = PyPDFLoader(path)
    pages = loader.load()  # list[Document]
    return pages


def sanity_check(pages: list) -> str:
    """
    Print total character count and a short sample so we can verify
    the file was read correctly (Part A1 requirement).
    """
    full_text = " ".join(p.page_content for p in pages)
    total_chars = len(full_text)
    sample = full_text[:300].replace("\n", " ")
    report = (
        f"✅ PDF loaded successfully.\n"
        f"   • Pages     : {len(pages)}\n"
        f"   • Total chars: {total_chars:,}\n"
        f"   • Sample    : {sample}…"
    )
    return report, full_text


# ─────────────────────────────────────────────
# A2 · Document Chunking
# ─────────────────────────────────────────────
def chunk_documents(pages: list):
    """
    Split raw pages into overlapping chunks.

    Why overlap matters for code snippets
    ──────────────────────────────────────
    A technical snippet (e.g. a curl command or JSON block) may be split
    right in the middle of a parameter name or closing brace.  The 50-char
    overlap ensures the *boundary context* of a chunk appears at the
    *start* of the next chunk, so a retrieval query that matches either
    half of the snippet will pull a chunk that contains the complete,
    understandable piece of code rather than a truncated fragment.

    RecursiveCharacterTextSplitter tries to break on '\n\n', '\n', ' '
    (in that order) before falling back to a hard character cut, which
    keeps natural paragraph/sentence boundaries wherever possible.
    """
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
        length_function=len,       # count raw characters (not tokens)
        add_start_index=True,      # stores char offset in metadata
    )
    chunks = splitter.split_documents(pages)
    return chunks


# ─────────────────────────────────────────────
# A3 · Vector Storage  (cached in Streamlit session)
# ─────────────────────────────────────────────
@st.cache_resource(show_spinner="⚙️ Building vector index (first run only)…")
def build_vector_store(pdf_path: str):
    """
    Full ingestion pipeline — runs once per Streamlit session.
    @st.cache_resource means the FAISS index stays in memory across
    re-runs so we don't re-embed on every user interaction.

    Steps:
      1. Load PDF pages
      2. Sanity-check the raw text
      3. Chunk into overlapping segments
      4. Embed with a local sentence-transformer (no internet call at
         query time — model weights are cached after first download)
      5. Build an in-memory FAISS index from the embeddings
    """
    pages = load_pdf(pdf_path)
    report, _ = sanity_check(pages)
    # Print to terminal (visible when running `streamlit run app.py`)
    print("\n" + report + "\n")

    chunks = chunk_documents(pages)
    print(f"   • Chunks created: {len(chunks)}")

    # Local embedding model — runs on CPU, no external API needed
    embedder = HuggingFaceEmbeddings(model_name=EMBEDDING_MODEL)

    # FAISS.from_documents embeds every chunk and stores the vectors
    # in an L2-index held entirely in RAM (no disk persistence needed
    # for this assignment, though FAISS.save_local / load_local exist)
    vector_store = FAISS.from_documents(chunks, embedder)

    return vector_store, report, len(chunks)


# ─────────────────────────────────────────────
# B1 · Semantic Retrieval
# ─────────────────────────────────────────────
def retrieve_chunks(query: str, vector_store) -> list:
    """
    Embed the user query with the *same* model used at index time, then
    perform an approximate-nearest-neighbour search in FAISS.
    Returns the top-K Document objects whose embeddings are closest
    (smallest L2 distance) to the query embedding.
    """
    results = vector_store.similarity_search(query, k=TOP_K)
    return results  # list[Document]


# ─────────────────────────────────────────────
# B2 · Prompting + API Integration
# ─────────────────────────────────────────────
SYSTEM_PROMPT = """You are a Senior Upwork API Consultant. 

IMPORTANT: Answer the question using the context below. The context may contain partial information - piece it together to form a complete answer.

If you can find ANY relevant information in the context, use it to answer.
Only say you cannot find the information if the context has absolutely nothing related to the question.

Be concise and direct."""


def build_prompt_messages(query: str, chunks: list) -> list:
    """
    Construct the message list for the chat-completion API.

    The context is injected directly into the *user* message (rather
    than the system message) because some smaller models pay more
    attention to the human turn.  The system message sets the persona
    and hallucination-guard rules.

    Format:
      [system]  → persona + rules
      [user]    → CONTEXT block + QUESTION
    """
    context_text = "\n\n---\n\n".join(
        f"[Chunk {i+1}]\n{doc.page_content}" for i, doc in enumerate(chunks)
    )
    user_message = (
        f"CONTEXT (retrieved from Upwork API documentation):\n"
        f"{context_text}\n\n"
        f"QUESTION: {query}"
    )
    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user",   "content": user_message},
    ]


def call_llm(messages: list) -> tuple[str, float]:
    """
    Send the message list to the DeepInfra-hosted Llama model via the
    OpenAI-compatible endpoint.  Returns (answer_text, latency_seconds).

    The OpenAI client is pointed at DeepInfra's base URL; from that
    point the call is identical to calling the official OpenAI API.
    Temperature=0.1 keeps answers factual and reduces randomness.
    """
    if not DEEPINFRA_API_KEY:
        raise ValueError(
            "DEEPINFRA_API_KEY is not set. "
            "Add it to your .env file or export it as an environment variable."
        )

    client = OpenAI(
        api_key=DEEPINFRA_API_KEY,
        base_url=DEEPINFRA_BASE_URL,
    )

    start = time.perf_counter()
    response = client.chat.completions.create(
        model=LLM_MODEL,
        messages=messages,
        temperature=0.1,   # low temperature → more deterministic, less hallucination
        max_tokens=512,    # sufficient for concise technical answers
    )
    latency = time.perf_counter() - start

    answer = response.choices[0].message.content.strip()
    return answer, latency


# ─────────────────────────────────────────────
# Full RAG pipeline (wires A→B together)
# ─────────────────────────────────────────────
def rag_query(query: str, vector_store) -> dict:
    """
    End-to-end RAG call:
      retrieve → build prompt → call LLM → return structured result
    """
    chunks   = retrieve_chunks(query, vector_store)
    messages = build_prompt_messages(query, chunks)
    answer, latency = call_llm(messages)
    return {
        "answer":  answer,
        "sources": chunks,
        "latency": latency,
    }


# ─────────────────────────────────────────────
# B3 · Streamlit UI
# ─────────────────────────────────────────────
def main():
    st.set_page_config(
        page_title="Upwork API Support Bot",
        page_icon="🤖",
        layout="wide",
    )

    # ── Header ──────────────────────────────────────────────────────
    st.title("🤖 Upwork API Technical Support Bot")
    st.caption(
        "Powered by RAG · Meta-Llama 3.1 8B (DeepInfra) · "
        "FAISS · sentence-transformers"
    )
    st.divider()

    # ── Sidebar: configuration & ingestion info ──────────────────────
    with st.sidebar:
        st.header("📋 Frequently Asked Questions")
        eval_qs = [
            "What is the specific request-per-second rate limit for the Upwork API, and is it enforced per Key or per IP?"
            "How long is an OAuth access token valid for?",
            "Can I use a Client Credentials Grant to access a user's private contract details?",
        ]
        for i, q in enumerate(eval_qs, 1):
            if st.button(f"Q{i}", help=q, use_container_width=True):
                st.session_state["prefill"] = q

    # ── Build / load vector store ────────────────────────────────────
    try:
        vector_store, ingest_report, n_chunks = build_vector_store(PDF_PATH)
    except FileNotFoundError:
        st.error(
            f"📄 PDF not found at `{PDF_PATH}`. "
            "Set the correct path in your `.env` file (PDF_PATH=…) "
            "and restart the app."
        )
        st.stop()


    # ── Chat input ───────────────────────────────────────────────────
    if "prefill" in st.session_state:
        st.session_state["query_input"] = st.session_state.pop("prefill")

    query = st.text_area(
        "💬 Ask a question about the Upwork API:",
        value=st.session_state.get("query_input", ""),
        height=100,
        placeholder="e.g. How do I obtain an OAuth2 access token?",
        key="query_input",
    )

    ask_btn = st.button("🔍 Ask", type="primary", use_container_width=False)

    # ── Answer rendering ─────────────────────────────────────────────
    if ask_btn and query.strip():
        with st.spinner("🔎 Retrieving relevant docs & querying LLM…"):
            try:
                result = rag_query(query.strip(), vector_store)
            except ValueError as e:
                st.error(str(e))
                st.stop()
            except Exception as e:
                st.error(f"API call failed: {e}")
                st.stop()

        # ── Answer box ──────────────────────────────────────────────
        st.subheader("📝 Answer")
        st.markdown(result["answer"])

        # ── Latency badge ────────────────────────────────────────────
        st.metric(
            label="⏱ API Response Time",
            value=f"{result['latency']:.2f} s",
        )

        # ── Sources section ──────────────────────────────────────────
        st.subheader("📚 Sources")
        st.caption(
            f"Top {TOP_K} chunks retrieved from the FAISS index "
            "(most relevant first):"
        )
        for i, doc in enumerate(result["sources"], 1):
            page_num = doc.metadata.get("page", "?")
            char_off = doc.metadata.get("start_index", "?")
            with st.expander(
                f"Chunk {i} · PDF page {page_num} · char offset {char_off}",
                expanded=(i == 1),   # auto-open the top chunk
            ):
                st.text(textwrap.fill(doc.page_content, width=90))

    elif ask_btn:
        st.warning("Please enter a question before clicking Ask.")


if __name__ == "__main__":
    main()
