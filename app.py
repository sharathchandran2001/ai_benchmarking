import streamlit as st
import ollama
from rerankers import Reranker
import time
import os

# --- CRITICAL: MUST BE THE FIRST STREAMLIT COMMAND ---
st.set_page_config(page_title="RAG Lab 2026", layout="wide")

# --- 1. DATASET ---
# DOCUMENTS = [
#     "ColBERT uses 'late interaction' to match queries with documents at the token level for high precision.",
#     "Standard RAG relies on coarse vector embeddings, which can miss specific technical details.",
#     "Reranking filters a large pool of documents to find the most relevant context for the LLM.",
#     "Ollama runs models like Llama 3.2 locally, ensuring your benchmarking data is private.",
#     "Benchmarking is the only way to move from 'vibe-based' AI to data-driven engineering.",
#     "Cross-encoders (like BGE) look at the query and document simultaneously for maximum accuracy."
# ]

DOCUMENTS = [
    "Project Aether utilizes a specialized retrieval method known as 'Late Interaction'.",
    "Late Interaction models compute token-level similarity scores rather than document-level embeddings.",
    "Models that focus on token-level similarity, such as ColBERT, significantly reduce semantic noise.",
    "By reducing semantic noise, a system can achieve higher precision in technical RAG benchmarks.",
    "The 2026 AI Lab benchmark was won by a system called Project Aether because of its high precision scores."
]

# --- 2. THE ENGINE ROOM ---
@st.cache_resource
def load_reranker():
    try:
        # High precision choice
        return Reranker("colbert", device="cpu")
    except Exception as e:
        # Windows-stable fallback
        return Reranker("cross-encoder", model_name="BAAI/bge-reranker-base", device="cpu")

# Now we call the cached loader AFTER set_page_config
reranker_model = load_reranker()

def retrieve_plain(query):
    # Keyword-based baseline (The 'Control')
    q_tokens = set(query.lower().split())
    matches = [(len(q_tokens & set(d.lower().split())), d) for d in DOCUMENTS]
    matches.sort(key=lambda x: x[0], reverse=True)
    return [d for score, d in matches[:2]]

# def retrieve_rerank(query):
#     # Advanced Reranking (The 'Variable')
#     results = reranker_model.rerank(query=query, docs=DOCUMENTS)
#     return [res.text for res in results.top_k(2)]

def retrieve_rerank(query):
    # Advanced Reranking (The 'Variable')
    # Use .rank() instead of .rerank()
    results = reranker_model.rank(query=query, docs=DOCUMENTS)
    return [res.text for res in results.top_k(2)]

def call_llm(query, context):
    context_str = "\n".join([f"- {c}" for c in context])
    prompt = f"Using ONLY the context below, answer the question.\n\nContext:\n{context_str}\n\nQuestion: {query}"
    
    start_time = time.time()
    try:
        response = ollama.chat(model='llama3.2', messages=[{'role': 'user', 'content': prompt}])
        return response['message']['content'], time.time() - start_time
    except Exception as e:
        return f"Ollama Error: Ensure 'llama3.2' is pulled. Error: {e}", 0

# --- 3. UI LAYOUT ---
st.title("🔬 From Vibes to Verifiable Metrics")
st.markdown("A Scientific Benchmarking Lab for RAG Architectures.")

# user_query = st.text_input("Test Hypothesis:", placeholder="How does late interaction work?")
user_query = st.text_input("Test Hypothesis:", placeholder="Why did Project Aether win the 2026 AI Lab benchmark?")


if st.button("Run Experiment") and user_query:
    col1, col2 = st.columns(2)
    
    # Lab A: Plain
    with col1:
        st.header("Plain RAG (Control)")
        ctx = retrieve_plain(user_query)
        ans, lat = call_llm(user_query, ctx)
        st.write(f"**Response:** {ans}")
        st.divider()
        st.metric("Latency", f"{lat:.2f}s")
        st.caption(f"Top Source: {ctx[0][:60]}...")

    # Lab B: Reranked
    with col2:
        st.header("Advanced Rerank (Variable)")
        ctx = retrieve_rerank(user_query)
        ans, lat = call_llm(user_query, ctx)
        st.write(f"**Response:** {ans}")
        st.divider()
        st.metric("Latency", f"{lat:.2f}s")
        st.caption(f"Top Source: {ctx[0][:60]}...")