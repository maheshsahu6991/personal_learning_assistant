import streamlit as st
from document_loader import DocumentLoader
from text_processor import TextProcessor
from embedding_generator import EmbeddingGenerator
from vector_store import VectorStore
from rag_pipeline import RAGPipeline
import os
from dotenv import load_dotenv

load_dotenv()

OPENAI_KEY = os.getenv("OPENAI_API_KEY")

st.title("📚 Personal Learning Assistant")

uploaded_file = st.file_uploader("Upload your file", type=["pdf", "txt"])

if uploaded_file:
    with open(f"data/{uploaded_file.name}", "wb") as f:
        f.write(uploaded_file.getbuffer())

    # Load and process
    docs = DocumentLoader(f"data/{uploaded_file.name}").load()
    chunks = TextProcessor().process(docs)

    # Embeddings + Store
    embed_gen = EmbeddingGenerator(model_name=os.getenv("EMBEDDING_MODEL"))
    vector_store = VectorStore(embed_gen.embedding_model)
    vector_store.build(chunks)

    # RAG Pipeline
    base_url = "https://openrouter.ai/api/v1"
    rag = RAGPipeline(base_url,vector_store, api_key=OPENAI_KEY)

    query = st.text_input("Ask a question:")
    if query:
        answer = rag.get_answer(query)
        st.write("💡 Answer:", answer)
