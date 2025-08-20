# Personal Assistant RAG (Retrieval-Augmented Generation)

This project implements a **Retrieval-Augmented Generation (RAG)** pipeline using **LangChain**, **FAISS**, and **OpenAI models**.  
It allows you to query a local document knowledge base and get AI-powered answers.

---

## 🚀 Features

- Store and index documents using **FAISS** vector store.
- Retrieve relevant context for a query.
- Use **ChatOpenAI** models to generate accurate answers.
- Modular code for **Embeddings**, **Vector Store**, **RAG Pipeline**.
- Easy to extend with custom embeddings or different LLMs.

---

## 📂 Project Structure

│── app.py # Main entry point to run the RAG pipeline
│── vector_store.py # Handles FAISS vector store creation & retrieval
│── rag_pipeline.py # RetrievalQA pipeline with LLM
│── requirements.txt # Project dependencies
│── README.md # Project documentation

## install dependecies

pip install -r requirements.txt

## create a .env file for below keys

OPENAI_API_KEY='<your key>'
EMBEDDING_MODEL='<model name>'
LLM_MODEL='<model name>'
