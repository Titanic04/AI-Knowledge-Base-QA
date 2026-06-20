# AI Knowledge Base Q&A System

An AI-powered Question Answering system built using Retrieval-Augmented Generation (RAG). The project uses ChromaDB as a vector database, LangChain for orchestration, Sentence Transformers for embeddings, and Ollama-powered Llama3 for generating context-aware answers from custom documents.

## Features
- PDF-based document ingestion
- Semantic search using vector embeddings
- Context-aware answer generation
- ChromaDB vector database integration
- Streamlit-based interactive UI
- Reduced hallucinations

## Tech Stack
- Python
- LangChain
- ChromaDB
- Sentence Transformers
- Ollama
- Llama3
- Streamlit
- PyPDF

## Installation

```bash
pip install -r requirements.txt
```

## Run

### Create Vector Database

```bash
python ingest.py
```

### Terminal Q&A

```bash
python query.py
```

### Streamlit UI

```bash
streamlit run app.py
```

## Project Workflow

PDF Documents → Chunking → Embeddings → ChromaDB → Semantic Search → Llama3 → Answer Generation → Streamlit UI