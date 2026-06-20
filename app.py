import streamlit as st
from langchain_community.vectorstores import Chroma
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.llms import Ollama

# Page title
st.title("📚 AI Knowledge Base Q&A")

# Load embedding model
embedding_model = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)

# Load vector database
vector_store = Chroma(
    persist_directory="vector_db",
    embedding_function=embedding_model
)

# Load Llama3
llm = Ollama(model="llama3")

# User input
question = st.text_input("Ask a question")

if question:
    docs = vector_store.similarity_search(question, k=3)

    context = "\n".join([doc.page_content for doc in docs])

    prompt = f"""
Use the following context to answer the question.

Context:
{context}

Question:
{question}

Answer:
"""

    response = llm.invoke(prompt)

    st.subheader("Answer")
    st.write(response)