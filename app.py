import streamlit as st
from langchain.embeddings import HuggingFaceEmbeddings
from langchain.vectorstores import FAISS
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain.llms import HuggingFaceHub
from langchain.chains import RetrievalQA
from langchain.document_loaders import PyPDFLoader
import os

# -------------------------
# STREAMLIT UI
# -------------------------
st.set_page_config(page_title="AI Policy & Compliance Assistant", layout="wide")

st.title("📜 AI Policy & Compliance Assistant")
st.markdown("Upload regulation documents (PDF), ask compliance questions, and get AI-powered answers.")

# -------------------------
# FILE UPLOAD
# -------------------------
uploaded_file = st.file_uploader("Upload PDF", type=["pdf"])

if uploaded_file:
    with open("temp.pdf", "wb") as f:
        f.write(uploaded_file.read())

    loader = PyPDFLoader("temp.pdf")
    documents = loader.load()

    # Split text
    text_splitter = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=50)
    docs = text_splitter.split_documents(documents)

    # Embeddings + Vector DB
    embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")
    vector_db = FAISS.from_documents(docs, embeddings)

    retriever = vector_db.as_retriever()

    # Use small HuggingFace model (free)
    os.environ["HUGGINGFACEHUB_API_TOKEN"] = st.secrets.get("HUGGINGFACE_API_KEY", "")
    llm = HuggingFaceHub(repo_id="google/flan-t5-small", model_kwargs={"temperature":0, "max_length":512})

    qa = RetrievalQA.from_chain_type(llm=llm, retriever=retriever)

    # -------------------------
    # USER INPUT
    # -------------------------
    query = st.text_input("Ask your compliance question:")

    if query:
        with st.spinner("Thinking..."):
            answer = qa.run(query)
        st.subheader("🔎 Answer")
        st.write(answer)
