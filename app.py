import os
import pickle
from dotenv import load_dotenv
import streamlit as st
from langchain_community.llms import OpenAI
from langchain.chains import RetrievalQA
from langchain_community.vectorstores import FAISS
from langchain_community.embeddings import OpenAIEmbeddings

# Load API key from .env
load_dotenv()

st.set_page_config(page_title="📘 AI PDF Chatbot")
st.title("📘 Chat with your PDF (using OpenAI)")

# Input box for user query
question = st.text_input("Ask a question about your PDF:")

if question:
    # Load the vector store
    if os.path.exists("vector_store.pkl"):
        with open("vector_store.pkl", "rb") as f:
            db = pickle.load(f)
    else:
        st.error("❌ Please run load_docs.py to generate vector_store.pkl")
        st.stop()

    # Setup retriever and LLM
    retriever = db.as_retriever()
    openai_api_key = os.getenv("OPENAI_API_KEY")

    if not openai_api_key:
        st.error("❌ OPENAI_API_KEY not found in .env")
        st.stop()

    # LLM + QA Chain
    llm = OpenAI(temperature=0, openai_api_key=openai_api_key)
    qa = RetrievalQA.from_chain_type(llm=llm, chain_type="stuff", retriever=retriever)

    # Get and show answer
    with st.spinner("🤖 Thinking..."):
        answer = qa.run(question)

    st.success("✅ Answer ready!")
    st.write("**Answer:**", answer)
