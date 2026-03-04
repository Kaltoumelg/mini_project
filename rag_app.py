import streamlit as st
import ollama
import os
import tempfile

from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.embeddings import OllamaEmbeddings
from langchain_community.vectorstores import Chroma

st.set_page_config(page_title="RAG Document Chat", page_icon="📚")
st.title("📚 Chat with Your Documents")

if "vectorstore" not in st.session_state:
    st.session_state.vectorstore = None
if "messages" not in st.session_state:
    st.session_state.messages = []

with st.sidebar:
    st.header("Upload Documents")
    uploaded_files = st.file_uploader("Upload PDFs", type=["pdf"], accept_multiple_files=True)

    if uploaded_files and st.button("Process Documents"):
        with st.spinner("Reading and indexing your documents..."):
            all_docs = []
            for uploaded_file in uploaded_files:
                with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp:
                    tmp.write(uploaded_file.read())
                    tmp_path = tmp.name
                loader = PyPDFLoader(tmp_path)
                pages = loader.load()
                os.unlink(tmp_path)
                splitter = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=50)
                chunks = splitter.split_documents(pages)
                all_docs.extend(chunks)

            embeddings = OllamaEmbeddings(model="nomic-embed-text")
            st.session_state.vectorstore = Chroma.from_documents(documents=all_docs, embedding=embeddings)
        st.success(f"Processed {len(uploaded_files)} file(s)!")

if st.session_state.vectorstore is None:
    st.info("👈 Upload and process your PDFs in the sidebar to get started.")
else:
    for msg in st.session_state.messages:
        with st.chat_message(msg["role"]):
            st.write(msg["content"])

    if question := st.chat_input("Ask a question about your documents..."):
        st.session_state.messages.append({"role": "user", "content": question})
        with st.chat_message("user"):
            st.write(question)

        with st.chat_message("assistant"):
            with st.spinner("Searching your documents..."):
                # Retrieve relevant chunks
                docs = st.session_state.vectorstore.similarity_search(question, k=3)
                context = "\n\n".join([doc.page_content for doc in docs])

                # Ask the model with context
                response = ollama.chat(
                    model="gemma3:4b",
                    messages=[
                        {"role": "system", "content": f"Answer based on this context:\n\n{context}"},
                        {"role": "user", "content": question}
                    ]
                )
                answer = response["message"]["content"]

            st.write(answer)

            with st.expander("📄 Sources used"):
                for i, doc in enumerate(docs):
                    st.write(f"**Chunk {i+1}:** {doc.page_content[:200]}...")

            st.session_state.messages.append({"role": "assistant", "content": answer})