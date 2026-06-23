import streamlit as st
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma
from dotenv import load_dotenv
from langchain_groq import ChatGroq
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser

# Load API key
load_dotenv()

# Page title
st.title("📚 PDF RAG Chatbot")
st.write("Loading model... please wait ⏳")

# Create LLM
llm = ChatGroq(model="llama-3.1-8b-instant")


@st.cache_resource
def build_rag():
    # Load PDF
    loader = PyPDFLoader("data/main_notes.pdf")
    docs = loader.load()

    # Split into chunks
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000,
        chunk_overlap=200
    )
    chunks = text_splitter.split_documents(docs)

    # Embeddings
    embeddings = HuggingFaceEmbeddings(
        model_name="sentence-transformers/all-MiniLM-L6-v2"
    )

    # Vector Store
    vector_store = Chroma.from_documents(
        documents=chunks,
        embedding=embeddings,
        persist_directory="./chroma_db"
    )

    # Retriever
    retriever = vector_store.as_retriever(
        search_kwargs={"k": 3}
    )

    # Prompt
    prompt = ChatPromptTemplate.from_template(
        """
Answer the question based only on the provided context.

Context:
{context}

Question:
{question}

Answer:
"""
    )

    # Chain
    chain = prompt | llm | StrOutputParser()

    return retriever, chain


# Build RAG system
retriever, chain = build_rag()

# Question box
question = st.text_input("Ask a question")

if question:
    # Retrieve relevant documents
    retrieved_docs = retriever.invoke(question)

    # Create context
    context = "\n\n".join(
        doc.page_content for doc in retrieved_docs
    )

    # Generate answer
    response = chain.invoke(
        {
            "context": context,
            "question": question
        }
    )

    # Display answer
    st.subheader("Answer")
    st.write(response)