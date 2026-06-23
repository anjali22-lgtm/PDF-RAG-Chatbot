# Import libraries
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma
from dotenv import load_dotenv
from langchain_groq import ChatGroq
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser

# Load environment variables
load_dotenv()

# Create LLM
llm = ChatGroq(
    model="llama-3.1-8b-instant"
)


# STEP 1: Load PDF


loader = PyPDFLoader("data/main_notes.pdf")

docs = loader.load()

print("Total pages:", len(docs))



# STEP 2: Split into chunks


text_splitter = RecursiveCharacterTextSplitter(
    chunk_size=1000,
    chunk_overlap=200
)

chunks = text_splitter.split_documents(docs)

print("Total chunks:", len(chunks))



# STEP 3: Create embedding model

embeddings = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)

print("Embedding model loaded successfully!")


# STEP 4: Create Vector Store


vector_store = Chroma.from_documents(
    documents=chunks,
    embedding=embeddings,
    persist_directory="./chroma_db"
)

print("Vector store created successfully!")



# STEP 5: Create Retriever


retriever = vector_store.as_retriever(
    search_kwargs={"k": 3}
)

print("Retriever created successfully!")



while True:
    query = input("\nAsk a question (type 'exit' to quit): ")

    if query.lower() == "exit":
        break

    # Retrieve relevant chunks
    retrieved_docs = retriever.invoke(query)

    # Convert chunks into context
    context = "\n\n".join(
        doc.page_content for doc in retrieved_docs
    )

    # Create prompt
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

    # Create chain
    chain = prompt | llm | StrOutputParser()

    # Generate answer
    response = chain.invoke(
        {
            "context": context,
            "question": query
        }
    )

    # Print answer
    print("\nAnswer:\n")
    print(response)