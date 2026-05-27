from langchain_chroma import Chroma
from langchain_google_genai import GoogleGenerativeAIEmbeddings, ChatGoogleGenerativeAI
from langchain_opendataloader_pdf import OpenDataLoaderPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnablePassthrough
from pydantic import BaseModel, Field
from typing import List

from dotenv import load_dotenv
load_dotenv()

embedding_model = GoogleGenerativeAIEmbeddings(model="models/gemini-embedding-001")

def knowledge_base():
    """
    Create a knowledge base from the PDF document, split it into chunks, and store it in a vector database.
    """

    # Load PDF
    loader = OpenDataLoaderPDFLoader(
        file_path=["./Array.pdf"],
        format="text"
    )

    documents = loader.load()

    print(f"Loaded documents: {len(documents)}")

    # Split documents
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000,
        chunk_overlap=200,
        add_start_index=True
    )

    split_docs = text_splitter.split_documents(documents)

    # Remove empty chunks
    split_docs = [
        doc for doc in split_docs
        if doc.page_content and doc.page_content.strip()
    ]

    print(f"Valid chunks: {len(split_docs)}")

    texts = [doc.page_content for doc in split_docs]

    embeds = embedding_model.embed_documents(texts)

    print(f"Texts: {len(texts)}")
    print(f"Embeddings: {len(embeds)}")

    # Create vector store
    vector_store = Chroma.from_documents(
        documents=split_docs,
        embedding=embedding_model,
        collection_name="test_collection",
        persist_directory="./chroma_db"
    )

    return vector_store

def basic_rag():
    """
    A basic RAG pipeline that retrieves relevant chunks from the knowledge base 
    and generates a response using a language model.
    """

    vector_store = knowledge_base()

    retriever = vector_store.as_retriever(search_type="similarity", search_kwargs={"k": 3})
    llm = ChatGoogleGenerativeAI(model="gemini-3.1-flash-lite", temperature=0.2)

    prompt = ChatPromptTemplate.from_template(
        """You are a helpful assistant that answers questions based on the following retrieved information: 

        {context}

        Question: {question}

        Answer:

        Make sure to answer in a concise manner, and only use the retrieved information to answer the question. If you don't know the answer, say you don't know.
        
        """
    )

    def format_docs(docs):
        return "\n\n".join([f"Chunk {i+1}:\n{doc.page_content}" for i, doc in enumerate(docs)])
    
    rag_chain = ({"context": retriever |format_docs, "question": RunnablePassthrough()}) | prompt | llm | StrOutputParser()


    # Test the RAG pipeline with a sample question
    question = [
        "What is an array and what are its advantages?",
        "What are the operations that can be performed on an array?",
        "What are the different types of arrays?"
    ]

    print("\nRAG Pipeline Results:\n")
    for q in question:
        response = rag_chain.invoke(q)
        print(f"Question: {q}")
        print(f"Answer: {response}\n")
        print("-" * 50)

if __name__ == "__main__":
    basic_rag()

# Here on every run vector store will be created again and the PDF will be loaded and split again. 
# In a production setup, you would want to separate the ingestion part and the retrieval part into different files. 
# The ingestion part will be responsible for loading the PDF, splitting it into chunks, and storing it in the vector database. 
# The retrieval part will be responsible for retrieving relevant chunks based on a query and generating a response using a language model. 
# This separation of concerns allows for better scalability and maintainability of the codebase.
