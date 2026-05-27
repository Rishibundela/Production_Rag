from langchain_chroma import Chroma
from langchain_google_genai import GoogleGenerativeAIEmbeddings
from langchain_opendataloader_pdf import OpenDataLoaderPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from dotenv import load_dotenv

load_dotenv()

# Load PDF
loader = OpenDataLoaderPDFLoader(
    file_path=["/home/ramanuj/linux-practice/projects/production-rag/Array.pdf"],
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

# Embedding model
embeddings = GoogleGenerativeAIEmbeddings(
    model="models/gemini-embedding-001"
)

# Create vector store
vector_store = Chroma.from_documents(
    documents=split_docs,
    embedding=embeddings,
    collection_name="test_collection",
    persist_directory="./chroma_db"
)

query = "What is an array?"

results = vector_store.similarity_search_with_score(query, k=3)

print("\nTop 3 Results:\n")

for i, (doc, score) in enumerate(results):
    print(f"Result {i+1}")
    print("-" * 50)
    print(doc.page_content[:300])
    print("\nMetadata:", doc.metadata)
    print("Score:", score)
    print()