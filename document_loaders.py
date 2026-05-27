from langchain_opendataloader_pdf import OpenDataLoaderPDFLoader

# 1. Load and parse the PDF cleanly
loader = OpenDataLoaderPDFLoader(
    file_path=["/home/ramanuj/linux-practice/projects/production-rag/Array.pdf"],
    format="text"
)
documents = loader.load()
for doc in documents:
    print(f"Document preview: {doc.page_content[:100]}...")  # Print the first 100 characters of each document
    print(f"Metadata: {doc.metadata}")  # Print metadata for each document
    

