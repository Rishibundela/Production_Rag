import chromadb

chroma_client = chromadb.Client()

collection_name = "test_collection"

def create_collection():
    collection = chroma_client.get_or_create_collection(name=collection_name)

    documents = [
        {'id': 'doc1', 'text': 'Hello, World!'},
        {'id': 'doc2', 'text': 'This is a test document.'},
        {'id': 'doc3', 'text': 'ChromaDB is great for vector databases.'}
    ]

    for doc in documents:
        collection.upsert(ids=[doc['id']], documents=[doc['text']],)

    # Verify the documents were added 
    query = "What is ChromaDB?"

    results = collection.query(
        query_texts=[query],
        n_results=3
    )

    print("Query results:", results)

if __name__ == "__main__":
    create_collection()