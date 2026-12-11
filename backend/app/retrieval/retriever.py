
import os
from pathlib import Path

from dotenv import load_dotenv

from app.ingestion.embedder import generate_query_embedding
from app.retrieval.vector_store import get_collection


# Load environment variables
BACKEND_DIR = Path(__file__).resolve().parents[2]
load_dotenv(BACKEND_DIR / ".env")

TOP_K = int(os.getenv("TOP_K", "5"))


def retrieve_relevant_chunks(
    query: str,
    top_k: int = TOP_K
) -> list[dict]:
    """
    Retrieve the most relevant document chunks
    for a student's question.
    """

    if not query.strip():
        raise ValueError("Search query cannot be empty.")

    if top_k <= 0:
        raise ValueError("top_k must be greater than zero.")

    # Convert the question into an embedding
    query_embedding = generate_query_embedding(query)

    # Connect to the existing ChromaDB collection
    collection = get_collection()

    # Check whether the database contains any documents
    if collection.count() == 0:
        return []

    # Search for the most similar chunks
    results = collection.query(
        query_embeddings=[query_embedding],
        n_results=min(top_k, collection.count()),
        include=["documents", "metadatas", "distances"]
    )

    retrieved_chunks = []

    # Extract the results returned by ChromaDB
    for i in range(len(results["ids"][0])):

        chunk = {
            "chunk_id": results["ids"][0][i],
            "text": results["documents"][0][i],
            "metadata": results["metadatas"][0][i],
            "distance": results["distances"][0][i]
        }

        retrieved_chunks.append(chunk)

    return retrieved_chunks


# Temporary testing section
if __name__ == "__main__":

    print("ScholarBot Similarity Search")

    question = input("\nEnter your question: ")

    results = retrieve_relevant_chunks(question)

    if not results:
        print("\nNo relevant documents found.")

    else:
        print(f"\nRetrieved {len(results)} chunks.")

        for index, result in enumerate(results, start=1):

            metadata = result["metadata"]

            print(f"\nResult {index}")
            print(f"Document: {metadata['document_name']}")
            print(f"Page: {metadata['page_number']}")
            print(f"Chunk: {metadata['chunk_index']}")
            print(f"Distance: {result['distance']:.4f}")
            print(f"Text: {result['text']}")
