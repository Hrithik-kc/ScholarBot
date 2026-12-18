
import os
import re
from pathlib import Path

from dotenv import load_dotenv

from app.core.logging_config import get_logger
from app.ingestion.embedder import generate_query_embedding
from app.retrieval.vector_store import get_collection

logger = get_logger(__name__)


# Load environment variables
BACKEND_DIR = Path(__file__).resolve().parents[2]
load_dotenv(BACKEND_DIR / ".env")

TOP_K = int(os.getenv("TOP_K", "5"))
MAX_DISTANCE = float(os.getenv("MAX_DISTANCE", "0.60"))


def retrieve_relevant_chunks(
    query: str,
    top_k: int = TOP_K,
    document_name: str | None = None,
    max_distance: float = MAX_DISTANCE
) -> list[dict]:
    """
    Retrieve relevant chunks from ChromaDB.

    Supports:
    - Top-K retrieval
    - Maximum cosine distance filtering
    - Optional PDF filtering
    - Exact duplicate text removal
    """

    if not query.strip():
        raise ValueError("Search query cannot be empty.")

    if top_k <= 0:
        raise ValueError("top_k must be greater than zero.")

    if not 0 <= max_distance <= 2:
        raise ValueError("Cosine distance must be between 0 and 2.")

    if document_name is not None:
        document_name = document_name.strip()
        if not document_name:
            raise ValueError("Document name filter cannot be empty.")

    query_embedding = generate_query_embedding(query)

    collection = get_collection()
    total_count = collection.count()

    if total_count == 0:
        logger.info("Vector store is empty; returning no chunks.")
        return []

    # Optional document-level filtering
    query_filter = None
    n_results = min(top_k, total_count)

    if document_name:
        query_filter = {
            "document_name": document_name
        }
        matching = collection.get(where=query_filter, include=[])
        matching_ids = matching.get("ids") or []
        if not matching_ids:
            logger.warning(
                "No indexed chunks found for document filter '%s'.",
                document_name,
            )
            raise ValueError(
                f"Document '{document_name}' has no indexed chunks in the vector store."
            )
        n_results = min(top_k, len(matching_ids))

    results = collection.query(
        query_embeddings=[query_embedding],
        n_results=n_results,
        where=query_filter,
        include=[
            "documents",
            "metadatas",
            "distances"
        ]
    )

    retrieved_chunks = []
    seen_texts = set()

    for i in range(len(results["ids"][0])):

        text = results["documents"][0][i]
        distance = results["distances"][0][i]

        # Reject results that are too dissimilar
        if distance > max_distance:
            continue

        # Normalize text for exact duplicate detection
        normalized_text = re.sub(
            r"\s+",
            " ",
            text
        ).strip().casefold()

        if normalized_text in seen_texts:
            continue

        seen_texts.add(normalized_text)

        retrieved_chunks.append({
            "chunk_id": results["ids"][0][i],
            "text": text,
            "metadata": results["metadatas"][0][i],
            "distance": distance
        })

    logger.info(
        "Retrieved %d chunk(s) (raw=%d, max_distance=%.2f, document=%s).",
        len(retrieved_chunks),
        len(results["ids"][0]),
        max_distance,
        document_name or "ALL",
    )
    return retrieved_chunks


# Temporary testing section
if __name__ == "__main__":

    print("ScholarBot Retrieval Optimization")

    question = input("\nEnter your question: ")

    pdf_name = input(
        "Enter PDF name to filter (leave blank for all): "
    ).strip()

    results = retrieve_relevant_chunks(
        query=question,
        document_name=pdf_name or None
    )

    if not results:
        print("\nNo chunks passed the retrieval filters.")

    else:
        print(f"\nRetrieved {len(results)} relevant chunks.")

        for index, result in enumerate(results, start=1):

            metadata = result["metadata"]

            print(f"\nResult {index}")
            print(f"Document: {metadata['document_name']}")
            print(f"Page: {metadata['page_number']}")
            print(f"Chunk: {metadata['chunk_index']}")
            print(f"Distance: {result['distance']:.4f}")
            print(f"Text: {result['text']}")
