
import chromadb
from pathlib import Path

from app.core.logging_config import get_logger
from app.ingestion.pdf_loader import extract_pdf_text
from app.ingestion.text_cleaner import clean_pages
from app.ingestion.chunker import chunk_pages
from app.ingestion.embedder import generate_embeddings

logger = get_logger(__name__)


# Find the backend directory
BACKEND_DIR = Path(__file__).resolve().parents[2]

# Store ChromaDB data inside backend/chroma_db
CHROMA_DB_DIR = BACKEND_DIR / "chroma_db"

COLLECTION_NAME = "scholarbot_documents"


def get_collection():
    """
    Connect to ChromaDB and get or create our collection.
    """

    client = chromadb.PersistentClient(
        path=str(CHROMA_DB_DIR)
    )

    collection = client.get_or_create_collection(
        name=COLLECTION_NAME,
        metadata={"hnsw:space": "cosine"}
    )

    return collection


def store_chunks(
    chunks: list[dict],
    embeddings: list[list[float]]
) -> int:
    """
    Store document chunks, embeddings and metadata in ChromaDB.
    """

    if len(chunks) != len(embeddings):
        raise ValueError(
            "Number of chunks must match number of embeddings."
        )

    if not chunks:
        return 0

    collection = get_collection()

    ids = [
        (
            f"{chunk['document_name']}"
            f"__page_{chunk['page_number']}"
            f"__chunk_{chunk['chunk_index']}"
        )
        for chunk in chunks
    ]

    documents = [
        chunk["text"] for chunk in chunks
    ]

    metadatas = [
        {
            "document_name": chunk["document_name"],
            "page_number": chunk["page_number"],
            "chunk_index": chunk["chunk_index"]
        }
        for chunk in chunks
    ]

    # Insert or update records in ChromaDB
    collection.upsert(
        ids=ids,
        documents=documents,
        embeddings=embeddings,
        metadatas=metadatas
    )

    logger.info("Stored %d chunk(s) in ChromaDB.", len(chunks))
    return len(chunks)


def get_collection_count() -> int:
    """
    Return the total number of stored chunks.
    """

    collection = get_collection()

    return collection.count()


def get_document_chunk_counts() -> dict[str, int]:
    """
    Return a mapping of indexed document_name to stored chunk count.
    """

    collection = get_collection()

    if collection.count() == 0:
        return {}

    records = collection.get(include=["metadatas"])
    counts: dict[str, int] = {}

    for metadata in records.get("metadatas") or []:
        if not isinstance(metadata, dict):
            continue

        doc_name = metadata.get("document_name")
        if isinstance(doc_name, str) and doc_name:
            counts[doc_name] = counts.get(doc_name, 0) + 1

    return counts


def delete_document_chunks(document_name: str) -> int:
    """
    Delete all stored chunks for a document from ChromaDB and return the count removed.
    """

    if not document_name or not document_name.strip():
        raise ValueError("Document name cannot be empty.")

    collection = get_collection()

    if collection.count() == 0:
        return 0

    existing = collection.get(
        where={"document_name": document_name},
        include=[]
    )
    ids = existing.get("ids") or []

    if not ids:
        return 0

    collection.delete(ids=ids)
    logger.info(
        "Deleted %d chunk(s) for '%s' from ChromaDB.",
        len(ids),
        document_name,
    )
    return len(ids)


# Temporary testing section
if __name__ == "__main__":

    raw_folder = BACKEND_DIR / "data" / "raw"

    pdf_files = list(raw_folder.glob("*.pdf"))

    if not pdf_files:
        print("No PDF documents found in data/raw.")

    else:
        for pdf_file in pdf_files:

            print(f"\nProcessing: {pdf_file.name}")

            extracted_pages = extract_pdf_text(pdf_file)

            cleaned_pages = clean_pages(extracted_pages)

            chunks = chunk_pages(
                cleaned_pages,
                chunk_size=500,
                overlap=100
            )

            chunk_texts = [
                chunk["text"] for chunk in chunks
            ]

            embeddings = generate_embeddings(chunk_texts)

            stored_count = store_chunks(
                chunks,
                embeddings
            )

            print(f"Chunks generated: {len(chunks)}")
            print(f"Chunks stored: {stored_count}")

    print("\nTotal chunks in ChromaDB:", get_collection_count())
