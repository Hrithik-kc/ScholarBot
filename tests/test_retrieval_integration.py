
import pytest
import chromadb

from app.retrieval import vector_store, retriever


@pytest.fixture
def test_collection(monkeypatch):
    client = chromadb.EphemeralClient()

    collection = client.create_collection(
        name="scholarbot_test",
        metadata={"hnsw:space": "cosine"}
    )

    # Make both modules use this temporary collection.
    monkeypatch.setattr(vector_store, "get_collection", lambda: collection)
    monkeypatch.setattr(retriever, "get_collection", lambda: collection)

    # Use a fixed embedding instead of loading the real model.
    fake_embedding = [1.0] + [0.0] * 383
    monkeypatch.setattr(
        retriever,
        "generate_query_embedding",
        lambda query: fake_embedding
    )

    return collection


def test_store_and_retrieve_chunks(test_collection):
    chunks = [
        {
            "document_name": "sample.pdf",
            "page_number": 1,
            "chunk_index": 1,
            "text": "The chief guest was Mr. Yoshimura Tomotaka."
        },
        {
            "document_name": "another.pdf",
            "page_number": 2,
            "chunk_index": 1,
            "text": "The event was organized by the college."
        }
    ]

    fake_embeddings = [
        [1.0] + [0.0] * 383,
        [1.0] + [0.0] * 383
    ]

    # Store chunks in ChromaDB.
    stored_count = vector_store.store_chunks(chunks, fake_embeddings)

    assert stored_count == 2
    assert test_collection.count() == 2

    # Retrieve chunks from ChromaDB.
    results = retriever.retrieve_relevant_chunks(
        query="Who was the chief guest?",
        top_k=5,
        document_name="sample.pdf",
        max_distance=0.80
    )

    assert len(results) == 1
    assert "Yoshimura Tomotaka" in results[0]["text"]
    assert results[0]["metadata"]["document_name"] == "sample.pdf"
    assert results[0]["metadata"]["page_number"] == 1
