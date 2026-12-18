import struct
import uuid
import zlib
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import chromadb
import pymupdf
import pytest

from app.generation import answer_generator
from app.ingestion.pdf_loader import extract_pdf_text
from app.ingestion.pipeline import ingest_pdf
from app.retrieval import retriever, vector_store


def _make_1x1_png() -> bytes:
    """Build a minimal valid 1x1 RGB PNG in memory."""
    def chunk(tag: bytes, data: bytes) -> bytes:
        crc = zlib.crc32(tag + data) & 0xFFFFFFFF
        return struct.pack("!I", len(data)) + tag + data + struct.pack("!I", crc)

    ihdr = struct.pack("!IIBBBBB", 1, 1, 8, 2, 0, 0, 0)
    raw_scanline = b"\x00\xff\x00\x00"
    idat = zlib.compress(raw_scanline)
    return (
        b"\x89PNG\r\n\x1a\n"
        + chunk(b"IHDR", ihdr)
        + chunk(b"IDAT", idat)
        + chunk(b"IEND", b"")
    )


@pytest.fixture
def ephemeral_chroma(monkeypatch):
    client = chromadb.EphemeralClient()
    collection = client.create_collection(
        name=f"scholarbot_err_test_{uuid.uuid4().hex}",
        metadata={"hnsw:space": "cosine"},
    )
    monkeypatch.setattr(vector_store, "get_collection", lambda: collection)
    monkeypatch.setattr(retriever, "get_collection", lambda: collection)
    return collection


# --------------------------------------------------
# PDF Loader Error Paths
# --------------------------------------------------

def test_extract_missing_or_invalid_path(tmp_path):
    with pytest.raises(FileNotFoundError):
        extract_pdf_text(tmp_path / "does_not_exist.pdf")

    with pytest.raises(ValueError, match="not a file"):
        extract_pdf_text(tmp_path)

    txt_file = tmp_path / "notes.txt"
    txt_file.write_text("plain text", encoding="utf-8")
    with pytest.raises(ValueError, match="must be a PDF"):
        extract_pdf_text(txt_file)


def test_extract_empty_and_corrupted_pdf(tmp_path):
    empty_pdf = tmp_path / "empty.pdf"
    empty_pdf.write_bytes(b"")
    with pytest.raises(ValueError, match="empty"):
        extract_pdf_text(empty_pdf)

    corrupted_pdf = tmp_path / "corrupted.pdf"
    corrupted_pdf.write_bytes(b"%PDF-1.4\nnot-valid-pdf-structure")
    with pytest.raises(ValueError, match="invalid or corrupted"):
        extract_pdf_text(corrupted_pdf)


def test_extract_encrypted_pdf(tmp_path):
    encrypted_pdf = tmp_path / "locked.pdf"
    doc = pymupdf.open()
    page = doc.new_page()
    page.insert_text((72, 72), "Confidential content")
    doc.save(
        encrypted_pdf,
        encryption=pymupdf.PDF_ENCRYPT_AES_256,
        user_pw="secret",
        owner_pw="owner",
    )
    doc.close()

    with pytest.raises(ValueError, match="password-protected or encrypted"):
        extract_pdf_text(encrypted_pdf)


def test_extract_zero_page_pdf(tmp_path, monkeypatch):
    dummy_pdf = tmp_path / "zero_pages.pdf"
    dummy_pdf.write_bytes(b"%PDF-1.4\nplaceholder")

    fake_doc = MagicMock()
    fake_doc.needs_pass = False
    fake_doc.is_encrypted = False
    fake_doc.__len__.return_value = 0

    monkeypatch.setattr(pymupdf, "open", lambda _: fake_doc)

    with pytest.raises(ValueError, match="contains no pages"):
        extract_pdf_text(dummy_pdf)

    fake_doc.close.assert_called_once()


def test_extract_scanned_image_only_pdf(tmp_path):
    scanned_pdf = tmp_path / "scanned.pdf"
    doc = pymupdf.open()
    page = doc.new_page()
    page.insert_image(pymupdf.Rect(50, 50, 150, 150), stream=_make_1x1_png())
    doc.save(scanned_pdf)
    doc.close()

    with pytest.raises(ValueError, match="scanned or image-only"):
        extract_pdf_text(scanned_pdf)


def test_extract_blank_textless_pdf(tmp_path):
    blank_pdf = tmp_path / "blank.pdf"
    doc = pymupdf.open()
    doc.new_page()
    doc.save(blank_pdf)
    doc.close()

    with pytest.raises(ValueError, match="no extractable text"):
        extract_pdf_text(blank_pdf)


# --------------------------------------------------
# Ingestion Pipeline Duplicate & Recovery Paths
# --------------------------------------------------

def test_ingest_replace_removes_stale_chunks(ephemeral_chroma, tmp_path, monkeypatch):
    pdf_file = tmp_path / "notes.pdf"
    pdf_file.write_bytes(b"%PDF-1.4 placeholder")

    # First ingestion produces 3 chunks.
    monkeypatch.setattr(
        "app.ingestion.pipeline.extract_pdf_text",
        lambda _: [{
            "document_name": "notes.pdf",
            "page_number": 1,
            "text": "First version word " * 40,
        }],
    )
    monkeypatch.setattr(
        "app.ingestion.pipeline.generate_embeddings",
        lambda texts: [[1.0] + [0.0] * 383 for _ in texts],
    )

    first = ingest_pdf(pdf_file, chunk_size=200, overlap=20, replace=True)
    assert first["stored_chunks"] > 1
    assert ephemeral_chroma.count() == first["stored_chunks"]

    # Second ingestion of the same filename produces only 1 chunk.
    monkeypatch.setattr(
        "app.ingestion.pipeline.extract_pdf_text",
        lambda _: [{
            "document_name": "notes.pdf",
            "page_number": 1,
            "text": "Short updated content.",
        }],
    )

    second = ingest_pdf(pdf_file, chunk_size=200, overlap=20, replace=True)
    assert second["stored_chunks"] == 1
    assert ephemeral_chroma.count() == 1


def test_ingest_rejects_duplicate_when_replace_false(ephemeral_chroma, tmp_path):
    pdf_file = tmp_path / "notes.pdf"
    pdf_file.write_bytes(b"%PDF-1.4 placeholder")

    vector_store.store_chunks(
        [{
            "document_name": "notes.pdf",
            "page_number": 1,
            "chunk_index": 1,
            "text": "Existing chunk.",
        }],
        [[1.0] + [0.0] * 383],
    )

    with pytest.raises(ValueError, match="already been ingested"):
        ingest_pdf(pdf_file, replace=False)


def test_ingest_preserves_existing_chunks_if_embedding_fails(
    ephemeral_chroma,
    tmp_path,
    monkeypatch,
):
    pdf_file = tmp_path / "notes.pdf"
    pdf_file.write_bytes(b"%PDF-1.4 placeholder")

    vector_store.store_chunks(
        [{
            "document_name": "notes.pdf",
            "page_number": 1,
            "chunk_index": 1,
            "text": "Previously indexed content.",
        }],
        [[1.0] + [0.0] * 383],
    )

    monkeypatch.setattr(
        "app.ingestion.pipeline.extract_pdf_text",
        lambda _: [{
            "document_name": "notes.pdf",
            "page_number": 1,
            "text": "Updated content.",
        }],
    )
    monkeypatch.setattr(
        "app.ingestion.pipeline.generate_embeddings",
        lambda _: (_ for _ in ()).throw(RuntimeError("Embedding failure")),
    )

    with pytest.raises(RuntimeError, match="Embedding failure"):
        ingest_pdf(pdf_file, replace=True)

    # Original chunk must still be intact.
    assert ephemeral_chroma.count() == 1


# --------------------------------------------------
# Retrieval Edge Cases
# --------------------------------------------------

def test_retriever_validation_and_empty_store(ephemeral_chroma, monkeypatch):
    monkeypatch.setattr(
        retriever,
        "generate_query_embedding",
        lambda _: [1.0] + [0.0] * 383,
    )

    with pytest.raises(ValueError, match="empty"):
        retriever.retrieve_relevant_chunks("   ")

    with pytest.raises(ValueError, match="top_k"):
        retriever.retrieve_relevant_chunks("valid query", top_k=0)

    with pytest.raises(ValueError, match="Cosine distance"):
        retriever.retrieve_relevant_chunks("valid query", max_distance=2.5)

    with pytest.raises(ValueError, match="Document name filter"):
        retriever.retrieve_relevant_chunks("valid query", document_name="   ")

    # Empty vector store returns [] gracefully.
    assert retriever.retrieve_relevant_chunks("valid query") == []


def test_retriever_unknown_filter_excessive_topk_distance_and_dedup(
    ephemeral_chroma,
    monkeypatch,
):
    monkeypatch.setattr(
        retriever,
        "generate_query_embedding",
        lambda _: [1.0] + [0.0] * 383,
    )

    vector_store.store_chunks(
        [
            {
                "document_name": "doc1.pdf",
                "page_number": 1,
                "chunk_index": 1,
                "text": "Repeated   fact about RAG.",
            },
            {
                "document_name": "doc1.pdf",
                "page_number": 1,
                "chunk_index": 2,
                "text": "repeated fact about rag.",
            },
            {
                "document_name": "doc1.pdf",
                "page_number": 2,
                "chunk_index": 1,
                "text": "Orthogonal unrelated vector.",
            },
        ],
        [
            [1.0] + [0.0] * 383,
            [1.0] + [0.0] * 383,
            [0.0, 1.0] + [0.0] * 382,
        ],
    )

    with pytest.raises(ValueError, match="no indexed chunks"):
        retriever.retrieve_relevant_chunks("RAG", document_name="missing.pdf")

    # Excessive top_k is clamped; orthogonal vector (distance ~1.0) is filtered out;
    # duplicate text (case/whitespace normalized) is deduplicated to 1 result.
    results = retriever.retrieve_relevant_chunks(
        "RAG",
        top_k=100,
        document_name="doc1.pdf",
        max_distance=0.5,
    )
    assert len(results) == 1
    assert results[0]["text"] == "Repeated   fact about RAG."


# --------------------------------------------------
# Answer Generator Error Paths
# --------------------------------------------------

def test_generate_answer_empty_question_and_no_chunks():
    with pytest.raises(ValueError, match="empty"):
        answer_generator.generate_answer("  ", [])

    fallback = answer_generator.generate_answer("What is ScholarBot?", [])
    assert fallback["has_sufficient_context"] is False
    assert fallback["sources"] == []


def test_generate_answer_missing_api_key(monkeypatch):
    monkeypatch.setattr(answer_generator, "_client", None)
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)

    chunks = [{
        "text": "Sample text",
        "metadata": {"document_name": "doc.pdf", "page_number": 1, "chunk_index": 1},
    }]

    with pytest.raises(ValueError, match="GEMINI_API_KEY"):
        answer_generator.generate_answer("Question?", chunks)


def test_generate_answer_invalid_json_and_citation_sanitization(monkeypatch):
    chunks = [{
        "text": "Photosynthesis converts light into chemical energy.",
        "metadata": {"document_name": "bio.pdf", "page_number": 3, "chunk_index": 1},
    }]

    bad_client = MagicMock()
    bad_client.models.generate_content.return_value = SimpleNamespace(text="{invalid json")
    monkeypatch.setattr(answer_generator, "get_gemini_client", lambda: bad_client)

    with pytest.raises(RuntimeError, match="invalid JSON"):
        answer_generator.generate_answer("Explain photosynthesis.", chunks)

    # Unexpected SDK exception maps to RuntimeError.
    bad_client.models.generate_content.side_effect = TimeoutError("Socket timed out")
    with pytest.raises(RuntimeError, match="unexpected LLM error"):
        answer_generator.generate_answer("Explain photosynthesis.", chunks)

    # Out-of-range citation [99] is stripped from both answer and sources.
    good_client = MagicMock()
    good_client.models.generate_content.return_value = SimpleNamespace(
        text=(
            '{"answer": "It converts light [1] and magic [99].", '
            '"cited_references": [1, 99], '
            '"has_sufficient_context": true}'
        )
    )
    monkeypatch.setattr(answer_generator, "get_gemini_client", lambda: good_client)

    result = answer_generator.generate_answer("Explain photosynthesis.", chunks)
    assert result["answer"] == "It converts light [1] and magic ."
    assert len(result["sources"]) == 1
    assert result["sources"][0]["reference"] == 1
