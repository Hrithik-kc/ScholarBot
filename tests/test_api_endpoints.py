import uuid
from unittest.mock import patch

import chromadb
import pytest
from fastapi.testclient import TestClient

from app.api import routes
from app.main import app
from app.retrieval import vector_store


@pytest.fixture
def api_env(tmp_path, monkeypatch):
    """Provide an isolated upload directory and ephemeral ChromaDB collection."""
    raw_dir = tmp_path / "raw"
    raw_dir.mkdir(parents=True, exist_ok=True)
    monkeypatch.setattr(routes, "RAW_DATA_DIR", raw_dir)

    chroma_client = chromadb.EphemeralClient()
    collection = chroma_client.create_collection(
        name=f"scholarbot_api_test_{uuid.uuid4().hex}",
        metadata={"hnsw:space": "cosine"},
    )
    monkeypatch.setattr(vector_store, "get_collection", lambda: collection)

    client = TestClient(app)
    return client, raw_dir, collection


def _seed_chunks(collection, document_name: str, count: int) -> None:
    chunks = [
        {
            "document_name": document_name,
            "page_number": 1,
            "chunk_index": idx,
            "text": f"Sample chunk {idx} for {document_name}.",
        }
        for idx in range(1, count + 1)
    ]
    embeddings = [[1.0] + [0.0] * 383 for _ in range(count)]
    vector_store.store_chunks(chunks, embeddings)


# --------------------------------------------------
# Root & Health Endpoints
# --------------------------------------------------

def test_root_and_health(api_env):
    client, _, _ = api_env

    root_res = client.get("/")
    assert root_res.status_code == 200
    assert root_res.json()["docs"] == "/docs"

    health_res = client.get("/api/health")
    assert health_res.status_code == 200
    assert health_res.json() == {
        "status": "success",
        "message": "ScholarBot API is running.",
    }


# --------------------------------------------------
# Document Upload Endpoint
# --------------------------------------------------

def test_upload_pdf_success(api_env):
    client, raw_dir, _ = api_env
    pdf_bytes = b"%PDF-1.4\n%test content"

    response = client.post(
        "/api/documents/upload",
        files={"file": ("lecture.pdf", pdf_bytes, "application/pdf")},
    )

    assert response.status_code == 200
    body = response.json()
    assert body["status"] == "success"
    assert body["document_name"] == "lecture.pdf"
    assert body["file_size"] == len(pdf_bytes)
    assert (raw_dir / "lecture.pdf").read_bytes() == pdf_bytes


def test_upload_rejects_non_pdf(api_env):
    client, _, _ = api_env

    response = client.post(
        "/api/documents/upload",
        files={"file": ("notes.txt", b"hello", "text/plain")},
    )

    assert response.status_code == 400
    assert "Only PDF files are allowed" in response.json()["detail"]


def test_upload_rejects_empty_file(api_env):
    client, _, _ = api_env

    response = client.post(
        "/api/documents/upload",
        files={"file": ("empty.pdf", b"", "application/pdf")},
    )

    assert response.status_code == 400
    assert "empty" in response.json()["detail"].lower()


def test_upload_rejects_invalid_pdf_signature(api_env):
    client, _, _ = api_env

    response = client.post(
        "/api/documents/upload",
        files={"file": ("fake.pdf", b"not a real pdf", "application/pdf")},
    )

    assert response.status_code == 400
    assert "not a valid PDF" in response.json()["detail"]


def test_upload_rejects_oversized_file(api_env, monkeypatch):
    client, _, _ = api_env
    monkeypatch.setattr(routes, "MAX_FILE_SIZE", 10)

    response = client.post(
        "/api/documents/upload",
        files={"file": ("big.pdf", b"%PDF-1.4 extra bytes", "application/pdf")},
    )

    assert response.status_code == 413


def test_upload_rejects_duplicate_filename(api_env):
    client, raw_dir, _ = api_env
    (raw_dir / "dup.pdf").write_bytes(b"%PDF-1.4 existing")

    response = client.post(
        "/api/documents/upload",
        files={"file": ("dup.pdf", b"%PDF-1.4 new", "application/pdf")},
    )

    assert response.status_code == 409


# --------------------------------------------------
# Document Ingestion Endpoint
# --------------------------------------------------

@patch("app.api.routes.ingest_pdf")
def test_ingest_document_success(mock_ingest, api_env):
    client, raw_dir, _ = api_env
    pdf_path = raw_dir / "syllabus.pdf"
    pdf_path.write_bytes(b"%PDF-1.4 content")

    mock_ingest.return_value = {
        "document_name": "syllabus.pdf",
        "total_pages": 3,
        "total_chunks": 6,
        "stored_chunks": 6,
        "status": "success",
    }

    response = client.post(
        "/api/documents/ingest",
        json={"document_name": "syllabus.pdf", "chunk_size": 400, "overlap": 80},
    )

    assert response.status_code == 200
    assert response.json()["stored_chunks"] == 6
    mock_ingest.assert_called_once_with(
        pdf_path=pdf_path,
        chunk_size=400,
        overlap=80,
    )


def test_ingest_rejects_invalid_filename_and_missing_file(api_env):
    client, _, _ = api_env

    bad_path_res = client.post(
        "/api/documents/ingest",
        json={"document_name": "nested/syllabus.pdf"},
    )
    assert bad_path_res.status_code == 400

    missing_res = client.post(
        "/api/documents/ingest",
        json={"document_name": "missing.pdf"},
    )
    assert missing_res.status_code == 404


@patch("app.api.routes.ingest_pdf", side_effect=ValueError("No text chunks were generated."))
def test_ingest_maps_value_error_to_400(mock_ingest, api_env):
    client, raw_dir, _ = api_env
    (raw_dir / "scanned.pdf").write_bytes(b"%PDF-1.4")

    response = client.post(
        "/api/documents/ingest",
        json={"document_name": "scanned.pdf"},
    )

    assert response.status_code == 400
    assert "No text chunks" in response.json()["detail"]


@patch("app.api.routes.ingest_pdf", side_effect=RuntimeError("Unexpected failure"))
def test_ingest_maps_unexpected_error_to_500(mock_ingest, api_env):
    client, raw_dir, _ = api_env
    (raw_dir / "broken.pdf").write_bytes(b"%PDF-1.4")

    response = client.post(
        "/api/documents/ingest",
        json={"document_name": "broken.pdf"},
    )

    assert response.status_code == 500


# --------------------------------------------------
# Question Answering Endpoint
# --------------------------------------------------

@patch("app.api.routes.answer_question")
def test_ask_question_success(mock_answer, api_env):
    client, _, _ = api_env
    mock_answer.return_value = {
        "answer": "The exam covers chapters 1 to 4 [1].",
        "sources": [
            {
                "reference": 1,
                "document_name": "syllabus.pdf",
                "page_number": 2,
                "chunk_index": 1,
            }
        ],
        "has_sufficient_context": True,
    }

    response = client.post(
        "/api/questions/ask",
        json={"question": "What does the exam cover?", "top_k": 3, "document_name": "syllabus.pdf"},
    )

    assert response.status_code == 200
    body = response.json()
    assert body["has_sufficient_context"] is True
    assert len(body["sources"]) == 1
    mock_answer.assert_called_once_with(
        question="What does the exam cover?",
        top_k=3,
        document_name="syllabus.pdf",
    )


def test_ask_question_validation_error(api_env):
    client, _, _ = api_env

    response = client.post(
        "/api/questions/ask",
        json={"question": "", "top_k": 0},
    )

    assert response.status_code == 422


@patch("app.api.routes.answer_question", side_effect=ValueError("Question cannot be empty."))
def test_ask_question_maps_value_error_to_400(mock_answer, api_env):
    client, _, _ = api_env

    response = client.post(
        "/api/questions/ask",
        json={"question": "   "},
    )

    assert response.status_code == 400


@patch("app.api.routes.answer_question", side_effect=RuntimeError("Gemini API timeout"))
def test_ask_question_maps_runtime_error_to_502(mock_answer, api_env):
    client, _, _ = api_env

    response = client.post(
        "/api/questions/ask",
        json={"question": "Summarize chapter 1"},
    )

    assert response.status_code == 502


# --------------------------------------------------
# Document Management Endpoints (List & Delete)
# --------------------------------------------------

def test_list_documents_empty(api_env):
    client, _, _ = api_env

    response = client.get("/api/documents")

    assert response.status_code == 200
    assert response.json() == {
        "status": "success",
        "total_documents": 0,
        "documents": [],
    }


def test_list_documents_combines_disk_and_vector_store(api_env):
    client, raw_dir, collection = api_env

    (raw_dir / "alpha.pdf").write_bytes(b"%PDF-1.4 alpha")
    (raw_dir / "beta.pdf").write_bytes(b"%PDF-1.4 beta content")
    _seed_chunks(collection, "beta.pdf", count=3)
    _seed_chunks(collection, "gamma.pdf", count=2)

    response = client.get("/api/documents")

    assert response.status_code == 200
    body = response.json()
    assert body["status"] == "success"
    assert body["total_documents"] == 3
    assert body["documents"] == [
        {
            "document_name": "alpha.pdf",
            "file_size": len(b"%PDF-1.4 alpha"),
            "is_uploaded": True,
            "is_ingested": False,
            "chunk_count": 0,
        },
        {
            "document_name": "beta.pdf",
            "file_size": len(b"%PDF-1.4 beta content"),
            "is_uploaded": True,
            "is_ingested": True,
            "chunk_count": 3,
        },
        {
            "document_name": "gamma.pdf",
            "file_size": None,
            "is_uploaded": False,
            "is_ingested": True,
            "chunk_count": 2,
        },
    ]


def test_delete_document_removes_file_and_chunks(api_env):
    client, raw_dir, collection = api_env
    pdf_path = raw_dir / "report.pdf"
    pdf_path.write_bytes(b"%PDF-1.4 report")
    _seed_chunks(collection, "report.pdf", count=2)
    _seed_chunks(collection, "other.pdf", count=1)

    response = client.delete("/api/documents/report.pdf")

    assert response.status_code == 200
    assert response.json() == {
        "status": "success",
        "message": "Document deleted successfully.",
        "document_name": "report.pdf",
        "deleted_file": True,
        "deleted_chunks": 2,
    }
    assert not pdf_path.exists()
    assert collection.count() == 1


def test_delete_uploaded_only_and_ingested_only_documents(api_env):
    client, raw_dir, collection = api_env

    uploaded_only = raw_dir / "draft.pdf"
    uploaded_only.write_bytes(b"%PDF-1.4 draft")
    _seed_chunks(collection, "orphan.pdf", count=1)

    res_file = client.delete("/api/documents/draft.pdf")
    assert res_file.status_code == 200
    assert res_file.json()["deleted_file"] is True
    assert res_file.json()["deleted_chunks"] == 0
    assert not uploaded_only.exists()

    res_chunks = client.delete("/api/documents/orphan.pdf")
    assert res_chunks.status_code == 200
    assert res_chunks.json()["deleted_file"] is False
    assert res_chunks.json()["deleted_chunks"] == 1
    assert collection.count() == 0


def test_delete_missing_or_invalid_document(api_env):
    client, _, _ = api_env

    missing_res = client.delete("/api/documents/nonexistent.pdf")
    assert missing_res.status_code == 404

    invalid_res = client.delete("/api/documents/not_a_pdf.txt")
    assert invalid_res.status_code == 400
