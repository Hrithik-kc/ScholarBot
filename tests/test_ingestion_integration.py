
from unittest.mock import patch

from app.ingestion.pipeline import ingest_pdf


@patch("app.ingestion.pipeline.store_chunks")
@patch("app.ingestion.pipeline.delete_document_chunks")
@patch("app.ingestion.pipeline.generate_embeddings")
def test_successful_pdf_ingestion(
    mock_embeddings,
    mock_delete,
    mock_store,
    tmp_path,
):
    # Create a temporary PDF-like file.
    pdf_file = tmp_path / "sample.pdf"
    pdf_file.write_bytes(b"temporary test file")

    # Mock embedding generation and storage.
    mock_embeddings.return_value = [[0.1] * 384]
    mock_delete.return_value = 0
    mock_store.return_value = 1

    # Mock PDF extraction so no actual PDF parser is needed.
    with patch(
        "app.ingestion.pipeline.extract_pdf_text"
    ) as mock_extract:

        mock_extract.return_value = [
            {
                "document_name": "sample.pdf",
                "page_number": 1,
                "text": "The chief guest was Mr. Yoshimura Tomotaka."
            }
        ]

        result = ingest_pdf(pdf_file)

    assert result["status"] == "success"
    assert result["document_name"] == "sample.pdf"
    assert result["total_pages"] == 1
    assert result["total_chunks"] == 1
    assert result["stored_chunks"] == 1

    mock_extract.assert_called_once()
    mock_embeddings.assert_called_once()
    mock_store.assert_called_once()
