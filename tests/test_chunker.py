
import pytest

from app.ingestion.chunker import chunk_text, chunk_pages


# Test 1: Empty text

def test_empty_text():

    assert chunk_text("") == []


# Test 2: Text smaller than chunk size

def test_small_text():

    result = chunk_text(
        "Hello World",
        chunk_size=100,
        overlap=20
    )

    assert result == ["Hello World"]


# Test 3: Invalid chunk size

def test_invalid_chunk_size():

    with pytest.raises(ValueError):
        chunk_text("Hello World", chunk_size=0)


# Test 4: Invalid overlap

def test_invalid_overlap():

    with pytest.raises(ValueError):
        chunk_text("Hello World", chunk_size=100, overlap=100)


# Test 5: Chunking preserves the text

def test_chunking_preserves_text():

    text = " ".join(
        f"word{i}" for i in range(100)
    )

    chunks = chunk_text(
        text,
        chunk_size=100,
        overlap=20
    )

    assert len(chunks) > 1

    for chunk in chunks:
        assert chunk in text


# Test 6: Page metadata is preserved

def test_chunk_pages():

    pages = [
        {
            "document_name": "sample.pdf",
            "page_number": 1,
            "text": "This is a sample document."
        }
    ]

    result = chunk_pages(
        pages,
        chunk_size=100,
        overlap=20
    )

    assert len(result) == 1
    assert result[0]["document_name"] == "sample.pdf"
    assert result[0]["page_number"] == 1
    assert result[0]["chunk_index"] == 1
