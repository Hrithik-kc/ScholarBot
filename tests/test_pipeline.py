
import pytest

from unittest.mock import patch

from app.generation.pipeline import answer_question


# --------------------------------------------------
# TEST 1: Empty question
# --------------------------------------------------

def test_empty_question():

    with pytest.raises(ValueError):
        answer_question("")


# --------------------------------------------------
# TEST 2: Successful question processing
# --------------------------------------------------

@patch("app.generation.pipeline.generate_answer")
@patch("app.generation.pipeline.retrieve_relevant_chunks")
def test_successful_question(
    mock_retriever,
    mock_generator
):

    mock_retriever.return_value = [
        {
            "text": "The chief guest was Mr. Yoshimura Tomotaka.",
            "metadata": {
                "document_name": "example.pdf",
                "page_number": 4,
                "chunk_index": 1
            },
            "distance": 0.50
        }
    ]

    mock_generator.return_value = {
        "answer": "Mr. Yoshimura Tomotaka [1]",
        "sources": [
            {
                "reference": 1,
                "document_name": "example.pdf",
                "page_number": 4,
                "chunk_index": 1
            }
        ],
        "has_sufficient_context": True
    }

    result = answer_question("Who was the chief guest?")

    assert result["has_sufficient_context"] is True
    assert "Yoshimura Tomotaka" in result["answer"]

    mock_retriever.assert_called_once()
    mock_generator.assert_called_once()


# --------------------------------------------------
# TEST 3: No relevant chunks
# --------------------------------------------------

@patch("app.generation.pipeline.generate_answer")
@patch("app.generation.pipeline.retrieve_relevant_chunks")
def test_no_retrieved_chunks(
    mock_retriever,
    mock_generator
):

    mock_retriever.return_value = []

    mock_generator.return_value = {
        "answer": (
            "I couldn't find relevant information "
            "in the available documents."
        ),
        "sources": [],
        "has_sufficient_context": False
    }

    result = answer_question("What is quantum computing?")

    assert result["has_sufficient_context"] is False
    assert result["sources"] == []

    mock_generator.assert_called_once()


# --------------------------------------------------
# TEST 4: Document-specific retrieval
# --------------------------------------------------

@patch("app.generation.pipeline.generate_answer")
@patch("app.generation.pipeline.retrieve_relevant_chunks")
def test_document_filter(
    mock_retriever,
    mock_generator
):

    mock_retriever.return_value = []

    mock_generator.return_value = {
        "answer": "Information unavailable.",
        "sources": [],
        "has_sufficient_context": False
    }

    answer_question(
        "Who was the chief guest?",
        document_name="example.pdf"
    )

    mock_retriever.assert_called_once_with(
        query="Who was the chief guest?",
        top_k=5,
        document_name="example.pdf"
    )
