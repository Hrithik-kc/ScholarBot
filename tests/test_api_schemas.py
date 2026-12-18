
import pytest
from pydantic import ValidationError

from app.api.schemas import QuestionRequest, AnswerResponse


def test_valid_question_request():
    request = QuestionRequest(
        question="Who was the chief guest?"
    )

    assert request.question == "Who was the chief guest?"
    assert request.top_k == 5
    assert request.document_name is None


def test_empty_question():
    with pytest.raises(ValidationError):
        QuestionRequest(question="")


def test_invalid_top_k():
    with pytest.raises(ValidationError):
        QuestionRequest(
            question="Who was the chief guest?",
            top_k=0
        )


def test_valid_answer_response():
    response = AnswerResponse(
        answer="Mr. Yoshimura Tomotaka [1]",
        sources=[
            {
                "reference": 1,
                "document_name": "event.pdf",
                "page_number": 4,
                "chunk_index": 1
            }
        ],
        has_sufficient_context=True
    )

    assert response.has_sufficient_context is True
    assert response.sources[0].page_number == 4
