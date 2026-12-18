
import json

from app.core.logging_config import get_logger
from app.retrieval.retriever import retrieve_relevant_chunks
from app.generation.answer_generator import generate_answer

logger = get_logger(__name__)


def answer_question(
    question: str,
    top_k: int = 5,
    document_name: str | None = None
) -> dict:

    # 1. Validate the question

    if not question.strip():
        raise ValueError("Question cannot be empty.")

    logger.info(
        "Answering question (top_k=%d, document_name=%s).",
        top_k,
        document_name or "ALL",
    )

    # 2. Retrieve relevant document chunks

    retrieved_chunks = retrieve_relevant_chunks(
        query=question,
        top_k=top_k,
        document_name=document_name
    )

    # 3. Generate the answer using Gemini

    result = generate_answer(
        question=question,
        retrieved_chunks=retrieved_chunks
    )

    # 4. Return the final result

    return result


# --------------------------------------------------
# TEMPORARY TESTING BLOCK
# --------------------------------------------------

if __name__ == "__main__":

    print("ScholarBot — Question Answering Pipeline")

    question = input("\nAsk your question: ")

    print("\nProcessing your question...\n")

    try:

        result = answer_question(question)

        print("FINAL RESPONSE:\n")

        print(
            json.dumps(
                result,
                indent=4,
                ensure_ascii=False
            )
        )

    except Exception as error:

        print(f"Error: {error}")
