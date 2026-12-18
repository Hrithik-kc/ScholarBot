
import os
from pathlib import Path

from dotenv import load_dotenv
from sentence_transformers import SentenceTransformer

from app.core.logging_config import get_logger
from app.ingestion.pdf_loader import extract_pdf_text
from app.ingestion.text_cleaner import clean_pages
from app.ingestion.chunker import chunk_pages

logger = get_logger(__name__)


# Load environment variables from backend/.env
BACKEND_DIR = Path(__file__).resolve().parents[2]
load_dotenv(BACKEND_DIR / ".env")

MODEL_NAME = os.getenv(
    "EMBEDDING_MODEL",
    "sentence-transformers/all-MiniLM-L6-v2"
)

# Keep one model instance instead of loading it repeatedly
_model = None


def get_embedding_model():
    """
    Load the embedding model once and reuse it.
    """

    global _model

    if _model is None:
        logger.info("Loading embedding model: %s", MODEL_NAME)
        _model = SentenceTransformer(MODEL_NAME)

    return _model


def generate_embeddings(texts: list[str]) -> list[list[float]]:
    """
    Convert multiple text chunks into numerical vectors.
    """

    if not texts:
        return []

    model = get_embedding_model()

    logger.debug("Generating embeddings for %d text chunk(s).", len(texts))

    embeddings = model.encode(
        texts,
        batch_size=32,
        convert_to_numpy=True,
        normalize_embeddings=True
    )

    return embeddings.tolist()


def generate_query_embedding(query: str) -> list[float]:
    """
    Convert a student's question into a numerical vector.
    """

    if not query.strip():
        raise ValueError("Query cannot be empty.")

    model = get_embedding_model()

    embedding = model.encode(
        query,
        convert_to_numpy=True,
        normalize_embeddings=True
    )

    return embedding.tolist()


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

            print(f"Total chunks: {len(chunks)}")
            print(f"Total embeddings: {len(embeddings)}")

            if embeddings:
                print(
                    "Dimensions per embedding:",
                    len(embeddings[0])
                )

                print(
                    "First embedding:",
                    embeddings[0][:10]
                )
