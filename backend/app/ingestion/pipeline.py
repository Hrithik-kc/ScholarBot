
from pathlib import Path

from app.core.logging_config import get_logger
from app.ingestion.pdf_loader import extract_pdf_text
from app.ingestion.text_cleaner import clean_pages
from app.ingestion.chunker import chunk_pages
from app.ingestion.embedder import generate_embeddings
from app.retrieval.vector_store import (
    delete_document_chunks,
    get_document_chunk_counts,
    store_chunks,
)

logger = get_logger(__name__)


def ingest_pdf(
    pdf_path: str | Path,
    chunk_size: int = 500,
    overlap: int = 100,
    replace: bool = True,
) -> dict:

    pdf_file = Path(pdf_path)

    # 1. Validate the PDF path

    if not pdf_file.exists():
        raise FileNotFoundError(
            f"PDF not found: {pdf_file}"
        )

    if not pdf_file.is_file():
        raise ValueError(
            "The supplied path is not a file."
        )

    if pdf_file.suffix.lower() != ".pdf":
        raise ValueError(
            "The supplied file must be a PDF."
        )

    if not replace and pdf_file.name in get_document_chunk_counts():
        logger.warning(
            "Rejected duplicate ingestion for '%s' (replace=False).",
            pdf_file.name,
        )
        raise ValueError(
            f"Document '{pdf_file.name}' has already been ingested."
        )

    logger.info(
        "Starting ingestion for '%s' (chunk_size=%d, overlap=%d, replace=%s)",
        pdf_file.name,
        chunk_size,
        overlap,
        replace,
    )

    # 2. Extract PDF text

    pages = extract_pdf_text(pdf_file)

    if not pages:
        raise ValueError(
            "No pages were extracted from the PDF."
        )

    # 3. Clean extracted text

    cleaned_pages = clean_pages(pages)

    # 4. Split pages into chunks

    chunks = chunk_pages(
        cleaned_pages,
        chunk_size=chunk_size,
        overlap=overlap
    )

    if not chunks:
        logger.warning("No text chunks generated for '%s'.", pdf_file.name)
        raise ValueError(
            "No text chunks were generated from the PDF."
        )

    # 5. Generate embeddings before modifying existing vector records so
    #    any extraction/chunking/embedding failure leaves existing chunks intact.

    texts = [
        chunk["text"]
        for chunk in chunks
    ]

    embeddings = generate_embeddings(texts)

    if len(embeddings) != len(chunks):
        raise RuntimeError(
            "Embedding count does not match generated chunk count."
        )

    # 6. Remove stale chunks if replacing, then store new chunks and embeddings

    if replace:
        deleted_count = delete_document_chunks(pdf_file.name)
        if deleted_count:
            logger.info(
                "Removed %d stale chunk(s) for '%s' prior to re-ingestion.",
                deleted_count,
                pdf_file.name,
            )

    stored_count = store_chunks(
        chunks,
        embeddings
    )

    logger.info(
        "Completed ingestion for '%s': pages=%d, chunks=%d, stored=%d",
        pdf_file.name,
        len(pages),
        len(chunks),
        stored_count,
    )

    # 7. Return ingestion summary

    return {
        "document_name": pdf_file.name,
        "total_pages": len(pages),
        "total_chunks": len(chunks),
        "stored_chunks": stored_count,
        "status": "success"
    }


# --------------------------------------------------
# TEMPORARY TESTING BLOCK
# --------------------------------------------------

if __name__ == "__main__":

    DATA_DIR = (
        Path(__file__).resolve().parents[2]
        / "data"
        / "raw"
    )

    pdf_files = list(DATA_DIR.glob("*.pdf"))

    if not pdf_files:
        print("No PDF files found in data/raw.")

    else:

        for pdf_file in pdf_files:

            print(f"\nProcessing: {pdf_file.name}")

            try:

                result = ingest_pdf(pdf_file)

                print("\nINGESTION RESULT:")

                for key, value in result.items():
                    print(f"{key}: {value}")

            except Exception as error:

                print(
                    f"Failed to process {pdf_file.name}: {error}"
                )
