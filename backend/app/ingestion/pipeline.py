
from pathlib import Path

from app.ingestion.pdf_loader import extract_pdf_text
from app.ingestion.text_cleaner import clean_pages
from app.ingestion.chunker import chunk_pages
from app.ingestion.embedder import generate_embeddings
from app.retrieval.vector_store import store_chunks


def ingest_pdf(
    pdf_path: str | Path,
    chunk_size: int = 500,
    overlap: int = 100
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
        raise ValueError(
            "No text chunks were generated from the PDF."
        )

    # 5. Generate embeddings

    texts = [
        chunk["text"]
        for chunk in chunks
    ]

    embeddings = generate_embeddings(texts)

    # 6. Store chunks and embeddings

    stored_count = store_chunks(
        chunks,
        embeddings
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
