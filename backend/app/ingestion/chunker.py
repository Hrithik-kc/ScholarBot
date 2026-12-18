
from pathlib import Path

from app.core.logging_config import get_logger
from app.ingestion.pdf_loader import extract_pdf_text
from app.ingestion.text_cleaner import clean_pages

logger = get_logger(__name__)


def chunk_text(
    text: str,
    chunk_size: int = 500,
    overlap: int = 100
) -> list[str]:
    """
    Split text into smaller chunks with overlapping content.
    """

    if chunk_size <= 0:
        raise ValueError("Chunk size must be greater than zero.")

    if overlap < 0 or overlap >= chunk_size:
        raise ValueError("Overlap must be non-negative and smaller than chunk size.")

    text = text.strip()

    if not text:
        return []

    chunks = []
    start = 0

    while start < len(text):

        end = min(start + chunk_size, len(text))

        # Try to avoid splitting a word at the end of a chunk
        if end < len(text):
            minimum_end = start + (chunk_size - overlap)
            boundary = text.rfind(" ", minimum_end, end)

            if boundary != -1:
                end = boundary

        chunk = text[start:end].strip()

        if chunk:
            chunks.append(chunk)

        if end >= len(text):
            break

        # Move forward while keeping the requested overlap
        start = end - overlap

    return chunks


def chunk_pages(
    pages: list[dict],
    chunk_size: int = 500,
    overlap: int = 100
) -> list[dict]:
    """
    Split extracted pages into chunks and preserve metadata.
    """

    all_chunks = []

    for page in pages:

        page_chunks = chunk_text(
            page["text"],
            chunk_size=chunk_size,
            overlap=overlap
        )

        for chunk_index, chunk in enumerate(page_chunks, start=1):

            chunk_data = {
                "document_name": page["document_name"],
                "page_number": page["page_number"],
                "chunk_index": chunk_index,
                "text": chunk
            }

            all_chunks.append(chunk_data)

    logger.debug(
        "Generated %d chunk(s) across %d page(s).",
        len(all_chunks),
        len(pages),
    )
    return all_chunks


# Temporary testing section
if __name__ == "__main__":

    raw_folder = (
        Path(__file__).resolve().parents[2]
        / "data"
        / "raw"
    )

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

            print(f"Total pages: {len(cleaned_pages)}")
            print(f"Total chunks: {len(chunks)}")

            for chunk in chunks:
                print(
                    f"\nPage: {chunk['page_number']} "
                    f"| Chunk: {chunk['chunk_index']}"
                )

                print(chunk["text"])
