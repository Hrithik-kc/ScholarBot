
import re
from pathlib import Path

from app.core.logging_config import get_logger
from app.ingestion.pdf_loader import extract_pdf_text

logger = get_logger(__name__)


def clean_text(text: str) -> str:
    """
    Clean extracted PDF text by normalizing whitespace.
    """

    # Normalize different types of line endings
    text = text.replace("\r\n", "\n").replace("\r", "\n")

    # Remove null characters
    text = text.replace("\x00", "")

    # Replace multiple spaces or tabs with a single space
    text = re.sub(r"[ \t]+", " ", text)

    # Replace three or more consecutive newlines with two
    text = re.sub(r"\n{3,}", "\n\n", text)

    # Remove unnecessary whitespace at the beginning and end
    text = text.strip()

    return text


def clean_pages(pages: list[dict]) -> list[dict]:
    """
    Clean the text of every extracted page
    while preserving its metadata.
    """

    cleaned_pages = []

    for page in pages:
        cleaned_page = {
            "document_name": page["document_name"],
            "page_number": page["page_number"],
            "text": clean_text(page["text"])
        }

        cleaned_pages.append(cleaned_page)

    logger.debug("Cleaned text for %d page(s).", len(cleaned_pages))
    return cleaned_pages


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

            print(f"Total pages: {len(cleaned_pages)}")

            for page in cleaned_pages:
                print(f"\nPage {page['page_number']}")
                print(page["text"])
