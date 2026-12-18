
from pathlib import Path

import pymupdf

from app.core.logging_config import get_logger

logger = get_logger(__name__)


def extract_pdf_text(pdf_path: str | Path) -> list[dict]:
    """
    Extract text from any supplied PDF document,
    page by page, validating against empty, corrupted,
    encrypted, and image-only PDFs.
    """

    pdf_file = Path(pdf_path)

    if not pdf_file.exists():
        raise FileNotFoundError(f"PDF not found: {pdf_file}")

    if not pdf_file.is_file():
        raise ValueError("The supplied path is not a file.")

    if pdf_file.suffix.lower() != ".pdf":
        raise ValueError("The supplied file must be a PDF.")

    if pdf_file.stat().st_size == 0:
        raise ValueError(f"PDF '{pdf_file.name}' is empty.")

    logger.info("Opening PDF for text extraction: %s", pdf_file.name)

    try:
        document = pymupdf.open(pdf_file)
    except (pymupdf.FileDataError, RuntimeError, ValueError, OSError) as error:
        logger.warning("Failed to open PDF '%s': %s", pdf_file.name, error)
        raise ValueError(
            f"Unable to open PDF '{pdf_file.name}'. The file may be invalid or corrupted."
        ) from error

    extracted_pages = []
    has_text = False
    has_images = False

    try:
        if document.needs_pass or document.is_encrypted:
            logger.warning("Rejected encrypted PDF: %s", pdf_file.name)
            raise ValueError(
                f"PDF '{pdf_file.name}' is password-protected or encrypted and cannot be processed."
            )

        if len(document) == 0:
            logger.warning("Rejected 0-page PDF: %s", pdf_file.name)
            raise ValueError(f"PDF '{pdf_file.name}' contains no pages.")

        for page_index, page in enumerate(document):
            try:
                text = page.get_text("text").strip()
                if text:
                    has_text = True
                elif page.get_images():
                    has_images = True
            except (pymupdf.FileDataError, RuntimeError, ValueError) as error:
                logger.warning(
                    "Failed reading page %d of '%s': %s",
                    page_index + 1,
                    pdf_file.name,
                    error,
                )
                raise ValueError(
                    f"Unable to parse page {page_index + 1} of PDF '{pdf_file.name}'."
                ) from error

            extracted_pages.append({
                "document_name": pdf_file.name,
                "page_number": page_index + 1,
                "text": text,
            })

    finally:
        document.close()

    if not has_text:
        if has_images:
            logger.warning("Rejected scanned/image-only PDF: %s", pdf_file.name)
            raise ValueError(
                f"PDF '{pdf_file.name}' appears to be a scanned or image-only document with no extractable text."
            )

        logger.warning("Rejected textless PDF: %s", pdf_file.name)
        raise ValueError(
            f"PDF '{pdf_file.name}' contains no extractable text."
        )

    logger.info(
        "Successfully extracted %d page(s) from '%s'.",
        len(extracted_pages),
        pdf_file.name,
    )
    return extracted_pages


if __name__ == "__main__":

    # Temporary test: select any PDF from data/raw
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

            pages = extract_pdf_text(pdf_file)

            print(f"Total pages: {len(pages)}")

            for page in pages:
                print(f"\nPage {page['page_number']}")
                print(page["text"])
