
import pymupdf
from pathlib import Path


def extract_pdf_text(pdf_path: str | Path) -> list[dict]:
    """
    Extract text from any supplied PDF document,
    page by page.
    """

    pdf_file = Path(pdf_path)

    if not pdf_file.exists():
        raise FileNotFoundError(f"PDF not found: {pdf_file}")

    if not pdf_file.is_file():
        raise ValueError("The supplied path is not a file.")

    if pdf_file.suffix.lower() != ".pdf":
        raise ValueError("The supplied file must be a PDF.")

    extracted_pages = []

    document = pymupdf.open(pdf_file)

    try:
        for page_index, page in enumerate(document):

            text = page.get_text("text").strip()

            page_data = {
                "document_name": pdf_file.name,
                "page_number": page_index + 1,
                "text": text
            }

            extracted_pages.append(page_data)

    finally:
        document.close()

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
