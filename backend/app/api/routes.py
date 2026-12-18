
from pathlib import Path

from fastapi import APIRouter, UploadFile, File, HTTPException

from app.core.logging_config import get_logger
from app.ingestion.pipeline import ingest_pdf
from app.generation.pipeline import answer_question
from app.retrieval.vector_store import (
    delete_document_chunks,
    get_document_chunk_counts,
)
from app.api.schemas import (
    AnswerResponse,
    DeleteDocumentResponse,
    DocumentInfo,
    DocumentListResponse,
    HealthResponse,
    IngestRequest,
    IngestionResponse,
    QuestionRequest,
    UploadResponse,
)




router = APIRouter(prefix="/api", tags=["ScholarBot"])

# backend directory
BACKEND_DIR = Path(__file__).resolve().parents[2]

# PDF storage directory
RAW_DATA_DIR = BACKEND_DIR / "data" / "raw"

# Maximum upload size: 20 MB
MAX_FILE_SIZE = 20 * 1024 * 1024

logger = get_logger(__name__)


def _validate_pdf_filename_only(raw_name: str) -> str:
    """Ensure a supplied document name is a plain PDF filename without path segments."""
    normalized = raw_name.replace("\\", "/")
    document_name = Path(normalized).name

    if (
        not document_name
        or document_name != normalized
        or not document_name.lower().endswith(".pdf")
    ):
        raise HTTPException(
            status_code=400,
            detail="Please provide a valid PDF filename only."
        )

    return document_name


@router.get("/health", response_model=HealthResponse)
def health_check():
    return {
        "status": "success",
        "message": "ScholarBot API is running."
    }


@router.post(
    "/documents/upload",
    response_model=UploadResponse
)
async def upload_pdf(file: UploadFile = File(...)):

    if not file.filename:
        raise HTTPException(
            status_code=400,
            detail="No filename provided."
        )

    # Extract a safe filename.
    original_name = Path(
        file.filename.replace("\\", "/")
    ).name

    if not original_name.lower().endswith(".pdf"):
        raise HTTPException(
            status_code=400,
            detail="Only PDF files are allowed."
        )

    # Read the file with a size limit.
    content = await file.read(MAX_FILE_SIZE + 1)

    if not content:
        raise HTTPException(
            status_code=400,
            detail="The uploaded file is empty."
        )

    if len(content) > MAX_FILE_SIZE:
        raise HTTPException(
            status_code=413,
            detail="File size exceeds the 20 MB limit."
        )

    # Check the PDF file signature.
    if not content.startswith(b"%PDF-"):
        raise HTTPException(
            status_code=400,
            detail="The uploaded file is not a valid PDF file."
        )

    # Create the storage directory if it doesn't exist.
    RAW_DATA_DIR.mkdir(parents=True, exist_ok=True)

    destination = RAW_DATA_DIR / original_name

    # Prevent accidental overwriting.
    if destination.exists():
        raise HTTPException(
            status_code=409,
            detail="A document with this filename already exists."
        )

    try:
        destination.write_bytes(content)

    except OSError as error:
        logger.exception("Failed saving uploaded PDF '%s'.", original_name)
        raise HTTPException(
            status_code=500,
            detail="Unable to save the uploaded document."
        ) from error

    logger.info("Uploaded PDF '%s' (%d bytes).", original_name, len(content))
    return UploadResponse(
        status="success",
        message="PDF uploaded successfully.",
        document_name=original_name,
        file_size=len(content)
    )


@router.post(
    "/documents/ingest",
    response_model=IngestionResponse
)
def ingest_document(request: IngestRequest):

    # Accept only a filename, not a directory path.
    document_name = _validate_pdf_filename_only(request.document_name)

    pdf_path = RAW_DATA_DIR / document_name

    if not pdf_path.exists() or not pdf_path.is_file():
        raise HTTPException(
            status_code=404,
            detail="PDF not found. Upload the document first."
        )

    try:
        result = ingest_pdf(
            pdf_path=pdf_path,
            chunk_size=request.chunk_size,
            overlap=request.overlap
        )

        return result

    except FileNotFoundError as error:
        logger.warning("Ingestion file not found for '%s': %s", document_name, error)
        raise HTTPException(
            status_code=404,
            detail=str(error)
        ) from error

    except ValueError as error:
        logger.warning("Ingestion validation error for '%s': %s", document_name, error)
        raise HTTPException(
            status_code=400,
            detail=str(error)
        ) from error

    except Exception as error:
        logger.exception("Unexpected error during ingestion of '%s'.", document_name)
        raise HTTPException(
            status_code=500,
            detail="Document ingestion failed. Check the backend logs."
        ) from error

@router.post("/questions/ask", response_model=AnswerResponse)
def ask_question(request: QuestionRequest):

    try:
        result = answer_question(
            question=request.question,
            top_k=request.top_k,
            document_name=request.document_name
        )

        return result

    except ValueError as error:
        logger.warning("Question request validation/retrieval error: %s", error)
        raise HTTPException(
            status_code=400,
            detail=str(error)
        ) from error

    except RuntimeError as error:
        logger.error("Answer generation failed: %s", error)
        raise HTTPException(
            status_code=502,
            detail="Answer generation failed. Check the backend logs."
        ) from error

    except Exception as error:
        logger.exception("Unexpected error while processing question.")
        raise HTTPException(
            status_code=500,
            detail="An unexpected error occurred while processing the question."
        ) from error


@router.get(
    "/documents",
    response_model=DocumentListResponse
)
def list_documents():

    uploaded_files: dict[str, int] = {}

    if RAW_DATA_DIR.exists():
        for file_path in RAW_DATA_DIR.iterdir():
            if file_path.is_file() and file_path.suffix.lower() == ".pdf":
                uploaded_files[file_path.name] = file_path.stat().st_size

    try:
        chunk_counts = get_document_chunk_counts()
    except Exception as error:
        logger.exception("Failed to list indexed documents from ChromaDB.")
        raise HTTPException(
            status_code=500,
            detail="Unable to retrieve indexed documents. Check the backend logs."
        ) from error

    all_document_names = sorted(set(uploaded_files) | set(chunk_counts))

    documents = [
        DocumentInfo(
            document_name=name,
            file_size=uploaded_files.get(name),
            is_uploaded=name in uploaded_files,
            is_ingested=chunk_counts.get(name, 0) > 0,
            chunk_count=chunk_counts.get(name, 0)
        )
        for name in all_document_names
    ]

    return DocumentListResponse(
        status="success",
        total_documents=len(documents),
        documents=documents
    )


@router.delete(
    "/documents/{document_name}",
    response_model=DeleteDocumentResponse
)
def delete_document(document_name: str):

    safe_name = _validate_pdf_filename_only(document_name)
    pdf_path = RAW_DATA_DIR / safe_name
    file_exists = pdf_path.exists() and pdf_path.is_file()

    try:
        deleted_chunks = delete_document_chunks(safe_name)
    except Exception as error:
        logger.exception("Failed deleting ChromaDB chunks for '%s'.", safe_name)
        raise HTTPException(
            status_code=500,
            detail="Unable to delete document vectors. Check the backend logs."
        ) from error

    if not file_exists and deleted_chunks == 0:
        raise HTTPException(
            status_code=404,
            detail="Document not found."
        )

    deleted_file = False
    if file_exists:
        try:
            pdf_path.unlink()
            deleted_file = True
        except OSError as error:
            logger.exception("Failed deleting raw PDF '%s'.", safe_name)
            raise HTTPException(
                status_code=500,
                detail="Unable to delete the uploaded document."
            ) from error

    logger.info(
        "Deleted document '%s' (deleted_file=%s, deleted_chunks=%d).",
        safe_name,
        deleted_file,
        deleted_chunks,
    )

    return DeleteDocumentResponse(
        status="success",
        message="Document deleted successfully.",
        document_name=safe_name,
        deleted_file=deleted_file,
        deleted_chunks=deleted_chunks
    )