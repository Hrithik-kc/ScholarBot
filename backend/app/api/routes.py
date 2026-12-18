
from pathlib import Path

from app.ingestion.pipeline import ingest_pdf
from app.api.schemas import IngestRequest, IngestionResponse
from app.generation.pipeline import answer_question
from app.api.schemas import QuestionRequest, AnswerResponse

from fastapi import APIRouter, UploadFile, File, HTTPException

from app.api.schemas import UploadResponse




router = APIRouter(prefix="/api", tags=["ScholarBot"])

# backend directory
BACKEND_DIR = Path(__file__).resolve().parents[2]

# PDF storage directory
RAW_DATA_DIR = BACKEND_DIR / "data" / "raw"

# Maximum upload size: 20 MB
MAX_FILE_SIZE = 20 * 1024 * 1024


@router.get("/health")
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
        raise HTTPException(
            status_code=500,
            detail="Unable to save the uploaded document."
        ) from error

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
    document_name = Path(
        request.document_name.replace("\\", "/")
    ).name

    if (
        not document_name
        or document_name != request.document_name.replace("\\", "/")
        or not document_name.lower().endswith(".pdf")
    ):
        raise HTTPException(
            status_code=400,
            detail="Please provide a valid PDF filename only."
        )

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
        raise HTTPException(
            status_code=404,
            detail=str(error)
        ) from error

    except ValueError as error:
        raise HTTPException(
            status_code=400,
            detail=str(error)
        ) from error

    except Exception as error:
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
        raise HTTPException(
            status_code=400,
            detail=str(error)
        ) from error

    except RuntimeError as error:
        raise HTTPException(
            status_code=502,
            detail="Answer generation failed. Check the backend logs."
        ) from error

    except Exception as error:
        raise HTTPException(
            status_code=500,
            detail="An unexpected error occurred while processing the question."
        ) from error