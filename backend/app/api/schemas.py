
from pydantic import BaseModel, Field


# Health API response
class HealthResponse(BaseModel):
    status: str
    message: str


# Question API request
class QuestionRequest(BaseModel):
    question: str = Field(
        min_length=1,
        description="Question asked by the student"
    )

    top_k: int = Field(
        default=5,
        ge=1,
        le=20,
        description="Number of relevant chunks to retrieve"
    )

    document_name: str | None = Field(
        default=None,
        description="Optional PDF name to search within"
    )


# Source information returned with an answer
class SourceReference(BaseModel):
    reference: int
    document_name: str
    page_number: int
    chunk_index: int


# Question API response
class AnswerResponse(BaseModel):
    answer: str
    sources: list[SourceReference]
    has_sufficient_context: bool



class UploadResponse(BaseModel):
    status: str
    message: str
    document_name: str
    file_size: int



class IngestRequest(BaseModel):
    document_name: str = Field(
        min_length=1,
        description="Name of the PDF already uploaded to ScholarBot"
    )

    chunk_size: int = Field(
        default=500,
        ge=1,
        description="Maximum chunk size in characters"
    )

    overlap: int = Field(
        default=100,
        ge=0,
        description="Number of overlapping characters between chunks"
    )


class IngestionResponse(BaseModel):
    document_name: str
    total_pages: int
    total_chunks: int
    stored_chunks: int
    status: str


class DocumentInfo(BaseModel):
    document_name: str
    file_size: int | None = None
    is_uploaded: bool
    is_ingested: bool
    chunk_count: int


class DocumentListResponse(BaseModel):
    status: str
    total_documents: int
    documents: list[DocumentInfo]


class DeleteDocumentResponse(BaseModel):
    status: str
    message: str
    document_name: str
    deleted_file: bool
    deleted_chunks: int

